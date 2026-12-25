// =============================================================================
// File: nano_int8_mxfp4_gfx1201_v1.s
// Description: MXFP4 rows by Q8B32 token tiles on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int8_mxfp4_gfx1201_v1.s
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
        s_mul_i32 s30, s15, 576
        s_mul_hi_u32 s31, s48, s30
        s_mul_i32 s41, s48, s30
        s_add_u32 s32, s6, s41
        s_addc_u32 s33, s7, s31
        s_add_u32 s34, s32, s30
        s_addc_u32 s35, s33, 0
        s_add_u32 s36, s34, s30
        s_addc_u32 s37, s35, 0
        s_add_u32 s38, s36, s30
        s_addc_u32 s39, s37, 0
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
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Ltiles2
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Ltiles3
.Ltiles4:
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
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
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
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:0
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:16
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:64
        global_load_dwordx4 v[160:163], v4, s[36:37] offset:0
        global_load_dwordx4 v[164:167], v4, s[36:37] offset:16
        global_load_dwordx4 v[168:171], v3, s[36:37] offset:64
        global_load_dwordx4 v[172:175], v4, s[38:39] offset:0
        global_load_dwordx4 v[176:179], v4, s[38:39] offset:16
        global_load_dwordx4 v[180:183], v3, s[38:39] offset:64
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_lshr_b32 s40, s15, 2
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 0
        s_mul_i32 s44, s44, 17
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 68
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn4:
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:576
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:592
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:640
        global_load_dwordx4 v[196:199], v4, s[34:35] offset:576
        global_load_dwordx4 v[200:203], v4, s[34:35] offset:592
        global_load_dwordx4 v[204:207], v3, s[34:35] offset:640
        global_load_dwordx4 v[208:211], v4, s[36:37] offset:576
        global_load_dwordx4 v[212:215], v4, s[36:37] offset:592
        global_load_dwordx4 v[216:219], v3, s[36:37] offset:640
        global_load_dwordx4 v[220:223], v4, s[38:39] offset:576
        global_load_dwordx4 v[224:227], v4, s[38:39] offset:592
        global_load_dwordx4 v[228:231], v3, s[38:39] offset:640
        s_wait_loadcnt 0x24
        s_wait_loadcnt 0x10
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v16, v80, v98 :: v_dual_fmac_f32 v17, v81, v98
        v_dual_fmac_f32 v18, v82, v98 :: v_dual_fmac_f32 v19, v83, v98
        v_dual_fmac_f32 v20, v84, v98 :: v_dual_fmac_f32 v21, v85, v98
        v_dual_fmac_f32 v22, v86, v98 :: v_dual_fmac_f32 v23, v87, v98
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v24, v88, v98 :: v_dual_fmac_f32 v25, v89, v98
        v_dual_fmac_f32 v26, v90, v98 :: v_dual_fmac_f32 v27, v91, v98
        v_dual_fmac_f32 v28, v92, v98 :: v_dual_fmac_f32 v29, v93, v98
        v_dual_fmac_f32 v30, v94, v98 :: v_dual_fmac_f32 v31, v95, v98
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v32, v80, v98 :: v_dual_fmac_f32 v33, v81, v98
        v_dual_fmac_f32 v34, v82, v98 :: v_dual_fmac_f32 v35, v83, v98
        v_dual_fmac_f32 v36, v84, v98 :: v_dual_fmac_f32 v37, v85, v98
        v_dual_fmac_f32 v38, v86, v98 :: v_dual_fmac_f32 v39, v87, v98
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v40, v88, v98 :: v_dual_fmac_f32 v41, v89, v98
        v_dual_fmac_f32 v42, v90, v98 :: v_dual_fmac_f32 v43, v91, v98
        v_dual_fmac_f32 v44, v92, v98 :: v_dual_fmac_f32 v45, v93, v98
        v_dual_fmac_f32 v46, v94, v98 :: v_dual_fmac_f32 v47, v95, v98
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v48, v80, v101 :: v_dual_fmac_f32 v49, v81, v101
        v_dual_fmac_f32 v50, v82, v101 :: v_dual_fmac_f32 v51, v83, v101
        v_dual_fmac_f32 v52, v84, v101 :: v_dual_fmac_f32 v53, v85, v101
        v_dual_fmac_f32 v54, v86, v101 :: v_dual_fmac_f32 v55, v87, v101
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v56, v88, v101 :: v_dual_fmac_f32 v57, v89, v101
        v_dual_fmac_f32 v58, v90, v101 :: v_dual_fmac_f32 v59, v91, v101
        v_dual_fmac_f32 v60, v92, v101 :: v_dual_fmac_f32 v61, v93, v101
        v_dual_fmac_f32 v62, v94, v101 :: v_dual_fmac_f32 v63, v95, v101
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v64, v80, v101 :: v_dual_fmac_f32 v65, v81, v101
        v_dual_fmac_f32 v66, v82, v101 :: v_dual_fmac_f32 v67, v83, v101
        v_dual_fmac_f32 v68, v84, v101 :: v_dual_fmac_f32 v69, v85, v101
        v_dual_fmac_f32 v70, v86, v101 :: v_dual_fmac_f32 v71, v87, v101
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v72, v88, v101 :: v_dual_fmac_f32 v73, v89, v101
        v_dual_fmac_f32 v74, v90, v101 :: v_dual_fmac_f32 v75, v91, v101
        v_dual_fmac_f32 v76, v92, v101 :: v_dual_fmac_f32 v77, v93, v101
        v_dual_fmac_f32 v78, v94, v101 :: v_dual_fmac_f32 v79, v95, v101
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:1152
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:1168
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:1216
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:1152
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:1168
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:1216
        global_load_dwordx4 v[160:163], v4, s[36:37] offset:1152
        global_load_dwordx4 v[164:167], v4, s[36:37] offset:1168
        global_load_dwordx4 v[168:171], v3, s[36:37] offset:1216
        global_load_dwordx4 v[172:175], v4, s[38:39] offset:1152
        global_load_dwordx4 v[176:179], v4, s[38:39] offset:1168
        global_load_dwordx4 v[180:183], v3, s[38:39] offset:1216
        s_wait_loadcnt 0x10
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v16, v80, v104 :: v_dual_fmac_f32 v17, v81, v104
        v_dual_fmac_f32 v18, v82, v104 :: v_dual_fmac_f32 v19, v83, v104
        v_dual_fmac_f32 v20, v84, v104 :: v_dual_fmac_f32 v21, v85, v104
        v_dual_fmac_f32 v22, v86, v104 :: v_dual_fmac_f32 v23, v87, v104
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v24, v88, v104 :: v_dual_fmac_f32 v25, v89, v104
        v_dual_fmac_f32 v26, v90, v104 :: v_dual_fmac_f32 v27, v91, v104
        v_dual_fmac_f32 v28, v92, v104 :: v_dual_fmac_f32 v29, v93, v104
        v_dual_fmac_f32 v30, v94, v104 :: v_dual_fmac_f32 v31, v95, v104
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v32, v80, v104 :: v_dual_fmac_f32 v33, v81, v104
        v_dual_fmac_f32 v34, v82, v104 :: v_dual_fmac_f32 v35, v83, v104
        v_dual_fmac_f32 v36, v84, v104 :: v_dual_fmac_f32 v37, v85, v104
        v_dual_fmac_f32 v38, v86, v104 :: v_dual_fmac_f32 v39, v87, v104
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v40, v88, v104 :: v_dual_fmac_f32 v41, v89, v104
        v_dual_fmac_f32 v42, v90, v104 :: v_dual_fmac_f32 v43, v91, v104
        v_dual_fmac_f32 v44, v92, v104 :: v_dual_fmac_f32 v45, v93, v104
        v_dual_fmac_f32 v46, v94, v104 :: v_dual_fmac_f32 v47, v95, v104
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v48, v80, v107 :: v_dual_fmac_f32 v49, v81, v107
        v_dual_fmac_f32 v50, v82, v107 :: v_dual_fmac_f32 v51, v83, v107
        v_dual_fmac_f32 v52, v84, v107 :: v_dual_fmac_f32 v53, v85, v107
        v_dual_fmac_f32 v54, v86, v107 :: v_dual_fmac_f32 v55, v87, v107
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v56, v88, v107 :: v_dual_fmac_f32 v57, v89, v107
        v_dual_fmac_f32 v58, v90, v107 :: v_dual_fmac_f32 v59, v91, v107
        v_dual_fmac_f32 v60, v92, v107 :: v_dual_fmac_f32 v61, v93, v107
        v_dual_fmac_f32 v62, v94, v107 :: v_dual_fmac_f32 v63, v95, v107
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v64, v80, v107 :: v_dual_fmac_f32 v65, v81, v107
        v_dual_fmac_f32 v66, v82, v107 :: v_dual_fmac_f32 v67, v83, v107
        v_dual_fmac_f32 v68, v84, v107 :: v_dual_fmac_f32 v69, v85, v107
        v_dual_fmac_f32 v70, v86, v107 :: v_dual_fmac_f32 v71, v87, v107
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v72, v88, v107 :: v_dual_fmac_f32 v73, v89, v107
        v_dual_fmac_f32 v74, v90, v107 :: v_dual_fmac_f32 v75, v91, v107
        v_dual_fmac_f32 v76, v92, v107 :: v_dual_fmac_f32 v77, v93, v107
        v_dual_fmac_f32 v78, v94, v107 :: v_dual_fmac_f32 v79, v95, v107
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:1728
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:1744
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:1792
        global_load_dwordx4 v[196:199], v4, s[34:35] offset:1728
        global_load_dwordx4 v[200:203], v4, s[34:35] offset:1744
        global_load_dwordx4 v[204:207], v3, s[34:35] offset:1792
        global_load_dwordx4 v[208:211], v4, s[36:37] offset:1728
        global_load_dwordx4 v[212:215], v4, s[36:37] offset:1744
        global_load_dwordx4 v[216:219], v3, s[36:37] offset:1792
        global_load_dwordx4 v[220:223], v4, s[38:39] offset:1728
        global_load_dwordx4 v[224:227], v4, s[38:39] offset:1744
        global_load_dwordx4 v[228:231], v3, s[38:39] offset:1792
        s_wait_loadcnt 0x10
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v16, v80, v110 :: v_dual_fmac_f32 v17, v81, v110
        v_dual_fmac_f32 v18, v82, v110 :: v_dual_fmac_f32 v19, v83, v110
        v_dual_fmac_f32 v20, v84, v110 :: v_dual_fmac_f32 v21, v85, v110
        v_dual_fmac_f32 v22, v86, v110 :: v_dual_fmac_f32 v23, v87, v110
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v24, v88, v110 :: v_dual_fmac_f32 v25, v89, v110
        v_dual_fmac_f32 v26, v90, v110 :: v_dual_fmac_f32 v27, v91, v110
        v_dual_fmac_f32 v28, v92, v110 :: v_dual_fmac_f32 v29, v93, v110
        v_dual_fmac_f32 v30, v94, v110 :: v_dual_fmac_f32 v31, v95, v110
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v32, v80, v110 :: v_dual_fmac_f32 v33, v81, v110
        v_dual_fmac_f32 v34, v82, v110 :: v_dual_fmac_f32 v35, v83, v110
        v_dual_fmac_f32 v36, v84, v110 :: v_dual_fmac_f32 v37, v85, v110
        v_dual_fmac_f32 v38, v86, v110 :: v_dual_fmac_f32 v39, v87, v110
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v40, v88, v110 :: v_dual_fmac_f32 v41, v89, v110
        v_dual_fmac_f32 v42, v90, v110 :: v_dual_fmac_f32 v43, v91, v110
        v_dual_fmac_f32 v44, v92, v110 :: v_dual_fmac_f32 v45, v93, v110
        v_dual_fmac_f32 v46, v94, v110 :: v_dual_fmac_f32 v47, v95, v110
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v48, v80, v113 :: v_dual_fmac_f32 v49, v81, v113
        v_dual_fmac_f32 v50, v82, v113 :: v_dual_fmac_f32 v51, v83, v113
        v_dual_fmac_f32 v52, v84, v113 :: v_dual_fmac_f32 v53, v85, v113
        v_dual_fmac_f32 v54, v86, v113 :: v_dual_fmac_f32 v55, v87, v113
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v56, v88, v113 :: v_dual_fmac_f32 v57, v89, v113
        v_dual_fmac_f32 v58, v90, v113 :: v_dual_fmac_f32 v59, v91, v113
        v_dual_fmac_f32 v60, v92, v113 :: v_dual_fmac_f32 v61, v93, v113
        v_dual_fmac_f32 v62, v94, v113 :: v_dual_fmac_f32 v63, v95, v113
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v64, v80, v113 :: v_dual_fmac_f32 v65, v81, v113
        v_dual_fmac_f32 v66, v82, v113 :: v_dual_fmac_f32 v67, v83, v113
        v_dual_fmac_f32 v68, v84, v113 :: v_dual_fmac_f32 v69, v85, v113
        v_dual_fmac_f32 v70, v86, v113 :: v_dual_fmac_f32 v71, v87, v113
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v72, v88, v113 :: v_dual_fmac_f32 v73, v89, v113
        v_dual_fmac_f32 v74, v90, v113 :: v_dual_fmac_f32 v75, v91, v113
        v_dual_fmac_f32 v76, v92, v113 :: v_dual_fmac_f32 v77, v93, v113
        v_dual_fmac_f32 v78, v94, v113 :: v_dual_fmac_f32 v79, v95, v113
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        s_sub_u32 s42, 2304, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 2304
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:0
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:16
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:64
        global_load_dwordx4 v[160:163], v4, s[36:37] offset:0
        global_load_dwordx4 v[164:167], v4, s[36:37] offset:16
        global_load_dwordx4 v[168:171], v3, s[36:37] offset:64
        global_load_dwordx4 v[172:175], v4, s[38:39] offset:0
        global_load_dwordx4 v[176:179], v4, s[38:39] offset:16
        global_load_dwordx4 v[180:183], v3, s[38:39] offset:64
        s_wait_loadcnt 0x10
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v16, v80, v116 :: v_dual_fmac_f32 v17, v81, v116
        v_dual_fmac_f32 v18, v82, v116 :: v_dual_fmac_f32 v19, v83, v116
        v_dual_fmac_f32 v20, v84, v116 :: v_dual_fmac_f32 v21, v85, v116
        v_dual_fmac_f32 v22, v86, v116 :: v_dual_fmac_f32 v23, v87, v116
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v24, v88, v116 :: v_dual_fmac_f32 v25, v89, v116
        v_dual_fmac_f32 v26, v90, v116 :: v_dual_fmac_f32 v27, v91, v116
        v_dual_fmac_f32 v28, v92, v116 :: v_dual_fmac_f32 v29, v93, v116
        v_dual_fmac_f32 v30, v94, v116 :: v_dual_fmac_f32 v31, v95, v116
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v32, v80, v116 :: v_dual_fmac_f32 v33, v81, v116
        v_dual_fmac_f32 v34, v82, v116 :: v_dual_fmac_f32 v35, v83, v116
        v_dual_fmac_f32 v36, v84, v116 :: v_dual_fmac_f32 v37, v85, v116
        v_dual_fmac_f32 v38, v86, v116 :: v_dual_fmac_f32 v39, v87, v116
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v40, v88, v116 :: v_dual_fmac_f32 v41, v89, v116
        v_dual_fmac_f32 v42, v90, v116 :: v_dual_fmac_f32 v43, v91, v116
        v_dual_fmac_f32 v44, v92, v116 :: v_dual_fmac_f32 v45, v93, v116
        v_dual_fmac_f32 v46, v94, v116 :: v_dual_fmac_f32 v47, v95, v116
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v48, v80, v119 :: v_dual_fmac_f32 v49, v81, v119
        v_dual_fmac_f32 v50, v82, v119 :: v_dual_fmac_f32 v51, v83, v119
        v_dual_fmac_f32 v52, v84, v119 :: v_dual_fmac_f32 v53, v85, v119
        v_dual_fmac_f32 v54, v86, v119 :: v_dual_fmac_f32 v55, v87, v119
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v56, v88, v119 :: v_dual_fmac_f32 v57, v89, v119
        v_dual_fmac_f32 v58, v90, v119 :: v_dual_fmac_f32 v59, v91, v119
        v_dual_fmac_f32 v60, v92, v119 :: v_dual_fmac_f32 v61, v93, v119
        v_dual_fmac_f32 v62, v94, v119 :: v_dual_fmac_f32 v63, v95, v119
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v64, v80, v119 :: v_dual_fmac_f32 v65, v81, v119
        v_dual_fmac_f32 v66, v82, v119 :: v_dual_fmac_f32 v67, v83, v119
        v_dual_fmac_f32 v68, v84, v119 :: v_dual_fmac_f32 v69, v85, v119
        v_dual_fmac_f32 v70, v86, v119 :: v_dual_fmac_f32 v71, v87, v119
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v72, v88, v119 :: v_dual_fmac_f32 v73, v89, v119
        v_dual_fmac_f32 v74, v90, v119 :: v_dual_fmac_f32 v75, v91, v119
        v_dual_fmac_f32 v76, v92, v119 :: v_dual_fmac_f32 v77, v93, v119
        v_dual_fmac_f32 v78, v94, v119 :: v_dual_fmac_f32 v79, v95, v119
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
        s_cbranch_scc0 .Lturn4
        s_branch .Lstore
.Ltiles3:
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
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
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
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:0
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:16
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:64
        global_load_dwordx4 v[160:163], v4, s[36:37] offset:0
        global_load_dwordx4 v[164:167], v4, s[36:37] offset:16
        global_load_dwordx4 v[168:171], v3, s[36:37] offset:64
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_lshr_b32 s40, s15, 2
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 0
        s_mul_i32 s44, s44, 17
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 68
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn3:
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:576
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:592
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:640
        global_load_dwordx4 v[184:187], v4, s[34:35] offset:576
        global_load_dwordx4 v[188:191], v4, s[34:35] offset:592
        global_load_dwordx4 v[192:195], v3, s[34:35] offset:640
        global_load_dwordx4 v[196:199], v4, s[36:37] offset:576
        global_load_dwordx4 v[200:203], v4, s[36:37] offset:592
        global_load_dwordx4 v[204:207], v3, s[36:37] offset:640
        s_wait_loadcnt 0x1e
        s_wait_loadcnt 0xd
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v16, v80, v98 :: v_dual_fmac_f32 v17, v81, v98
        v_dual_fmac_f32 v18, v82, v98 :: v_dual_fmac_f32 v19, v83, v98
        v_dual_fmac_f32 v20, v84, v98 :: v_dual_fmac_f32 v21, v85, v98
        v_dual_fmac_f32 v22, v86, v98 :: v_dual_fmac_f32 v23, v87, v98
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v24, v88, v98 :: v_dual_fmac_f32 v25, v89, v98
        v_dual_fmac_f32 v26, v90, v98 :: v_dual_fmac_f32 v27, v91, v98
        v_dual_fmac_f32 v28, v92, v98 :: v_dual_fmac_f32 v29, v93, v98
        v_dual_fmac_f32 v30, v94, v98 :: v_dual_fmac_f32 v31, v95, v98
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v32, v80, v98 :: v_dual_fmac_f32 v33, v81, v98
        v_dual_fmac_f32 v34, v82, v98 :: v_dual_fmac_f32 v35, v83, v98
        v_dual_fmac_f32 v36, v84, v98 :: v_dual_fmac_f32 v37, v85, v98
        v_dual_fmac_f32 v38, v86, v98 :: v_dual_fmac_f32 v39, v87, v98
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v48, v80, v101 :: v_dual_fmac_f32 v49, v81, v101
        v_dual_fmac_f32 v50, v82, v101 :: v_dual_fmac_f32 v51, v83, v101
        v_dual_fmac_f32 v52, v84, v101 :: v_dual_fmac_f32 v53, v85, v101
        v_dual_fmac_f32 v54, v86, v101 :: v_dual_fmac_f32 v55, v87, v101
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v56, v88, v101 :: v_dual_fmac_f32 v57, v89, v101
        v_dual_fmac_f32 v58, v90, v101 :: v_dual_fmac_f32 v59, v91, v101
        v_dual_fmac_f32 v60, v92, v101 :: v_dual_fmac_f32 v61, v93, v101
        v_dual_fmac_f32 v62, v94, v101 :: v_dual_fmac_f32 v63, v95, v101
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v64, v80, v101 :: v_dual_fmac_f32 v65, v81, v101
        v_dual_fmac_f32 v66, v82, v101 :: v_dual_fmac_f32 v67, v83, v101
        v_dual_fmac_f32 v68, v84, v101 :: v_dual_fmac_f32 v69, v85, v101
        v_dual_fmac_f32 v70, v86, v101 :: v_dual_fmac_f32 v71, v87, v101
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:1152
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:1168
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:1216
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:1152
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:1168
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:1216
        global_load_dwordx4 v[160:163], v4, s[36:37] offset:1152
        global_load_dwordx4 v[164:167], v4, s[36:37] offset:1168
        global_load_dwordx4 v[168:171], v3, s[36:37] offset:1216
        s_wait_loadcnt 0xd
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v16, v80, v104 :: v_dual_fmac_f32 v17, v81, v104
        v_dual_fmac_f32 v18, v82, v104 :: v_dual_fmac_f32 v19, v83, v104
        v_dual_fmac_f32 v20, v84, v104 :: v_dual_fmac_f32 v21, v85, v104
        v_dual_fmac_f32 v22, v86, v104 :: v_dual_fmac_f32 v23, v87, v104
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v184, v88 :: v_dual_mul_f32 v89, v185, v89
        v_dual_mul_f32 v90, v186, v90 :: v_dual_mul_f32 v91, v187, v91
        v_dual_mul_f32 v92, v188, v92 :: v_dual_mul_f32 v93, v189, v93
        v_dual_mul_f32 v94, v190, v94 :: v_dual_mul_f32 v95, v191, v95
        v_dual_fmac_f32 v24, v88, v104 :: v_dual_fmac_f32 v25, v89, v104
        v_dual_fmac_f32 v26, v90, v104 :: v_dual_fmac_f32 v27, v91, v104
        v_dual_fmac_f32 v28, v92, v104 :: v_dual_fmac_f32 v29, v93, v104
        v_dual_fmac_f32 v30, v94, v104 :: v_dual_fmac_f32 v31, v95, v104
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v32, v80, v104 :: v_dual_fmac_f32 v33, v81, v104
        v_dual_fmac_f32 v34, v82, v104 :: v_dual_fmac_f32 v35, v83, v104
        v_dual_fmac_f32 v36, v84, v104 :: v_dual_fmac_f32 v37, v85, v104
        v_dual_fmac_f32 v38, v86, v104 :: v_dual_fmac_f32 v39, v87, v104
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v48, v80, v107 :: v_dual_fmac_f32 v49, v81, v107
        v_dual_fmac_f32 v50, v82, v107 :: v_dual_fmac_f32 v51, v83, v107
        v_dual_fmac_f32 v52, v84, v107 :: v_dual_fmac_f32 v53, v85, v107
        v_dual_fmac_f32 v54, v86, v107 :: v_dual_fmac_f32 v55, v87, v107
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v184, v88 :: v_dual_mul_f32 v89, v185, v89
        v_dual_mul_f32 v90, v186, v90 :: v_dual_mul_f32 v91, v187, v91
        v_dual_mul_f32 v92, v188, v92 :: v_dual_mul_f32 v93, v189, v93
        v_dual_mul_f32 v94, v190, v94 :: v_dual_mul_f32 v95, v191, v95
        v_dual_fmac_f32 v56, v88, v107 :: v_dual_fmac_f32 v57, v89, v107
        v_dual_fmac_f32 v58, v90, v107 :: v_dual_fmac_f32 v59, v91, v107
        v_dual_fmac_f32 v60, v92, v107 :: v_dual_fmac_f32 v61, v93, v107
        v_dual_fmac_f32 v62, v94, v107 :: v_dual_fmac_f32 v63, v95, v107
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v64, v80, v107 :: v_dual_fmac_f32 v65, v81, v107
        v_dual_fmac_f32 v66, v82, v107 :: v_dual_fmac_f32 v67, v83, v107
        v_dual_fmac_f32 v68, v84, v107 :: v_dual_fmac_f32 v69, v85, v107
        v_dual_fmac_f32 v70, v86, v107 :: v_dual_fmac_f32 v71, v87, v107
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:1728
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:1744
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:1792
        global_load_dwordx4 v[184:187], v4, s[34:35] offset:1728
        global_load_dwordx4 v[188:191], v4, s[34:35] offset:1744
        global_load_dwordx4 v[192:195], v3, s[34:35] offset:1792
        global_load_dwordx4 v[196:199], v4, s[36:37] offset:1728
        global_load_dwordx4 v[200:203], v4, s[36:37] offset:1744
        global_load_dwordx4 v[204:207], v3, s[36:37] offset:1792
        s_wait_loadcnt 0xd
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v16, v80, v110 :: v_dual_fmac_f32 v17, v81, v110
        v_dual_fmac_f32 v18, v82, v110 :: v_dual_fmac_f32 v19, v83, v110
        v_dual_fmac_f32 v20, v84, v110 :: v_dual_fmac_f32 v21, v85, v110
        v_dual_fmac_f32 v22, v86, v110 :: v_dual_fmac_f32 v23, v87, v110
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v24, v88, v110 :: v_dual_fmac_f32 v25, v89, v110
        v_dual_fmac_f32 v26, v90, v110 :: v_dual_fmac_f32 v27, v91, v110
        v_dual_fmac_f32 v28, v92, v110 :: v_dual_fmac_f32 v29, v93, v110
        v_dual_fmac_f32 v30, v94, v110 :: v_dual_fmac_f32 v31, v95, v110
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v32, v80, v110 :: v_dual_fmac_f32 v33, v81, v110
        v_dual_fmac_f32 v34, v82, v110 :: v_dual_fmac_f32 v35, v83, v110
        v_dual_fmac_f32 v36, v84, v110 :: v_dual_fmac_f32 v37, v85, v110
        v_dual_fmac_f32 v38, v86, v110 :: v_dual_fmac_f32 v39, v87, v110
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v48, v80, v113 :: v_dual_fmac_f32 v49, v81, v113
        v_dual_fmac_f32 v50, v82, v113 :: v_dual_fmac_f32 v51, v83, v113
        v_dual_fmac_f32 v52, v84, v113 :: v_dual_fmac_f32 v53, v85, v113
        v_dual_fmac_f32 v54, v86, v113 :: v_dual_fmac_f32 v55, v87, v113
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v56, v88, v113 :: v_dual_fmac_f32 v57, v89, v113
        v_dual_fmac_f32 v58, v90, v113 :: v_dual_fmac_f32 v59, v91, v113
        v_dual_fmac_f32 v60, v92, v113 :: v_dual_fmac_f32 v61, v93, v113
        v_dual_fmac_f32 v62, v94, v113 :: v_dual_fmac_f32 v63, v95, v113
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v64, v80, v113 :: v_dual_fmac_f32 v65, v81, v113
        v_dual_fmac_f32 v66, v82, v113 :: v_dual_fmac_f32 v67, v83, v113
        v_dual_fmac_f32 v68, v84, v113 :: v_dual_fmac_f32 v69, v85, v113
        v_dual_fmac_f32 v70, v86, v113 :: v_dual_fmac_f32 v71, v87, v113
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        s_sub_u32 s42, 2304, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 2304
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:0
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:16
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:64
        global_load_dwordx4 v[160:163], v4, s[36:37] offset:0
        global_load_dwordx4 v[164:167], v4, s[36:37] offset:16
        global_load_dwordx4 v[168:171], v3, s[36:37] offset:64
        s_wait_loadcnt 0xd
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v16, v80, v116 :: v_dual_fmac_f32 v17, v81, v116
        v_dual_fmac_f32 v18, v82, v116 :: v_dual_fmac_f32 v19, v83, v116
        v_dual_fmac_f32 v20, v84, v116 :: v_dual_fmac_f32 v21, v85, v116
        v_dual_fmac_f32 v22, v86, v116 :: v_dual_fmac_f32 v23, v87, v116
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v184, v88 :: v_dual_mul_f32 v89, v185, v89
        v_dual_mul_f32 v90, v186, v90 :: v_dual_mul_f32 v91, v187, v91
        v_dual_mul_f32 v92, v188, v92 :: v_dual_mul_f32 v93, v189, v93
        v_dual_mul_f32 v94, v190, v94 :: v_dual_mul_f32 v95, v191, v95
        v_dual_fmac_f32 v24, v88, v116 :: v_dual_fmac_f32 v25, v89, v116
        v_dual_fmac_f32 v26, v90, v116 :: v_dual_fmac_f32 v27, v91, v116
        v_dual_fmac_f32 v28, v92, v116 :: v_dual_fmac_f32 v29, v93, v116
        v_dual_fmac_f32 v30, v94, v116 :: v_dual_fmac_f32 v31, v95, v116
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v32, v80, v116 :: v_dual_fmac_f32 v33, v81, v116
        v_dual_fmac_f32 v34, v82, v116 :: v_dual_fmac_f32 v35, v83, v116
        v_dual_fmac_f32 v36, v84, v116 :: v_dual_fmac_f32 v37, v85, v116
        v_dual_fmac_f32 v38, v86, v116 :: v_dual_fmac_f32 v39, v87, v116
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v48, v80, v119 :: v_dual_fmac_f32 v49, v81, v119
        v_dual_fmac_f32 v50, v82, v119 :: v_dual_fmac_f32 v51, v83, v119
        v_dual_fmac_f32 v52, v84, v119 :: v_dual_fmac_f32 v53, v85, v119
        v_dual_fmac_f32 v54, v86, v119 :: v_dual_fmac_f32 v55, v87, v119
        v_wmma_i32_16x16x16_iu8 v[88:95], v[192:193], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v184, v88 :: v_dual_mul_f32 v89, v185, v89
        v_dual_mul_f32 v90, v186, v90 :: v_dual_mul_f32 v91, v187, v91
        v_dual_mul_f32 v92, v188, v92 :: v_dual_mul_f32 v93, v189, v93
        v_dual_mul_f32 v94, v190, v94 :: v_dual_mul_f32 v95, v191, v95
        v_dual_fmac_f32 v56, v88, v119 :: v_dual_fmac_f32 v57, v89, v119
        v_dual_fmac_f32 v58, v90, v119 :: v_dual_fmac_f32 v59, v91, v119
        v_dual_fmac_f32 v60, v92, v119 :: v_dual_fmac_f32 v61, v93, v119
        v_dual_fmac_f32 v62, v94, v119 :: v_dual_fmac_f32 v63, v95, v119
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v64, v80, v119 :: v_dual_fmac_f32 v65, v81, v119
        v_dual_fmac_f32 v66, v82, v119 :: v_dual_fmac_f32 v67, v83, v119
        v_dual_fmac_f32 v68, v84, v119 :: v_dual_fmac_f32 v69, v85, v119
        v_dual_fmac_f32 v70, v86, v119 :: v_dual_fmac_f32 v71, v87, v119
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
        s_cbranch_scc0 .Lturn3
        s_branch .Lstore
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
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:0
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:16
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:64
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:576
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:592
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:640
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:576
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:592
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:640
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:1152
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:1168
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:1216
        global_load_dwordx4 v[196:199], v4, s[34:35] offset:1152
        global_load_dwordx4 v[200:203], v4, s[34:35] offset:1168
        global_load_dwordx4 v[204:207], v3, s[34:35] offset:1216
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_lshr_b32 s40, s15, 2
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 0
        s_mul_i32 s44, s44, 17
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 68
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn2:
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:1728
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:1744
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:1792
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:1728
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:1744
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:1792
        s_wait_loadcnt 0x24
        s_wait_loadcnt 0x1e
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v16, v80, v98 :: v_dual_fmac_f32 v17, v81, v98
        v_dual_fmac_f32 v18, v82, v98 :: v_dual_fmac_f32 v19, v83, v98
        v_dual_fmac_f32 v20, v84, v98 :: v_dual_fmac_f32 v21, v85, v98
        v_dual_fmac_f32 v22, v86, v98 :: v_dual_fmac_f32 v23, v87, v98
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v24, v88, v98 :: v_dual_fmac_f32 v25, v89, v98
        v_dual_fmac_f32 v26, v90, v98 :: v_dual_fmac_f32 v27, v91, v98
        v_dual_fmac_f32 v28, v92, v98 :: v_dual_fmac_f32 v29, v93, v98
        v_dual_fmac_f32 v30, v94, v98 :: v_dual_fmac_f32 v31, v95, v98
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v48, v80, v101 :: v_dual_fmac_f32 v49, v81, v101
        v_dual_fmac_f32 v50, v82, v101 :: v_dual_fmac_f32 v51, v83, v101
        v_dual_fmac_f32 v52, v84, v101 :: v_dual_fmac_f32 v53, v85, v101
        v_dual_fmac_f32 v54, v86, v101 :: v_dual_fmac_f32 v55, v87, v101
        v_wmma_i32_16x16x16_iu8 v[88:95], v[156:157], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[158:159], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v148, v88 :: v_dual_mul_f32 v89, v149, v89
        v_dual_mul_f32 v90, v150, v90 :: v_dual_mul_f32 v91, v151, v91
        v_dual_mul_f32 v92, v152, v92 :: v_dual_mul_f32 v93, v153, v93
        v_dual_mul_f32 v94, v154, v94 :: v_dual_mul_f32 v95, v155, v95
        v_dual_fmac_f32 v56, v88, v101 :: v_dual_fmac_f32 v57, v89, v101
        v_dual_fmac_f32 v58, v90, v101 :: v_dual_fmac_f32 v59, v91, v101
        v_dual_fmac_f32 v60, v92, v101 :: v_dual_fmac_f32 v61, v93, v101
        v_dual_fmac_f32 v62, v94, v101 :: v_dual_fmac_f32 v63, v95, v101
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        s_sub_u32 s42, 2304, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 2304
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        global_load_dwordx4 v[148:151], v4, s[34:35] offset:0
        global_load_dwordx4 v[152:155], v4, s[34:35] offset:16
        global_load_dwordx4 v[156:159], v3, s[34:35] offset:64
        s_wait_loadcnt 0x24
        s_wait_loadcnt 0x1e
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v104 :: v_dual_fmac_f32 v17, v81, v104
        v_dual_fmac_f32 v18, v82, v104 :: v_dual_fmac_f32 v19, v83, v104
        v_dual_fmac_f32 v20, v84, v104 :: v_dual_fmac_f32 v21, v85, v104
        v_dual_fmac_f32 v22, v86, v104 :: v_dual_fmac_f32 v23, v87, v104
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v24, v88, v104 :: v_dual_fmac_f32 v25, v89, v104
        v_dual_fmac_f32 v26, v90, v104 :: v_dual_fmac_f32 v27, v91, v104
        v_dual_fmac_f32 v28, v92, v104 :: v_dual_fmac_f32 v29, v93, v104
        v_dual_fmac_f32 v30, v94, v104 :: v_dual_fmac_f32 v31, v95, v104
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v107 :: v_dual_fmac_f32 v49, v81, v107
        v_dual_fmac_f32 v50, v82, v107 :: v_dual_fmac_f32 v51, v83, v107
        v_dual_fmac_f32 v52, v84, v107 :: v_dual_fmac_f32 v53, v85, v107
        v_dual_fmac_f32 v54, v86, v107 :: v_dual_fmac_f32 v55, v87, v107
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v56, v88, v107 :: v_dual_fmac_f32 v57, v89, v107
        v_dual_fmac_f32 v58, v90, v107 :: v_dual_fmac_f32 v59, v91, v107
        v_dual_fmac_f32 v60, v92, v107 :: v_dual_fmac_f32 v61, v93, v107
        v_dual_fmac_f32 v62, v94, v107 :: v_dual_fmac_f32 v63, v95, v107
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:576
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:592
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:640
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:576
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:592
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:640
        s_wait_loadcnt 0x24
        s_wait_loadcnt 0x1e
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v16, v80, v110 :: v_dual_fmac_f32 v17, v81, v110
        v_dual_fmac_f32 v18, v82, v110 :: v_dual_fmac_f32 v19, v83, v110
        v_dual_fmac_f32 v20, v84, v110 :: v_dual_fmac_f32 v21, v85, v110
        v_dual_fmac_f32 v22, v86, v110 :: v_dual_fmac_f32 v23, v87, v110
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v24, v88, v110 :: v_dual_fmac_f32 v25, v89, v110
        v_dual_fmac_f32 v26, v90, v110 :: v_dual_fmac_f32 v27, v91, v110
        v_dual_fmac_f32 v28, v92, v110 :: v_dual_fmac_f32 v29, v93, v110
        v_dual_fmac_f32 v30, v94, v110 :: v_dual_fmac_f32 v31, v95, v110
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v48, v80, v113 :: v_dual_fmac_f32 v49, v81, v113
        v_dual_fmac_f32 v50, v82, v113 :: v_dual_fmac_f32 v51, v83, v113
        v_dual_fmac_f32 v52, v84, v113 :: v_dual_fmac_f32 v53, v85, v113
        v_dual_fmac_f32 v54, v86, v113 :: v_dual_fmac_f32 v55, v87, v113
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v56, v88, v113 :: v_dual_fmac_f32 v57, v89, v113
        v_dual_fmac_f32 v58, v90, v113 :: v_dual_fmac_f32 v59, v91, v113
        v_dual_fmac_f32 v60, v92, v113 :: v_dual_fmac_f32 v61, v93, v113
        v_dual_fmac_f32 v62, v94, v113 :: v_dual_fmac_f32 v63, v95, v113
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:1152
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:1168
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:1216
        global_load_dwordx4 v[196:199], v4, s[34:35] offset:1152
        global_load_dwordx4 v[200:203], v4, s[34:35] offset:1168
        global_load_dwordx4 v[204:207], v3, s[34:35] offset:1216
        s_wait_loadcnt 0x24
        s_wait_loadcnt 0x1e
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v116 :: v_dual_fmac_f32 v17, v81, v116
        v_dual_fmac_f32 v18, v82, v116 :: v_dual_fmac_f32 v19, v83, v116
        v_dual_fmac_f32 v20, v84, v116 :: v_dual_fmac_f32 v21, v85, v116
        v_dual_fmac_f32 v22, v86, v116 :: v_dual_fmac_f32 v23, v87, v116
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[122:123], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v24, v88, v116 :: v_dual_fmac_f32 v25, v89, v116
        v_dual_fmac_f32 v26, v90, v116 :: v_dual_fmac_f32 v27, v91, v116
        v_dual_fmac_f32 v28, v92, v116 :: v_dual_fmac_f32 v29, v93, v116
        v_dual_fmac_f32 v30, v94, v116 :: v_dual_fmac_f32 v31, v95, v116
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v119 :: v_dual_fmac_f32 v49, v81, v119
        v_dual_fmac_f32 v50, v82, v119 :: v_dual_fmac_f32 v51, v83, v119
        v_dual_fmac_f32 v52, v84, v119 :: v_dual_fmac_f32 v53, v85, v119
        v_dual_fmac_f32 v54, v86, v119 :: v_dual_fmac_f32 v55, v87, v119
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[128:129], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v56, v88, v119 :: v_dual_fmac_f32 v57, v89, v119
        v_dual_fmac_f32 v58, v90, v119 :: v_dual_fmac_f32 v59, v91, v119
        v_dual_fmac_f32 v60, v92, v119 :: v_dual_fmac_f32 v61, v93, v119
        v_dual_fmac_f32 v62, v94, v119 :: v_dual_fmac_f32 v63, v95, v119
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
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[148:151], v4, s[32:33] offset:576
        global_load_dwordx4 v[152:155], v4, s[32:33] offset:592
        global_load_dwordx4 v[156:159], v3, s[32:33] offset:640
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:1152
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:1168
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:1216
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:52
        global_load_u8 v116, v2, s[4:5] offset:51
        global_load_dwordx2 v[117:118], v1, s[28:29] offset:52
        global_load_u8 v119, v2, s[28:29] offset:51
        s_lshr_b32 s40, s15, 2
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 0
        s_mul_i32 s44, s44, 17
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 68, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 68
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn1:
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:1728
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:1744
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:1792
        s_wait_loadcnt 0x18
        s_wait_loadcnt 0x15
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v16, v80, v98 :: v_dual_fmac_f32 v17, v81, v98
        v_dual_fmac_f32 v18, v82, v98 :: v_dual_fmac_f32 v19, v83, v98
        v_dual_fmac_f32 v20, v84, v98 :: v_dual_fmac_f32 v21, v85, v98
        v_dual_fmac_f32 v22, v86, v98 :: v_dual_fmac_f32 v23, v87, v98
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
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v136, v80 :: v_dual_mul_f32 v81, v137, v81
        v_dual_mul_f32 v82, v138, v82 :: v_dual_mul_f32 v83, v139, v83
        v_dual_mul_f32 v84, v140, v84 :: v_dual_mul_f32 v85, v141, v85
        v_dual_mul_f32 v86, v142, v86 :: v_dual_mul_f32 v87, v143, v87
        v_dual_fmac_f32 v48, v80, v101 :: v_dual_fmac_f32 v49, v81, v101
        v_dual_fmac_f32 v50, v82, v101 :: v_dual_fmac_f32 v51, v83, v101
        v_dual_fmac_f32 v52, v84, v101 :: v_dual_fmac_f32 v53, v85, v101
        v_dual_fmac_f32 v54, v86, v101 :: v_dual_fmac_f32 v55, v87, v101
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:1
        global_load_u8 v98, v2, s[4:5] offset:0
        global_load_dwordx2 v[99:100], v1, s[28:29] offset:1
        global_load_u8 v101, v2, s[28:29] offset:0
        s_sub_u32 s42, 2304, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 2304
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[136:139], v4, s[32:33] offset:0
        global_load_dwordx4 v[140:143], v4, s[32:33] offset:16
        global_load_dwordx4 v[144:147], v3, s[32:33] offset:64
        s_wait_loadcnt 0x18
        s_wait_loadcnt 0x15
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[156:157], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[158:159], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v148, v80 :: v_dual_mul_f32 v81, v149, v81
        v_dual_mul_f32 v82, v150, v82 :: v_dual_mul_f32 v83, v151, v83
        v_dual_mul_f32 v84, v152, v84 :: v_dual_mul_f32 v85, v153, v85
        v_dual_mul_f32 v86, v154, v86 :: v_dual_mul_f32 v87, v155, v87
        v_dual_fmac_f32 v16, v80, v104 :: v_dual_fmac_f32 v17, v81, v104
        v_dual_fmac_f32 v18, v82, v104 :: v_dual_fmac_f32 v19, v83, v104
        v_dual_fmac_f32 v20, v84, v104 :: v_dual_fmac_f32 v21, v85, v104
        v_dual_fmac_f32 v22, v86, v104 :: v_dual_fmac_f32 v23, v87, v104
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[156:157], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[158:159], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v148, v80 :: v_dual_mul_f32 v81, v149, v81
        v_dual_mul_f32 v82, v150, v82 :: v_dual_mul_f32 v83, v151, v83
        v_dual_mul_f32 v84, v152, v84 :: v_dual_mul_f32 v85, v153, v85
        v_dual_mul_f32 v86, v154, v86 :: v_dual_mul_f32 v87, v155, v87
        v_dual_fmac_f32 v48, v80, v107 :: v_dual_fmac_f32 v49, v81, v107
        v_dual_fmac_f32 v50, v82, v107 :: v_dual_fmac_f32 v51, v83, v107
        v_dual_fmac_f32 v52, v84, v107 :: v_dual_fmac_f32 v53, v85, v107
        v_dual_fmac_f32 v54, v86, v107 :: v_dual_fmac_f32 v55, v87, v107
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:18
        global_load_u8 v104, v2, s[4:5] offset:17
        global_load_dwordx2 v[105:106], v1, s[28:29] offset:18
        global_load_u8 v107, v2, s[28:29] offset:17
        global_load_dwordx4 v[148:151], v4, s[32:33] offset:576
        global_load_dwordx4 v[152:155], v4, s[32:33] offset:592
        global_load_dwordx4 v[156:159], v3, s[32:33] offset:640
        s_wait_loadcnt 0x18
        s_wait_loadcnt 0x15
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v110 :: v_dual_fmac_f32 v17, v81, v110
        v_dual_fmac_f32 v18, v82, v110 :: v_dual_fmac_f32 v19, v83, v110
        v_dual_fmac_f32 v20, v84, v110 :: v_dual_fmac_f32 v21, v85, v110
        v_dual_fmac_f32 v22, v86, v110 :: v_dual_fmac_f32 v23, v87, v110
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v113 :: v_dual_fmac_f32 v49, v81, v113
        v_dual_fmac_f32 v50, v82, v113 :: v_dual_fmac_f32 v51, v83, v113
        v_dual_fmac_f32 v52, v84, v113 :: v_dual_fmac_f32 v53, v85, v113
        v_dual_fmac_f32 v54, v86, v113 :: v_dual_fmac_f32 v55, v87, v113
        global_load_dwordx2 v[108:109], v1, s[4:5] offset:35
        global_load_u8 v110, v2, s[4:5] offset:34
        global_load_dwordx2 v[111:112], v1, s[28:29] offset:35
        global_load_u8 v113, v2, s[28:29] offset:34
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:1152
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:1168
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:1216
        s_wait_loadcnt 0x18
        s_wait_loadcnt 0x15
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[120:121], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[122:123], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v16, v80, v116 :: v_dual_fmac_f32 v17, v81, v116
        v_dual_fmac_f32 v18, v82, v116 :: v_dual_fmac_f32 v19, v83, v116
        v_dual_fmac_f32 v20, v84, v116 :: v_dual_fmac_f32 v21, v85, v116
        v_dual_fmac_f32 v22, v86, v116 :: v_dual_fmac_f32 v23, v87, v116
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[126:127], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[128:129], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v48, v80, v119 :: v_dual_fmac_f32 v49, v81, v119
        v_dual_fmac_f32 v50, v82, v119 :: v_dual_fmac_f32 v51, v83, v119
        v_dual_fmac_f32 v52, v84, v119 :: v_dual_fmac_f32 v53, v85, v119
        v_dual_fmac_f32 v54, v86, v119 :: v_dual_fmac_f32 v55, v87, v119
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
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v6, 9, v6
        s_mul_i32 s28, s17, 9
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s28, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v32, s[8:9] offset:0
        global_store_dword v5, v64, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v33, s[8:9] offset:0
        global_store_dword v5, v65, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v34, s[8:9] offset:0
        global_store_dword v5, v66, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v35, s[8:9] offset:0
        global_store_dword v5, v67, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v36, s[8:9] offset:0
        global_store_dword v5, v68, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v37, s[8:9] offset:0
        global_store_dword v5, v69, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v38, s[8:9] offset:0
        global_store_dword v5, v70, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v39, s[8:9] offset:0
        global_store_dword v5, v71, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v6, 9, v6
        s_mul_i32 s28, s17, 9
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s28, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v40, s[8:9] offset:0
        global_store_dword v5, v72, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v41, s[8:9] offset:0
        global_store_dword v5, v73, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v42, s[8:9] offset:0
        global_store_dword v5, v74, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v43, s[8:9] offset:0
        global_store_dword v5, v75, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v44, s[8:9] offset:0
        global_store_dword v5, v76, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v45, s[8:9] offset:0
        global_store_dword v5, v77, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v46, s[8:9] offset:0
        global_store_dword v5, v78, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v47, s[8:9] offset:0
        global_store_dword v5, v79, s[8:9] offset:64
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
