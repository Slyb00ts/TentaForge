// =============================================================================
// File: nano_int16_q6k_gfx1201_v1.s
// Description: Q6_K rows by Q16B32 token tiles on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int16_q6k_gfx1201_v1.s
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
        s_mov_b32 s61, 0x3c3c3c3c
        s_mov_b32 s62, 0xc0c0c0c0
        s_mov_b32 s63, 0x80808080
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
        // one token row of whole turns
        s_and_b32 s42, s15, 7
        s_xor_b32 s43, s49, 1
        s_or_b32 s42, s42, s43
        s_cbranch_scc0 .Ltiles0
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
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:0
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:16
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:32
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:48
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:128
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:144
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:192
        global_load_u16 v152, v2, s[4:5] offset:208
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:0
        global_load_dwordx2 v[112:113], v1, s[28:29] offset:16
        global_load_dwordx2 v[114:115], v1, s[28:29] offset:32
        global_load_dwordx2 v[116:117], v1, s[28:29] offset:48
        global_load_dwordx2 v[118:119], v1, s[28:29] offset:128
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:144
        global_load_dwordx2 v[122:123], v2, s[28:29] offset:192
        global_load_u16 v153, v2, s[28:29] offset:208
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:576
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:0
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:16
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:64
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:576
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:64
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:80
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:96
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:112
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:160
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:176
        global_load_dwordx2 v[136:137], v2, s[4:5] offset:200
        global_load_dwordx2 v[138:139], v1, s[28:29] offset:64
        global_load_dwordx2 v[140:141], v1, s[28:29] offset:80
        global_load_dwordx2 v[142:143], v1, s[28:29] offset:96
        global_load_dwordx2 v[144:145], v1, s[28:29] offset:112
        global_load_dwordx2 v[146:147], v1, s[28:29] offset:160
        global_load_dwordx2 v[148:149], v1, s[28:29] offset:176
        global_load_dwordx2 v[150:151], v2, s[28:29] offset:200
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 210
        s_mul_i32 s43, s15, 1088
        s_sub_u32 s42, 210, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 210
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn2:
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:1088
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:1104
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:1152
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:1664
        global_load_dwordx4 v[208:211], v4, s[34:35] offset:1088
        global_load_dwordx4 v[212:215], v4, s[34:35] offset:1104
        global_load_dwordx4 v[216:219], v3, s[34:35] offset:1152
        global_load_dwordx4 v[220:223], v3, s[34:35] offset:1664
        s_wait_loadcnt 0x1e
        s_wait_loadcnt 0x16
        v_cvt_f32_f16 v154, v152.l
        v_mul_f32 v154, 0.25, v154
        v_cvt_f32_f16 v155, v153.l
        v_mul_f32 v155, 0.25, v155
        v_lshlrev_b32 v156, 2, v96
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v104
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v97
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v105
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v98
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v106
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v99
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v107
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v108, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v108, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshlrev_b32 v156, 2, v110
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v118
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v111
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v119
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v112
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v120
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v113
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v121
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v122, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v122, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:2176
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:2192
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:2240
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:2752
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:2176
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:2192
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:2240
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:2752
        s_wait_loadcnt 0x8
        v_lshlrev_b32 v156, 2, v100
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v104
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v101
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v105
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v102
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v106
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v103
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v107
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v108, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v108
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshlrev_b32 v156, 2, v114
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v118
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v115
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v119
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v116
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v120
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v117
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v121
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v122, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v122
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:3264
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:3280
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:3328
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:3840
        global_load_dwordx4 v[208:211], v4, s[34:35] offset:3264
        global_load_dwordx4 v[212:215], v4, s[34:35] offset:3280
        global_load_dwordx4 v[216:219], v3, s[34:35] offset:3328
        global_load_dwordx4 v[220:223], v3, s[34:35] offset:3840
        s_wait_loadcnt 0x8
        v_lshrrev_b32 v156, 2, v96
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v104
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v97
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v105
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v98
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v106
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v99
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v107
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v109, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v109, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshrrev_b32 v156, 2, v110
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v118
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v111
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v119
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v112
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v120
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v113
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v121
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v123, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v123, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:4352
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:4368
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:4416
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:4928
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:4352
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:4368
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:4416
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:4928
        s_wait_loadcnt 0x8
        v_lshrrev_b32 v156, 2, v100
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v104
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v101
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v105
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v102
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v106
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v103
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v107
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v109, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v109
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshrrev_b32 v156, 2, v114
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v118
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v115
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v119
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v116
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v120
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v117
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v121
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v123, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v123
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:0
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:16
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:32
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:48
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:128
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:144
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:192
        global_load_u16 v152, v2, s[4:5] offset:208
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:0
        global_load_dwordx2 v[112:113], v1, s[28:29] offset:16
        global_load_dwordx2 v[114:115], v1, s[28:29] offset:32
        global_load_dwordx2 v[116:117], v1, s[28:29] offset:48
        global_load_dwordx2 v[118:119], v1, s[28:29] offset:128
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:144
        global_load_dwordx2 v[122:123], v2, s[28:29] offset:192
        global_load_u16 v153, v2, s[28:29] offset:208
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:5440
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:5456
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:5504
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:6016
        global_load_dwordx4 v[208:211], v4, s[34:35] offset:5440
        global_load_dwordx4 v[212:215], v4, s[34:35] offset:5456
        global_load_dwordx4 v[216:219], v3, s[34:35] offset:5504
        global_load_dwordx4 v[220:223], v3, s[34:35] offset:6016
        s_wait_loadcnt 0x18
        v_lshlrev_b32 v156, 2, v124
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v132
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v125
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v133
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v126
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v134
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v127
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v135
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v136, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v136, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshlrev_b32 v156, 2, v138
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v146
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v139
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v147
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v140
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v148
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v141
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v149
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v150, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v150, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:6528
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:6544
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:6592
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:7104
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:6528
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:6544
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:6592
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:7104
        s_wait_loadcnt 0x8
        v_lshlrev_b32 v156, 2, v128
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v132
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v129
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v133
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v130
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v134
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v131
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v135
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v136, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v136
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshlrev_b32 v156, 2, v142
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v146
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v143
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v147
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v144
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v148
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v145
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v149
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v150, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v150
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:7616
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:7632
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:7680
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:8192
        global_load_dwordx4 v[208:211], v4, s[34:35] offset:7616
        global_load_dwordx4 v[212:215], v4, s[34:35] offset:7632
        global_load_dwordx4 v[216:219], v3, s[34:35] offset:7680
        global_load_dwordx4 v[220:223], v3, s[34:35] offset:8192
        s_wait_loadcnt 0x8
        v_lshrrev_b32 v156, 2, v124
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v132
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v125
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v133
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v126
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v134
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v127
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v135
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v137, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v137, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshrrev_b32 v156, 2, v138
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v146
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v139
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v147
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v140
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v148
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v141
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v149
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v151, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v151, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        s_sub_u32 s42, 8704, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 8704
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:576
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:0
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:16
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:64
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:576
        s_wait_loadcnt 0x8
        v_lshrrev_b32 v156, 2, v128
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v132
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v129
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v133
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v130
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v134
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v131
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v135
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v137, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v137
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v24, v32, v154 :: v_dual_fmac_f32 v25, v33, v154
        v_dual_fmac_f32 v26, v34, v154 :: v_dual_fmac_f32 v27, v35, v154
        v_dual_fmac_f32 v28, v36, v154 :: v_dual_fmac_f32 v29, v37, v154
        v_dual_fmac_f32 v30, v38, v154 :: v_dual_fmac_f32 v31, v39, v154
        v_lshrrev_b32 v156, 2, v142
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v146
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v143
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v147
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v144
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v148
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v145
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v149
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v151, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v151
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v56, v32, v155 :: v_dual_fmac_f32 v57, v33, v155
        v_dual_fmac_f32 v58, v34, v155 :: v_dual_fmac_f32 v59, v35, v155
        v_dual_fmac_f32 v60, v36, v155 :: v_dual_fmac_f32 v61, v37, v155
        v_dual_fmac_f32 v62, v38, v155 :: v_dual_fmac_f32 v63, v39, v155
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:64
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:80
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:96
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:112
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:160
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:176
        global_load_dwordx2 v[136:137], v2, s[4:5] offset:200
        global_load_dwordx2 v[138:139], v1, s[28:29] offset:64
        global_load_dwordx2 v[140:141], v1, s[28:29] offset:80
        global_load_dwordx2 v[142:143], v1, s[28:29] offset:96
        global_load_dwordx2 v[144:145], v1, s[28:29] offset:112
        global_load_dwordx2 v[146:147], v1, s[28:29] offset:160
        global_load_dwordx2 v[148:149], v1, s[28:29] offset:176
        global_load_dwordx2 v[150:151], v2, s[28:29] offset:200
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 210, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 210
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
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:0
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:16
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:32
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:48
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:128
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:144
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:192
        global_load_u16 v152, v2, s[4:5] offset:208
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:0
        global_load_dwordx2 v[112:113], v1, s[28:29] offset:16
        global_load_dwordx2 v[114:115], v1, s[28:29] offset:32
        global_load_dwordx2 v[116:117], v1, s[28:29] offset:48
        global_load_dwordx2 v[118:119], v1, s[28:29] offset:128
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:144
        global_load_dwordx2 v[122:123], v2, s[28:29] offset:192
        global_load_u16 v153, v2, s[28:29] offset:208
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:576
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:1088
        global_load_dwordx4 v[180:183], v4, s[32:33] offset:1104
        global_load_dwordx4 v[184:187], v3, s[32:33] offset:1152
        global_load_dwordx4 v[188:191], v3, s[32:33] offset:1664
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:2176
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:2192
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:2240
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:2752
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:64
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:80
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:96
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:112
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:160
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:176
        global_load_dwordx2 v[136:137], v2, s[4:5] offset:200
        global_load_dwordx2 v[138:139], v1, s[28:29] offset:64
        global_load_dwordx2 v[140:141], v1, s[28:29] offset:80
        global_load_dwordx2 v[142:143], v1, s[28:29] offset:96
        global_load_dwordx2 v[144:145], v1, s[28:29] offset:112
        global_load_dwordx2 v[146:147], v1, s[28:29] offset:160
        global_load_dwordx2 v[148:149], v1, s[28:29] offset:176
        global_load_dwordx2 v[150:151], v2, s[28:29] offset:200
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 210
        s_mul_i32 s43, s15, 1088
        s_sub_u32 s42, 210, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 210
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn1:
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:3264
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:3280
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:3328
        global_load_dwordx4 v[220:223], v3, s[32:33] offset:3840
        s_wait_loadcnt 0x1e
        s_wait_loadcnt 0x1a
        v_cvt_f32_f16 v154, v152.l
        v_mul_f32 v154, 0.25, v154
        v_cvt_f32_f16 v155, v153.l
        v_mul_f32 v155, 0.25, v155
        v_lshlrev_b32 v156, 2, v96
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v104
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v97
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v105
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v98
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v106
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v99
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v107
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v108, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v108, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshlrev_b32 v156, 2, v110
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v118
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v111
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v119
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v112
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v120
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v113
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v121
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v122, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v122, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:4352
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:4368
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:4416
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:4928
        s_wait_loadcnt 0x1a
        v_lshlrev_b32 v156, 2, v100
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v104
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v101
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v105
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v102
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v106
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v103
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v107
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v108, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v108
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshlrev_b32 v156, 2, v114
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v118
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v115
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v119
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v116
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v120
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v117
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v121
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v122, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v122
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:5440
        global_load_dwordx4 v[180:183], v4, s[32:33] offset:5456
        global_load_dwordx4 v[184:187], v3, s[32:33] offset:5504
        global_load_dwordx4 v[188:191], v3, s[32:33] offset:6016
        s_wait_loadcnt 0x1a
        v_lshrrev_b32 v156, 2, v96
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v104
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v97
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v105
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v98
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v106
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v99
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v107
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v109, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v109, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshrrev_b32 v156, 2, v110
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v118
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v111
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v119
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v112
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v120
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v113
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v121
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v123, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v123, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:6528
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:6544
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:6592
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:7104
        s_wait_loadcnt 0xc
        v_lshrrev_b32 v156, 2, v100
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v104
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v101
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v105
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v102
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v106
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v103
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v107
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v109, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v109
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshrrev_b32 v156, 2, v114
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v118
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v115
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v119
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v116
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v120
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v117
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v121
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v123, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v123
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:0
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:16
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:32
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:48
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:128
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:144
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:192
        global_load_u16 v152, v2, s[4:5] offset:208
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:0
        global_load_dwordx2 v[112:113], v1, s[28:29] offset:16
        global_load_dwordx2 v[114:115], v1, s[28:29] offset:32
        global_load_dwordx2 v[116:117], v1, s[28:29] offset:48
        global_load_dwordx2 v[118:119], v1, s[28:29] offset:128
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:144
        global_load_dwordx2 v[122:123], v2, s[28:29] offset:192
        global_load_u16 v153, v2, s[28:29] offset:208
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:7616
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:7632
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:7680
        global_load_dwordx4 v[220:223], v3, s[32:33] offset:8192
        s_wait_loadcnt 0x1c
        v_lshlrev_b32 v156, 2, v124
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v132
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v125
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v133
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v126
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v134
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v127
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v135
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v136, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v136, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshlrev_b32 v156, 2, v138
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 6, v146
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v139
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 6, v147
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v140
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 6, v148
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v141
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 6, v149
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v150, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v150, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[174:175], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        s_sub_u32 s42, 8704, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 8704
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:576
        s_wait_loadcnt 0x1c
        v_lshlrev_b32 v156, 2, v128
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v132
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v129
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v133
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v130
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v134
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v131
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v135
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v136, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v136
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshlrev_b32 v156, 2, v142
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 4, v146
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshlrev_b32 v157, 2, v143
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 4, v147
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshlrev_b32 v158, 2, v144
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 4, v148
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshlrev_b32 v159, 2, v145
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 4, v149
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v150, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v150
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:1088
        global_load_dwordx4 v[180:183], v4, s[32:33] offset:1104
        global_load_dwordx4 v[184:187], v3, s[32:33] offset:1152
        global_load_dwordx4 v[188:191], v3, s[32:33] offset:1664
        s_wait_loadcnt 0x1c
        v_lshrrev_b32 v156, 2, v124
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v132
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v125
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v133
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v126
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v134
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v127
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v135
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v137, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v137, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshrrev_b32 v156, 2, v138
        v_and_b32 v156, s61, v156
        v_lshlrev_b32 v80, 2, v146
        v_and_b32 v80, s62, v80
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v139
        v_and_b32 v157, s61, v157
        v_lshlrev_b32 v81, 2, v147
        v_and_b32 v81, s62, v81
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v140
        v_and_b32 v158, s61, v158
        v_lshlrev_b32 v82, 2, v148
        v_and_b32 v82, s62, v82
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v141
        v_and_b32 v159, s61, v159
        v_lshlrev_b32 v83, 2, v149
        v_and_b32 v83, s62, v83
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v151, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v151, 8, 8
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[202:203], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:2176
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:2192
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:2240
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:2752
        s_wait_loadcnt 0xc
        v_lshrrev_b32 v156, 2, v128
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v132
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v129
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v133
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v130
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v134
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v131
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v135
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v137, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v137
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v17, v33, v154
        v_dual_fmac_f32 v18, v34, v154 :: v_dual_fmac_f32 v19, v35, v154
        v_dual_fmac_f32 v20, v36, v154 :: v_dual_fmac_f32 v21, v37, v154
        v_dual_fmac_f32 v22, v38, v154 :: v_dual_fmac_f32 v23, v39, v154
        v_lshrrev_b32 v156, 2, v142
        v_and_b32 v156, s61, v156
        v_and_b32 v80, s62, v146
        v_xor3_b32 v156, v156, v80, s63
        v_lshrrev_b32 v157, 2, v143
        v_and_b32 v157, s61, v157
        v_and_b32 v81, s62, v147
        v_xor3_b32 v157, v157, v81, s63
        v_lshrrev_b32 v158, 2, v144
        v_and_b32 v158, s61, v158
        v_and_b32 v82, s62, v148
        v_xor3_b32 v158, v158, v82, s63
        v_lshrrev_b32 v159, 2, v145
        v_and_b32 v159, s61, v159
        v_and_b32 v83, s62, v149
        v_xor3_b32 v159, v159, v83, s63
        v_bfe_i32 v5, v151, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v151
        v_cvt_f32_i32 v6, v6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[158:159], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v81, v81, v5
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v83, v83, v5
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v85, v85, v5
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v87, v87, v5
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v81, v89, v6
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v83, v91, v6
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v85, v93, v6
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v87, v95, v6
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v33, s60, v33
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v35, s60, v35
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v37, s60, v37
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v39, s60, v39
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v41, s60, v41
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v43, s60, v43
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v45, s60, v45
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v47, s60, v47
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v33, v33, v5
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v35, v35, v5
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v37, v37, v5
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v39, v39, v5
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v33, v41, v6
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v35, v43, v6
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v37, v45, v6
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v39, v47, v6
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v33, s58, v81
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v35, s58, v83
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v37, s58, v85
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v39, s58, v87
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v48, v32, v155 :: v_dual_fmac_f32 v49, v33, v155
        v_dual_fmac_f32 v50, v34, v155 :: v_dual_fmac_f32 v51, v35, v155
        v_dual_fmac_f32 v52, v36, v155 :: v_dual_fmac_f32 v53, v37, v155
        v_dual_fmac_f32 v54, v38, v155 :: v_dual_fmac_f32 v55, v39, v155
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:64
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:80
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:96
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:112
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:160
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:176
        global_load_dwordx2 v[136:137], v2, s[4:5] offset:200
        global_load_dwordx2 v[138:139], v1, s[28:29] offset:64
        global_load_dwordx2 v[140:141], v1, s[28:29] offset:80
        global_load_dwordx2 v[142:143], v1, s[28:29] offset:96
        global_load_dwordx2 v[144:145], v1, s[28:29] offset:112
        global_load_dwordx2 v[146:147], v1, s[28:29] offset:160
        global_load_dwordx2 v[148:149], v1, s[28:29] offset:176
        global_load_dwordx2 v[150:151], v2, s[28:29] offset:200
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 210, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 210
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn1
        s_branch .Lstore
.Ltiles0:
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        // the lane's block of eight and its half
        v_and_b32 v32, 7, v0
        v_mul_u32_u24 v4, 1088, v32
        v_and_b32 v32, 16, v0
        v_lshl_add_u32 v3, v32, 4, v4
        s_lshr_b32 s40, s15, 3
        global_load_dwordx4 v[176:179], v3, s[32:33] offset:64
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:576
        global_load_dword v[184:184], v4, s[32:33] offset:0
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:0
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:16
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:32
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:48
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:128
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:144
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:192
        global_load_u16 v152, v2, s[4:5] offset:208
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:0
        global_load_dwordx2 v[112:113], v1, s[28:29] offset:16
        global_load_dwordx2 v[114:115], v1, s[28:29] offset:32
        global_load_dwordx2 v[116:117], v1, s[28:29] offset:48
        global_load_dwordx2 v[118:119], v1, s[28:29] offset:128
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:144
        global_load_dwordx2 v[122:123], v2, s[28:29] offset:192
        global_load_u16 v153, v2, s[28:29] offset:208
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:64
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:80
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:96
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:112
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:160
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:176
        global_load_dwordx2 v[136:137], v2, s[4:5] offset:200
        global_load_dwordx2 v[138:139], v1, s[28:29] offset:64
        global_load_dwordx2 v[140:141], v1, s[28:29] offset:80
        global_load_dwordx2 v[142:143], v1, s[28:29] offset:96
        global_load_dwordx2 v[144:145], v1, s[28:29] offset:112
        global_load_dwordx2 v[146:147], v1, s[28:29] offset:160
        global_load_dwordx2 v[148:149], v1, s[28:29] offset:176
        global_load_dwordx2 v[150:151], v2, s[28:29] offset:200
        v_add_nc_u32 v1, 210, v1
        v_add_nc_u32 v2, 210, v2
        s_wait_loadcnt 0x1e
.Lturn0:
        // the last turn loads nothing for the next one
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, 0, -1
        v_add_nc_u32 v3, 8704, v3
        v_add_nc_u32 v4, 8704, v4
        s_mov_b32 exec_lo, s42
        global_load_dwordx4 v[185:188], v3, s[32:33] offset:64
        global_load_dwordx4 v[189:192], v3, s[32:33] offset:576
        global_load_dword v[193:193], v4, s[32:33] offset:0
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x11
        v_cvt_f32_f16 v154, v152.l
        v_mul_f32 v154, 0.25, v154
        v_cvt_f32_f16 v155, v153.l
        v_mul_f32 v155, 0.25, v155
        v_lshlrev_b32 v200, 2, v96
        v_lshlrev_b32 v201, 2, v97
        v_lshlrev_b32 v202, 2, v98
        v_lshlrev_b32 v203, 2, v99
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_lshlrev_b32 v204, 6, v104
        v_lshlrev_b32 v205, 6, v105
        v_lshlrev_b32 v206, 6, v106
        v_lshlrev_b32 v207, 6, v107
        v_and_b32 v204, s62, v204
        v_and_b32 v205, s62, v205
        v_and_b32 v206, s62, v206
        v_and_b32 v207, s62, v207
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v108, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v108, 8, 8
        v_cvt_f32_i32 v6, v6
        v_lshlrev_b32 v208, 2, v110
        v_lshlrev_b32 v209, 2, v111
        v_lshlrev_b32 v210, 2, v112
        v_lshlrev_b32 v211, 2, v113
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_lshlrev_b32 v212, 6, v118
        v_lshlrev_b32 v213, 6, v119
        v_lshlrev_b32 v214, 6, v120
        v_lshlrev_b32 v215, 6, v121
        v_and_b32 v212, s62, v212
        v_and_b32 v213, s62, v213
        v_and_b32 v214, s62, v214
        v_and_b32 v215, s62, v215
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v122, 0, 8
        v_cvt_f32_i32 v216, v216
        v_bfe_i32 v217, v122, 8, 8
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v219, s60, v219
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v227, s60, v227
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v235, s60, v235
        v_dual_subrev_f32 v40, s60, v40 :: v_dual_subrev_f32 v243, s60, v243
        v_dual_mul_f32 v80, v80, v5 :: v_dual_mul_f32 v219, v219, v216
        v_dual_mul_f32 v32, v32, v5 :: v_dual_mul_f32 v235, v235, v216
        v_dual_fmac_f32 v80, v88, v6 :: v_dual_fmac_f32 v219, v227, v217
        v_dual_fmac_f32 v32, v40, v6 :: v_dual_fmac_f32 v235, v243, v217
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v235, s58, v219
        v_mul_f32_dpp v32, v184, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v235, v184, v235 row_share:0 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v32, v154 :: v_dual_fmac_f32 v49, v235, v155
        v_lshlrev_b32 v200, 2, v100
        v_lshlrev_b32 v201, 2, v101
        v_lshlrev_b32 v202, 2, v102
        v_lshlrev_b32 v203, 2, v103
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_lshlrev_b32 v204, 4, v104
        v_lshlrev_b32 v205, 4, v105
        v_lshlrev_b32 v206, 4, v106
        v_lshlrev_b32 v207, 4, v107
        v_and_b32 v204, s62, v204
        v_and_b32 v205, s62, v205
        v_and_b32 v206, s62, v206
        v_and_b32 v207, s62, v207
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v108, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v108
        v_cvt_f32_i32 v6, v6
        v_lshlrev_b32 v208, 2, v114
        v_lshlrev_b32 v209, 2, v115
        v_lshlrev_b32 v210, 2, v116
        v_lshlrev_b32 v211, 2, v117
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_lshlrev_b32 v212, 4, v118
        v_lshlrev_b32 v213, 4, v119
        v_lshlrev_b32 v214, 4, v120
        v_lshlrev_b32 v215, 4, v121
        v_and_b32 v212, s62, v212
        v_and_b32 v213, s62, v213
        v_and_b32 v214, s62, v214
        v_and_b32 v215, s62, v215
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v122, 16, 8
        v_cvt_f32_i32 v216, v216
        v_ashrrev_i32 v217, 24, v122
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v81, s60, v81 :: v_dual_subrev_f32 v220, s60, v220
        v_dual_subrev_f32 v89, s60, v89 :: v_dual_subrev_f32 v228, s60, v228
        v_dual_subrev_f32 v33, s60, v33 :: v_dual_subrev_f32 v236, s60, v236
        v_dual_subrev_f32 v41, s60, v41 :: v_dual_subrev_f32 v244, s60, v244
        v_dual_mul_f32 v81, v81, v5 :: v_dual_mul_f32 v220, v220, v216
        v_dual_mul_f32 v33, v33, v5 :: v_dual_mul_f32 v236, v236, v216
        v_dual_fmac_f32 v81, v89, v6 :: v_dual_fmac_f32 v220, v228, v217
        v_dual_fmac_f32 v33, v41, v6 :: v_dual_fmac_f32 v236, v244, v217
        v_dual_fmac_f32 v33, s58, v81 :: v_dual_fmac_f32 v236, s58, v220
        v_mul_f32_dpp v33, v184, v33 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v236, v184, v236 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v33, v154 :: v_dual_fmac_f32 v49, v236, v155
        v_lshrrev_b32 v200, 2, v96
        v_lshrrev_b32 v201, 2, v97
        v_lshrrev_b32 v202, 2, v98
        v_lshrrev_b32 v203, 2, v99
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_lshlrev_b32 v204, 2, v104
        v_lshlrev_b32 v205, 2, v105
        v_lshlrev_b32 v206, 2, v106
        v_lshlrev_b32 v207, 2, v107
        v_and_b32 v204, s62, v204
        v_and_b32 v205, s62, v205
        v_and_b32 v206, s62, v206
        v_and_b32 v207, s62, v207
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v109, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v109, 8, 8
        v_cvt_f32_i32 v6, v6
        v_lshrrev_b32 v208, 2, v110
        v_lshrrev_b32 v209, 2, v111
        v_lshrrev_b32 v210, 2, v112
        v_lshrrev_b32 v211, 2, v113
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_lshlrev_b32 v212, 2, v118
        v_lshlrev_b32 v213, 2, v119
        v_lshlrev_b32 v214, 2, v120
        v_lshlrev_b32 v215, 2, v121
        v_and_b32 v212, s62, v212
        v_and_b32 v213, s62, v213
        v_and_b32 v214, s62, v214
        v_and_b32 v215, s62, v215
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v123, 0, 8
        v_cvt_f32_i32 v216, v216
        v_bfe_i32 v217, v123, 8, 8
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v221, s60, v221
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v229, s60, v229
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v237, s60, v237
        v_dual_subrev_f32 v42, s60, v42 :: v_dual_subrev_f32 v245, s60, v245
        v_dual_mul_f32 v82, v82, v5 :: v_dual_mul_f32 v221, v221, v216
        v_dual_mul_f32 v34, v34, v5 :: v_dual_mul_f32 v237, v237, v216
        v_dual_fmac_f32 v82, v90, v6 :: v_dual_fmac_f32 v221, v229, v217
        v_dual_fmac_f32 v34, v42, v6 :: v_dual_fmac_f32 v237, v245, v217
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v237, s58, v221
        v_mul_f32_dpp v34, v184, v34 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v237, v184, v237 row_share:2 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v34, v154 :: v_dual_fmac_f32 v49, v237, v155
        v_lshrrev_b32 v200, 2, v100
        v_lshrrev_b32 v201, 2, v101
        v_lshrrev_b32 v202, 2, v102
        v_lshrrev_b32 v203, 2, v103
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_and_b32 v204, s62, v104
        v_and_b32 v205, s62, v105
        v_and_b32 v206, s62, v106
        v_and_b32 v207, s62, v107
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v109, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v109
        v_cvt_f32_i32 v6, v6
        v_lshrrev_b32 v208, 2, v114
        v_lshrrev_b32 v209, 2, v115
        v_lshrrev_b32 v210, 2, v116
        v_lshrrev_b32 v211, 2, v117
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_and_b32 v212, s62, v118
        v_and_b32 v213, s62, v119
        v_and_b32 v214, s62, v120
        v_and_b32 v215, s62, v121
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v123, 16, 8
        v_cvt_f32_i32 v216, v216
        v_ashrrev_i32 v217, 24, v123
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v83, s60, v83 :: v_dual_subrev_f32 v222, s60, v222
        v_dual_subrev_f32 v91, s60, v91 :: v_dual_subrev_f32 v230, s60, v230
        v_dual_subrev_f32 v35, s60, v35 :: v_dual_subrev_f32 v238, s60, v238
        v_dual_subrev_f32 v43, s60, v43 :: v_dual_subrev_f32 v246, s60, v246
        v_dual_mul_f32 v83, v83, v5 :: v_dual_mul_f32 v222, v222, v216
        v_dual_mul_f32 v35, v35, v5 :: v_dual_mul_f32 v238, v238, v216
        v_dual_fmac_f32 v83, v91, v6 :: v_dual_fmac_f32 v222, v230, v217
        v_dual_fmac_f32 v35, v43, v6 :: v_dual_fmac_f32 v238, v246, v217
        v_dual_fmac_f32 v35, s58, v83 :: v_dual_fmac_f32 v238, s58, v222
        v_mul_f32_dpp v35, v184, v35 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v238, v184, v238 row_share:3 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v35, v154 :: v_dual_fmac_f32 v49, v238, v155
        s_mov_b32 exec_lo, s42
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:0
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:16
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:32
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:48
        global_load_dwordx2 v[104:105], v1, s[4:5] offset:128
        global_load_dwordx2 v[106:107], v1, s[4:5] offset:144
        global_load_dwordx2 v[108:109], v2, s[4:5] offset:192
        global_load_u16 v152, v2, s[4:5] offset:208
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:0
        global_load_dwordx2 v[112:113], v1, s[28:29] offset:16
        global_load_dwordx2 v[114:115], v1, s[28:29] offset:32
        global_load_dwordx2 v[116:117], v1, s[28:29] offset:48
        global_load_dwordx2 v[118:119], v1, s[28:29] offset:128
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:144
        global_load_dwordx2 v[122:123], v2, s[28:29] offset:192
        global_load_u16 v153, v2, s[28:29] offset:208
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x13
        v_lshlrev_b32 v200, 2, v124
        v_lshlrev_b32 v201, 2, v125
        v_lshlrev_b32 v202, 2, v126
        v_lshlrev_b32 v203, 2, v127
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_lshlrev_b32 v204, 6, v132
        v_lshlrev_b32 v205, 6, v133
        v_lshlrev_b32 v206, 6, v134
        v_lshlrev_b32 v207, 6, v135
        v_and_b32 v204, s62, v204
        v_and_b32 v205, s62, v205
        v_and_b32 v206, s62, v206
        v_and_b32 v207, s62, v207
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v136, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v136, 8, 8
        v_cvt_f32_i32 v6, v6
        v_lshlrev_b32 v208, 2, v138
        v_lshlrev_b32 v209, 2, v139
        v_lshlrev_b32 v210, 2, v140
        v_lshlrev_b32 v211, 2, v141
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_lshlrev_b32 v212, 6, v146
        v_lshlrev_b32 v213, 6, v147
        v_lshlrev_b32 v214, 6, v148
        v_lshlrev_b32 v215, 6, v149
        v_and_b32 v212, s62, v212
        v_and_b32 v213, s62, v213
        v_and_b32 v214, s62, v214
        v_and_b32 v215, s62, v215
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v150, 0, 8
        v_cvt_f32_i32 v216, v216
        v_bfe_i32 v217, v150, 8, 8
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v223, s60, v223
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v231, s60, v231
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v239, s60, v239
        v_dual_subrev_f32 v44, s60, v44 :: v_dual_subrev_f32 v247, s60, v247
        v_dual_mul_f32 v84, v84, v5 :: v_dual_mul_f32 v223, v223, v216
        v_dual_mul_f32 v36, v36, v5 :: v_dual_mul_f32 v239, v239, v216
        v_dual_fmac_f32 v84, v92, v6 :: v_dual_fmac_f32 v223, v231, v217
        v_dual_fmac_f32 v36, v44, v6 :: v_dual_fmac_f32 v239, v247, v217
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v239, s58, v223
        v_mul_f32_dpp v36, v184, v36 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v239, v184, v239 row_share:4 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v36, v154 :: v_dual_fmac_f32 v49, v239, v155
        v_lshlrev_b32 v200, 2, v128
        v_lshlrev_b32 v201, 2, v129
        v_lshlrev_b32 v202, 2, v130
        v_lshlrev_b32 v203, 2, v131
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_lshlrev_b32 v204, 4, v132
        v_lshlrev_b32 v205, 4, v133
        v_lshlrev_b32 v206, 4, v134
        v_lshlrev_b32 v207, 4, v135
        v_and_b32 v204, s62, v204
        v_and_b32 v205, s62, v205
        v_and_b32 v206, s62, v206
        v_and_b32 v207, s62, v207
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v136, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v136
        v_cvt_f32_i32 v6, v6
        v_lshlrev_b32 v208, 2, v142
        v_lshlrev_b32 v209, 2, v143
        v_lshlrev_b32 v210, 2, v144
        v_lshlrev_b32 v211, 2, v145
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_lshlrev_b32 v212, 4, v146
        v_lshlrev_b32 v213, 4, v147
        v_lshlrev_b32 v214, 4, v148
        v_lshlrev_b32 v215, 4, v149
        v_and_b32 v212, s62, v212
        v_and_b32 v213, s62, v213
        v_and_b32 v214, s62, v214
        v_and_b32 v215, s62, v215
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v150, 16, 8
        v_cvt_f32_i32 v216, v216
        v_ashrrev_i32 v217, 24, v150
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v85, s60, v85 :: v_dual_subrev_f32 v224, s60, v224
        v_dual_subrev_f32 v93, s60, v93 :: v_dual_subrev_f32 v232, s60, v232
        v_dual_subrev_f32 v37, s60, v37 :: v_dual_subrev_f32 v240, s60, v240
        v_dual_subrev_f32 v45, s60, v45 :: v_dual_subrev_f32 v248, s60, v248
        v_dual_mul_f32 v85, v85, v5 :: v_dual_mul_f32 v224, v224, v216
        v_dual_mul_f32 v37, v37, v5 :: v_dual_mul_f32 v240, v240, v216
        v_dual_fmac_f32 v85, v93, v6 :: v_dual_fmac_f32 v224, v232, v217
        v_dual_fmac_f32 v37, v45, v6 :: v_dual_fmac_f32 v240, v248, v217
        v_dual_fmac_f32 v37, s58, v85 :: v_dual_fmac_f32 v240, s58, v224
        v_mul_f32_dpp v37, v184, v37 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v240, v184, v240 row_share:5 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v37, v154 :: v_dual_fmac_f32 v49, v240, v155
        v_lshrrev_b32 v200, 2, v124
        v_lshrrev_b32 v201, 2, v125
        v_lshrrev_b32 v202, 2, v126
        v_lshrrev_b32 v203, 2, v127
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_lshlrev_b32 v204, 2, v132
        v_lshlrev_b32 v205, 2, v133
        v_lshlrev_b32 v206, 2, v134
        v_lshlrev_b32 v207, 2, v135
        v_and_b32 v204, s62, v204
        v_and_b32 v205, s62, v205
        v_and_b32 v206, s62, v206
        v_and_b32 v207, s62, v207
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v137, 0, 8
        v_cvt_f32_i32 v5, v5
        v_bfe_i32 v6, v137, 8, 8
        v_cvt_f32_i32 v6, v6
        v_lshrrev_b32 v208, 2, v138
        v_lshrrev_b32 v209, 2, v139
        v_lshrrev_b32 v210, 2, v140
        v_lshrrev_b32 v211, 2, v141
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_lshlrev_b32 v212, 2, v146
        v_lshlrev_b32 v213, 2, v147
        v_lshlrev_b32 v214, 2, v148
        v_lshlrev_b32 v215, 2, v149
        v_and_b32 v212, s62, v212
        v_and_b32 v213, s62, v213
        v_and_b32 v214, s62, v214
        v_and_b32 v215, s62, v215
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v151, 0, 8
        v_cvt_f32_i32 v216, v216
        v_bfe_i32 v217, v151, 8, 8
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v225, s60, v225
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v233, s60, v233
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v241, s60, v241
        v_dual_subrev_f32 v46, s60, v46 :: v_dual_subrev_f32 v249, s60, v249
        v_dual_mul_f32 v86, v86, v5 :: v_dual_mul_f32 v225, v225, v216
        v_dual_mul_f32 v38, v38, v5 :: v_dual_mul_f32 v241, v241, v216
        v_dual_fmac_f32 v86, v94, v6 :: v_dual_fmac_f32 v225, v233, v217
        v_dual_fmac_f32 v38, v46, v6 :: v_dual_fmac_f32 v241, v249, v217
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v241, s58, v225
        v_mul_f32_dpp v38, v184, v38 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v241, v184, v241 row_share:6 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v38, v154 :: v_dual_fmac_f32 v49, v241, v155
        v_lshrrev_b32 v200, 2, v128
        v_lshrrev_b32 v201, 2, v129
        v_lshrrev_b32 v202, 2, v130
        v_lshrrev_b32 v203, 2, v131
        v_and_b32 v200, s61, v200
        v_and_b32 v201, s61, v201
        v_and_b32 v202, s61, v202
        v_and_b32 v203, s61, v203
        v_and_b32 v204, s62, v132
        v_and_b32 v205, s62, v133
        v_and_b32 v206, s62, v134
        v_and_b32 v207, s62, v135
        v_xor3_b32 v200, v200, v204, s63
        v_xor3_b32 v201, v201, v205, s63
        v_xor3_b32 v202, v202, v206, s63
        v_xor3_b32 v203, v203, v207, s63
        v_bfe_i32 v5, v137, 16, 8
        v_cvt_f32_i32 v5, v5
        v_ashrrev_i32 v6, 24, v137
        v_cvt_f32_i32 v6, v6
        v_lshrrev_b32 v208, 2, v142
        v_lshrrev_b32 v209, 2, v143
        v_lshrrev_b32 v210, 2, v144
        v_lshrrev_b32 v211, 2, v145
        v_and_b32 v208, s61, v208
        v_and_b32 v209, s61, v209
        v_and_b32 v210, s61, v210
        v_and_b32 v211, s61, v211
        v_and_b32 v212, s62, v146
        v_and_b32 v213, s62, v147
        v_and_b32 v214, s62, v148
        v_and_b32 v215, s62, v149
        v_xor3_b32 v208, v208, v212, s63
        v_xor3_b32 v209, v209, v213, s63
        v_xor3_b32 v210, v210, v214, s63
        v_xor3_b32 v211, v211, v215, s63
        v_bfe_i32 v216, v151, 16, 8
        v_cvt_f32_i32 v216, v216
        v_ashrrev_i32 v217, 24, v151
        v_cvt_f32_i32 v217, v217
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[178:179], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[182:183], v[202:203], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[227:234], v[178:179], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[243:250], v[182:183], v[210:211], v[8:15] neg_lo:[1,1,0]
        v_dual_subrev_f32 v87, s60, v87 :: v_dual_subrev_f32 v226, s60, v226
        v_dual_subrev_f32 v95, s60, v95 :: v_dual_subrev_f32 v234, s60, v234
        v_dual_subrev_f32 v39, s60, v39 :: v_dual_subrev_f32 v242, s60, v242
        v_dual_subrev_f32 v47, s60, v47 :: v_dual_subrev_f32 v250, s60, v250
        v_dual_mul_f32 v87, v87, v5 :: v_dual_mul_f32 v226, v226, v216
        v_dual_mul_f32 v39, v39, v5 :: v_dual_mul_f32 v242, v242, v216
        v_dual_fmac_f32 v87, v95, v6 :: v_dual_fmac_f32 v226, v234, v217
        v_dual_fmac_f32 v39, v47, v6 :: v_dual_fmac_f32 v242, v250, v217
        v_dual_fmac_f32 v39, s58, v87 :: v_dual_fmac_f32 v242, s58, v226
        v_mul_f32_dpp v39, v184, v39 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v242, v184, v242 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v39, v154 :: v_dual_fmac_f32 v49, v242, v155
        s_mov_b32 exec_lo, s42
        global_load_dwordx2 v[124:125], v1, s[4:5] offset:64
        global_load_dwordx2 v[126:127], v1, s[4:5] offset:80
        global_load_dwordx2 v[128:129], v1, s[4:5] offset:96
        global_load_dwordx2 v[130:131], v1, s[4:5] offset:112
        global_load_dwordx2 v[132:133], v1, s[4:5] offset:160
        global_load_dwordx2 v[134:135], v1, s[4:5] offset:176
        global_load_dwordx2 v[136:137], v2, s[4:5] offset:200
        global_load_dwordx2 v[138:139], v1, s[28:29] offset:64
        global_load_dwordx2 v[140:141], v1, s[28:29] offset:80
        global_load_dwordx2 v[142:143], v1, s[28:29] offset:96
        global_load_dwordx2 v[144:145], v1, s[28:29] offset:112
        global_load_dwordx2 v[146:147], v1, s[28:29] offset:160
        global_load_dwordx2 v[148:149], v1, s[28:29] offset:176
        global_load_dwordx2 v[150:151], v2, s[28:29] offset:200
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v1, 210, v1
        v_add_nc_u32 v2, 210, v2
        s_wait_loadcnt 0x1e
        v_dual_mov_b32 v176, v185 :: v_dual_mov_b32 v177, v186
        v_dual_mov_b32 v178, v187 :: v_dual_mov_b32 v179, v188
        v_dual_mov_b32 v180, v189 :: v_dual_mov_b32 v181, v190
        v_dual_mov_b32 v182, v191 :: v_dual_mov_b32 v183, v192
        v_mov_b32 v184, v193
        s_sub_u32 s40, s40, 1
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn0
        // the sums lie in the lower lanes, those of a token there is none of are zero
        v_mov_b32 v48, v49
        v_mov_b32 v49, 0
        s_mov_b32 exec_lo, 0xffff0000
        v_mov_b32 v16, 0
        v_mov_b32 v48, 0
        s_mov_b32 exec_lo, -1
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
