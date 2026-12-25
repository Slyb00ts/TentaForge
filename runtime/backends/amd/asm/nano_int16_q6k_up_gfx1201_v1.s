// =============================================================================
// File: nano_int16_q6k_up_gfx1201_v1.s
// Description: Q6_K rows by Q16B32 token tiles on the integer matrix unit, activated and stored as Q16B32 token tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int16_q6k_up_gfx1201_v1.s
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
.Lstore:
        // the last turn's loads land in registers the stores use
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mul_i32 s28, s27, 1088
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        v_mov_b32 v95, 0x46fefe00
        v_mov_b32 v94, 0
        v_and_b32 v7, 15, v0
        v_lshrrev_b32 v10, 4, v0
        v_lshrrev_b32 v8, 3, v7
        v_and_b32 v9, 7, v0
        v_lshlrev_b32 v5, 7, v10
        v_lshl_add_u32 v6, v10, 3, v9
        v_lshlrev_b32 v6, 2, v6
        v_lshl_add_u32 v5, v8, 8, v5
        v_add_nc_u32 v5, v5, v9
        v_maximum_f32 v16, v16, 0
        v_maximum_f32 v17, v17, 0
        v_maximum_f32 v18, v18, 0
        v_maximum_f32 v19, v19, 0
        v_maximum_f32 v20, v20, 0
        v_maximum_f32 v21, v21, 0
        v_maximum_f32 v22, v22, 0
        v_maximum_f32 v23, v23, 0
        v_maximum_f32 v48, v48, 0
        v_maximum_f32 v49, v49, 0
        v_maximum_f32 v50, v50, 0
        v_maximum_f32 v51, v51, 0
        v_maximum_f32 v52, v52, 0
        v_maximum_f32 v53, v53, 0
        v_maximum_f32 v54, v54, 0
        v_maximum_f32 v55, v55, 0
        v_dual_mul_f32 v16, 0x3d800000, v16 :: v_dual_mul_f32 v17, 0x3d800000, v17
        v_dual_mul_f32 v18, 0x3d800000, v18 :: v_dual_mul_f32 v19, 0x3d800000, v19
        v_dual_mul_f32 v20, 0x3d800000, v20 :: v_dual_mul_f32 v21, 0x3d800000, v21
        v_dual_mul_f32 v22, 0x3d800000, v22 :: v_dual_mul_f32 v23, 0x3d800000, v23
        v_dual_mul_f32 v48, 0x3d800000, v48 :: v_dual_mul_f32 v49, 0x3d800000, v49
        v_dual_mul_f32 v50, 0x3d800000, v50 :: v_dual_mul_f32 v51, 0x3d800000, v51
        v_dual_mul_f32 v52, 0x3d800000, v52 :: v_dual_mul_f32 v53, 0x3d800000, v53
        v_dual_mul_f32 v54, 0x3d800000, v54 :: v_dual_mul_f32 v55, 0x3d800000, v55
        v_dual_mul_f32 v96, 0xc038aa3b, v16 :: v_dual_mul_f32 v97, 0xc038aa3b, v17
        v_dual_mul_f32 v98, 0xc038aa3b, v18 :: v_dual_mul_f32 v99, 0xc038aa3b, v19
        v_dual_mul_f32 v100, 0xc038aa3b, v20 :: v_dual_mul_f32 v101, 0xc038aa3b, v21
        v_dual_mul_f32 v102, 0xc038aa3b, v22 :: v_dual_mul_f32 v103, 0xc038aa3b, v23
        v_dual_mul_f32 v104, 0xc038aa3b, v48 :: v_dual_mul_f32 v105, 0xc038aa3b, v49
        v_dual_mul_f32 v106, 0xc038aa3b, v50 :: v_dual_mul_f32 v107, 0xc038aa3b, v51
        v_dual_mul_f32 v108, 0xc038aa3b, v52 :: v_dual_mul_f32 v109, 0xc038aa3b, v53
        v_dual_mul_f32 v110, 0xc038aa3b, v54 :: v_dual_mul_f32 v111, 0xc038aa3b, v55
        v_exp_f32 v96, v96
        v_exp_f32 v97, v97
        v_exp_f32 v98, v98
        v_exp_f32 v99, v99
        v_exp_f32 v100, v100
        v_exp_f32 v101, v101
        v_exp_f32 v102, v102
        v_exp_f32 v103, v103
        v_exp_f32 v104, v104
        v_exp_f32 v105, v105
        v_exp_f32 v106, v106
        v_exp_f32 v107, v107
        v_exp_f32 v108, v108
        v_exp_f32 v109, v109
        v_exp_f32 v110, v110
        v_exp_f32 v111, v111
        v_dual_mul_f32 v112, v16, v16 :: v_dual_mul_f32 v113, v17, v17
        v_dual_mul_f32 v114, v18, v18 :: v_dual_mul_f32 v115, v19, v19
        v_dual_mul_f32 v116, v20, v20 :: v_dual_mul_f32 v117, v21, v21
        v_dual_mul_f32 v118, v22, v22 :: v_dual_mul_f32 v119, v23, v23
        v_dual_mul_f32 v120, v48, v48 :: v_dual_mul_f32 v121, v49, v49
        v_dual_mul_f32 v122, v50, v50 :: v_dual_mul_f32 v123, v51, v51
        v_dual_mul_f32 v124, v52, v52 :: v_dual_mul_f32 v125, v53, v53
        v_dual_mul_f32 v126, v54, v54 :: v_dual_mul_f32 v127, v55, v55
        v_mov_b32 v128, 0x3cb327a4
        v_mov_b32 v129, 0x3cb327a4
        v_mov_b32 v130, 0x3cb327a4
        v_mov_b32 v131, 0x3cb327a4
        v_mov_b32 v132, 0x3cb327a4
        v_mov_b32 v133, 0x3cb327a4
        v_mov_b32 v134, 0x3cb327a4
        v_mov_b32 v135, 0x3cb327a4
        v_mov_b32 v136, 0x3cb327a4
        v_mov_b32 v137, 0x3cb327a4
        v_mov_b32 v138, 0x3cb327a4
        v_mov_b32 v139, 0x3cb327a4
        v_mov_b32 v140, 0x3cb327a4
        v_mov_b32 v141, 0x3cb327a4
        v_mov_b32 v142, 0x3cb327a4
        v_mov_b32 v143, 0x3cb327a4
        v_dual_sub_f32 v144, 1.0, v96 :: v_dual_sub_f32 v145, 1.0, v97
        v_dual_sub_f32 v146, 1.0, v98 :: v_dual_sub_f32 v147, 1.0, v99
        v_dual_sub_f32 v148, 1.0, v100 :: v_dual_sub_f32 v149, 1.0, v101
        v_dual_sub_f32 v150, 1.0, v102 :: v_dual_sub_f32 v151, 1.0, v103
        v_dual_sub_f32 v152, 1.0, v104 :: v_dual_sub_f32 v153, 1.0, v105
        v_dual_sub_f32 v154, 1.0, v106 :: v_dual_sub_f32 v155, 1.0, v107
        v_dual_sub_f32 v156, 1.0, v108 :: v_dual_sub_f32 v157, 1.0, v109
        v_dual_sub_f32 v158, 1.0, v110 :: v_dual_sub_f32 v159, 1.0, v111
        v_dual_add_f32 v160, 1.0, v96 :: v_dual_add_f32 v161, 1.0, v97
        v_dual_add_f32 v162, 1.0, v98 :: v_dual_add_f32 v163, 1.0, v99
        v_dual_add_f32 v164, 1.0, v100 :: v_dual_add_f32 v165, 1.0, v101
        v_dual_add_f32 v166, 1.0, v102 :: v_dual_add_f32 v167, 1.0, v103
        v_dual_add_f32 v168, 1.0, v104 :: v_dual_add_f32 v169, 1.0, v105
        v_dual_add_f32 v170, 1.0, v106 :: v_dual_add_f32 v171, 1.0, v107
        v_dual_add_f32 v172, 1.0, v108 :: v_dual_add_f32 v173, 1.0, v109
        v_dual_add_f32 v174, 1.0, v110 :: v_dual_add_f32 v175, 1.0, v111
        v_rcp_f32 v160, v160
        v_rcp_f32 v161, v161
        v_rcp_f32 v162, v162
        v_rcp_f32 v163, v163
        v_rcp_f32 v164, v164
        v_rcp_f32 v165, v165
        v_rcp_f32 v166, v166
        v_rcp_f32 v167, v167
        v_rcp_f32 v168, v168
        v_rcp_f32 v169, v169
        v_rcp_f32 v170, v170
        v_rcp_f32 v171, v171
        v_rcp_f32 v172, v172
        v_rcp_f32 v173, v173
        v_rcp_f32 v174, v174
        v_rcp_f32 v175, v175
        v_dual_fmaak_f32 v128, v128, v112, 0xbd5d0dd1 :: v_dual_fmaak_f32 v129, v129, v113, 0xbd5d0dd1
        v_dual_fmaak_f32 v130, v130, v114, 0xbd5d0dd1 :: v_dual_fmaak_f32 v131, v131, v115, 0xbd5d0dd1
        v_dual_fmaak_f32 v132, v132, v116, 0xbd5d0dd1 :: v_dual_fmaak_f32 v133, v133, v117, 0xbd5d0dd1
        v_dual_fmaak_f32 v134, v134, v118, 0xbd5d0dd1 :: v_dual_fmaak_f32 v135, v135, v119, 0xbd5d0dd1
        v_dual_fmaak_f32 v136, v136, v120, 0xbd5d0dd1 :: v_dual_fmaak_f32 v137, v137, v121, 0xbd5d0dd1
        v_dual_fmaak_f32 v138, v138, v122, 0xbd5d0dd1 :: v_dual_fmaak_f32 v139, v139, v123, 0xbd5d0dd1
        v_dual_fmaak_f32 v140, v140, v124, 0xbd5d0dd1 :: v_dual_fmaak_f32 v141, v141, v125, 0xbd5d0dd1
        v_dual_fmaak_f32 v142, v142, v126, 0xbd5d0dd1 :: v_dual_fmaak_f32 v143, v143, v127, 0xbd5d0dd1
        v_dual_fmaak_f32 v128, v128, v112, 0x3e088889 :: v_dual_fmaak_f32 v129, v129, v113, 0x3e088889
        v_dual_fmaak_f32 v130, v130, v114, 0x3e088889 :: v_dual_fmaak_f32 v131, v131, v115, 0x3e088889
        v_dual_fmaak_f32 v132, v132, v116, 0x3e088889 :: v_dual_fmaak_f32 v133, v133, v117, 0x3e088889
        v_dual_fmaak_f32 v134, v134, v118, 0x3e088889 :: v_dual_fmaak_f32 v135, v135, v119, 0x3e088889
        v_dual_fmaak_f32 v136, v136, v120, 0x3e088889 :: v_dual_fmaak_f32 v137, v137, v121, 0x3e088889
        v_dual_fmaak_f32 v138, v138, v122, 0x3e088889 :: v_dual_fmaak_f32 v139, v139, v123, 0x3e088889
        v_dual_fmaak_f32 v140, v140, v124, 0x3e088889 :: v_dual_fmaak_f32 v141, v141, v125, 0x3e088889
        v_dual_fmaak_f32 v142, v142, v126, 0x3e088889 :: v_dual_fmaak_f32 v143, v143, v127, 0x3e088889
        v_dual_fmaak_f32 v128, v128, v112, 0xbeaaaaab :: v_dual_fmaak_f32 v129, v129, v113, 0xbeaaaaab
        v_dual_fmaak_f32 v130, v130, v114, 0xbeaaaaab :: v_dual_fmaak_f32 v131, v131, v115, 0xbeaaaaab
        v_dual_fmaak_f32 v132, v132, v116, 0xbeaaaaab :: v_dual_fmaak_f32 v133, v133, v117, 0xbeaaaaab
        v_dual_fmaak_f32 v134, v134, v118, 0xbeaaaaab :: v_dual_fmaak_f32 v135, v135, v119, 0xbeaaaaab
        v_dual_fmaak_f32 v136, v136, v120, 0xbeaaaaab :: v_dual_fmaak_f32 v137, v137, v121, 0xbeaaaaab
        v_dual_fmaak_f32 v138, v138, v122, 0xbeaaaaab :: v_dual_fmaak_f32 v139, v139, v123, 0xbeaaaaab
        v_dual_fmaak_f32 v140, v140, v124, 0xbeaaaaab :: v_dual_fmaak_f32 v141, v141, v125, 0xbeaaaaab
        v_dual_fmaak_f32 v142, v142, v126, 0xbeaaaaab :: v_dual_fmaak_f32 v143, v143, v127, 0xbeaaaaab
        v_fma_f32 v128, v128, v112, 1.0
        v_fma_f32 v129, v129, v113, 1.0
        v_fma_f32 v130, v130, v114, 1.0
        v_fma_f32 v131, v131, v115, 1.0
        v_fma_f32 v132, v132, v116, 1.0
        v_fma_f32 v133, v133, v117, 1.0
        v_fma_f32 v134, v134, v118, 1.0
        v_fma_f32 v135, v135, v119, 1.0
        v_fma_f32 v136, v136, v120, 1.0
        v_fma_f32 v137, v137, v121, 1.0
        v_fma_f32 v138, v138, v122, 1.0
        v_fma_f32 v139, v139, v123, 1.0
        v_fma_f32 v140, v140, v124, 1.0
        v_fma_f32 v141, v141, v125, 1.0
        v_fma_f32 v142, v142, v126, 1.0
        v_fma_f32 v143, v143, v127, 1.0
        v_dual_mul_f32 v128, v128, v16 :: v_dual_mul_f32 v129, v129, v17
        v_dual_mul_f32 v130, v130, v18 :: v_dual_mul_f32 v131, v131, v19
        v_dual_mul_f32 v132, v132, v20 :: v_dual_mul_f32 v133, v133, v21
        v_dual_mul_f32 v134, v134, v22 :: v_dual_mul_f32 v135, v135, v23
        v_dual_mul_f32 v136, v136, v48 :: v_dual_mul_f32 v137, v137, v49
        v_dual_mul_f32 v138, v138, v50 :: v_dual_mul_f32 v139, v139, v51
        v_dual_mul_f32 v140, v140, v52 :: v_dual_mul_f32 v141, v141, v53
        v_dual_mul_f32 v142, v142, v54 :: v_dual_mul_f32 v143, v143, v55
        v_dual_mul_f32 v144, v144, v160 :: v_dual_mul_f32 v145, v145, v161
        v_dual_mul_f32 v146, v146, v162 :: v_dual_mul_f32 v147, v147, v163
        v_dual_mul_f32 v148, v148, v164 :: v_dual_mul_f32 v149, v149, v165
        v_dual_mul_f32 v150, v150, v166 :: v_dual_mul_f32 v151, v151, v167
        v_dual_mul_f32 v152, v152, v168 :: v_dual_mul_f32 v153, v153, v169
        v_dual_mul_f32 v154, v154, v170 :: v_dual_mul_f32 v155, v155, v171
        v_dual_mul_f32 v156, v156, v172 :: v_dual_mul_f32 v157, v157, v173
        v_dual_mul_f32 v158, v158, v174 :: v_dual_mul_f32 v159, v159, v175
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v16
        v_cndmask_b32 v16, v144, v128, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v145, v129, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, v146, v130, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v147, v131, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v148, v132, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, v149, v133, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v150, v134, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v151, v135, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v48, v152, v136, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v49
        s_wait_alu 0xfffd
        v_cndmask_b32 v49, v153, v137, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v50
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v154, v138, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v155, v139, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v52
        s_wait_alu 0xfffd
        v_cndmask_b32 v52, v156, v140, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v53
        s_wait_alu 0xfffd
        v_cndmask_b32 v53, v157, v141, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v54
        s_wait_alu 0xfffd
        v_cndmask_b32 v54, v158, v142, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, v159, v143, vcc_lo
        v_dual_mul_f32 v16, 0x41800000, v16 :: v_dual_mul_f32 v17, 0x41800000, v17
        v_dual_mul_f32 v18, 0x41800000, v18 :: v_dual_mul_f32 v19, 0x41800000, v19
        v_dual_mul_f32 v20, 0x41800000, v20 :: v_dual_mul_f32 v21, 0x41800000, v21
        v_dual_mul_f32 v22, 0x41800000, v22 :: v_dual_mul_f32 v23, 0x41800000, v23
        v_dual_mul_f32 v48, 0x41800000, v48 :: v_dual_mul_f32 v49, 0x41800000, v49
        v_dual_mul_f32 v50, 0x41800000, v50 :: v_dual_mul_f32 v51, 0x41800000, v51
        v_dual_mul_f32 v52, 0x41800000, v52 :: v_dual_mul_f32 v53, 0x41800000, v53
        v_dual_mul_f32 v54, 0x41800000, v54 :: v_dual_mul_f32 v55, 0x41800000, v55
        v_dual_mul_f32 v16, v16, v16 :: v_dual_mul_f32 v17, v17, v17
        v_dual_mul_f32 v18, v18, v18 :: v_dual_mul_f32 v19, v19, v19
        v_dual_mul_f32 v20, v20, v20 :: v_dual_mul_f32 v21, v21, v21
        v_dual_mul_f32 v22, v22, v22 :: v_dual_mul_f32 v23, v23, v23
        v_dual_mul_f32 v48, v48, v48 :: v_dual_mul_f32 v49, v49, v49
        v_dual_mul_f32 v50, v50, v50 :: v_dual_mul_f32 v51, v51, v51
        v_dual_mul_f32 v52, v52, v52 :: v_dual_mul_f32 v53, v53, v53
        v_dual_mul_f32 v54, v54, v54 :: v_dual_mul_f32 v55, v55, v55
        // each token's largest value, over both row tiles and the sixteen lanes of its half
        v_maximum_f32 v96, v16, v48
        v_maximum_f32 v97, v17, v49
        v_maximum_f32 v98, v18, v50
        v_maximum_f32 v99, v19, v51
        v_maximum_f32 v100, v20, v52
        v_maximum_f32 v101, v21, v53
        v_maximum_f32 v102, v22, v54
        v_maximum_f32 v103, v23, v55
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:1 row_mask:0xf bank_mask:0xf
        // lane 16 h + e of v88 takes token 8 h + e, and past the live tokens zero
        s_mov_b32 exec_lo, 0x1010101
        v_mov_b32 v88, v96
        s_mov_b32 exec_lo, 0x2020202
        v_mov_b32 v88, v97
        s_mov_b32 exec_lo, 0x4040404
        v_mov_b32 v88, v98
        s_mov_b32 exec_lo, 0x8080808
        v_mov_b32 v88, v99
        s_mov_b32 exec_lo, 0x10101010
        v_mov_b32 v88, v100
        s_mov_b32 exec_lo, 0x20202020
        v_mov_b32 v88, v101
        s_mov_b32 exec_lo, 0x40404040
        v_mov_b32 v88, v102
        s_mov_b32 exec_lo, 0x80808080
        v_mov_b32 v88, v103
        s_mov_b32 exec_lo, -1
        v_lshl_add_u32 v89, v10, 3, v9
        v_add_nc_u32 v89, 0, v89
        v_cmp_gt_u32 vcc_lo, s49, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, 0, v88, vcc_lo
        v_div_scale_f32 v104, null, v95, v95, v88
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v88, v95, v88
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v90, v104, v95, v88
        v_div_scale_f32 v104, null, v88, v88, v95
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v95, v88, v95
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v91, v104, v88, v95
        v_cmp_class_f32 s21, v88, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v88
        s_or_b32 vcc_lo, s21, s22
        v_cndmask_b32_e64 v90, v90, 0, s22
        v_cndmask_b32_e64 v90, v90, 0x7fc00000, s21
        s_wait_alu 0xfffe
        v_cndmask_b32 v91, v91, v94, vcc_lo
        s_mov_b32 exec_lo, 0x00ff00ff
        global_store_dword v6, v90, s[8:9]
        s_mov_b32 exec_lo, -1
        v_mul_f32_dpp v16, v91, v16 dpp8:[0,0,0,0,0,0,0,0]
        v_mul_f32_dpp v48, v91, v48 dpp8:[0,0,0,0,0,0,0,0]
        v_add_f32 v16, s59, v16
        v_lshrrev_b32 v92, 8, v16
        global_store_byte v5, v92, s[8:9] offset:64
        v_xor_b32 v16, 0x80, v16
        global_store_byte v5, v16, s[8:9] offset:576
        v_add_f32 v48, s59, v48
        v_lshrrev_b32 v92, 8, v48
        global_store_byte v5, v92, s[8:9] offset:72
        v_xor_b32 v48, 0x80, v48
        global_store_byte v5, v48, s[8:9] offset:584
        v_mul_f32_dpp v17, v91, v17 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_f32_dpp v49, v91, v49 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v17, s59, v17
        v_lshrrev_b32 v92, 8, v17
        global_store_byte v5, v92, s[8:9] offset:80
        v_xor_b32 v17, 0x80, v17
        global_store_byte v5, v17, s[8:9] offset:592
        v_add_f32 v49, s59, v49
        v_lshrrev_b32 v92, 8, v49
        global_store_byte v5, v92, s[8:9] offset:88
        v_xor_b32 v49, 0x80, v49
        global_store_byte v5, v49, s[8:9] offset:600
        v_mul_f32_dpp v18, v91, v18 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_f32_dpp v50, v91, v50 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v18, s59, v18
        v_lshrrev_b32 v92, 8, v18
        global_store_byte v5, v92, s[8:9] offset:96
        v_xor_b32 v18, 0x80, v18
        global_store_byte v5, v18, s[8:9] offset:608
        v_add_f32 v50, s59, v50
        v_lshrrev_b32 v92, 8, v50
        global_store_byte v5, v92, s[8:9] offset:104
        v_xor_b32 v50, 0x80, v50
        global_store_byte v5, v50, s[8:9] offset:616
        v_mul_f32_dpp v19, v91, v19 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_f32_dpp v51, v91, v51 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v19, s59, v19
        v_lshrrev_b32 v92, 8, v19
        global_store_byte v5, v92, s[8:9] offset:112
        v_xor_b32 v19, 0x80, v19
        global_store_byte v5, v19, s[8:9] offset:624
        v_add_f32 v51, s59, v51
        v_lshrrev_b32 v92, 8, v51
        global_store_byte v5, v92, s[8:9] offset:120
        v_xor_b32 v51, 0x80, v51
        global_store_byte v5, v51, s[8:9] offset:632
        v_mul_f32_dpp v20, v91, v20 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_f32_dpp v52, v91, v52 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v20, s59, v20
        v_lshrrev_b32 v92, 8, v20
        global_store_byte v5, v92, s[8:9] offset:128
        v_xor_b32 v20, 0x80, v20
        global_store_byte v5, v20, s[8:9] offset:640
        v_add_f32 v52, s59, v52
        v_lshrrev_b32 v92, 8, v52
        global_store_byte v5, v92, s[8:9] offset:136
        v_xor_b32 v52, 0x80, v52
        global_store_byte v5, v52, s[8:9] offset:648
        v_mul_f32_dpp v21, v91, v21 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_f32_dpp v53, v91, v53 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v21, s59, v21
        v_lshrrev_b32 v92, 8, v21
        global_store_byte v5, v92, s[8:9] offset:144
        v_xor_b32 v21, 0x80, v21
        global_store_byte v5, v21, s[8:9] offset:656
        v_add_f32 v53, s59, v53
        v_lshrrev_b32 v92, 8, v53
        global_store_byte v5, v92, s[8:9] offset:152
        v_xor_b32 v53, 0x80, v53
        global_store_byte v5, v53, s[8:9] offset:664
        v_mul_f32_dpp v22, v91, v22 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_f32_dpp v54, v91, v54 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v22, s59, v22
        v_lshrrev_b32 v92, 8, v22
        global_store_byte v5, v92, s[8:9] offset:160
        v_xor_b32 v22, 0x80, v22
        global_store_byte v5, v22, s[8:9] offset:672
        v_add_f32 v54, s59, v54
        v_lshrrev_b32 v92, 8, v54
        global_store_byte v5, v92, s[8:9] offset:168
        v_xor_b32 v54, 0x80, v54
        global_store_byte v5, v54, s[8:9] offset:680
        v_mul_f32_dpp v23, v91, v23 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_f32_dpp v55, v91, v55 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v23, s59, v23
        v_lshrrev_b32 v92, 8, v23
        global_store_byte v5, v92, s[8:9] offset:176
        v_xor_b32 v23, 0x80, v23
        global_store_byte v5, v23, s[8:9] offset:688
        v_add_f32 v55, s59, v55
        v_lshrrev_b32 v92, 8, v55
        global_store_byte v5, v92, s[8:9] offset:184
        v_xor_b32 v55, 0x80, v55
        global_store_byte v5, v55, s[8:9] offset:696
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Ldone
        s_add_u32 s8, s8, s17
        s_addc_u32 s9, s9, 0
        v_maximum_f32 v24, v24, 0
        v_maximum_f32 v25, v25, 0
        v_maximum_f32 v26, v26, 0
        v_maximum_f32 v27, v27, 0
        v_maximum_f32 v28, v28, 0
        v_maximum_f32 v29, v29, 0
        v_maximum_f32 v30, v30, 0
        v_maximum_f32 v31, v31, 0
        v_maximum_f32 v56, v56, 0
        v_maximum_f32 v57, v57, 0
        v_maximum_f32 v58, v58, 0
        v_maximum_f32 v59, v59, 0
        v_maximum_f32 v60, v60, 0
        v_maximum_f32 v61, v61, 0
        v_maximum_f32 v62, v62, 0
        v_maximum_f32 v63, v63, 0
        v_dual_mul_f32 v24, 0x3d800000, v24 :: v_dual_mul_f32 v25, 0x3d800000, v25
        v_dual_mul_f32 v26, 0x3d800000, v26 :: v_dual_mul_f32 v27, 0x3d800000, v27
        v_dual_mul_f32 v28, 0x3d800000, v28 :: v_dual_mul_f32 v29, 0x3d800000, v29
        v_dual_mul_f32 v30, 0x3d800000, v30 :: v_dual_mul_f32 v31, 0x3d800000, v31
        v_dual_mul_f32 v56, 0x3d800000, v56 :: v_dual_mul_f32 v57, 0x3d800000, v57
        v_dual_mul_f32 v58, 0x3d800000, v58 :: v_dual_mul_f32 v59, 0x3d800000, v59
        v_dual_mul_f32 v60, 0x3d800000, v60 :: v_dual_mul_f32 v61, 0x3d800000, v61
        v_dual_mul_f32 v62, 0x3d800000, v62 :: v_dual_mul_f32 v63, 0x3d800000, v63
        v_dual_mul_f32 v96, 0xc038aa3b, v24 :: v_dual_mul_f32 v97, 0xc038aa3b, v25
        v_dual_mul_f32 v98, 0xc038aa3b, v26 :: v_dual_mul_f32 v99, 0xc038aa3b, v27
        v_dual_mul_f32 v100, 0xc038aa3b, v28 :: v_dual_mul_f32 v101, 0xc038aa3b, v29
        v_dual_mul_f32 v102, 0xc038aa3b, v30 :: v_dual_mul_f32 v103, 0xc038aa3b, v31
        v_dual_mul_f32 v104, 0xc038aa3b, v56 :: v_dual_mul_f32 v105, 0xc038aa3b, v57
        v_dual_mul_f32 v106, 0xc038aa3b, v58 :: v_dual_mul_f32 v107, 0xc038aa3b, v59
        v_dual_mul_f32 v108, 0xc038aa3b, v60 :: v_dual_mul_f32 v109, 0xc038aa3b, v61
        v_dual_mul_f32 v110, 0xc038aa3b, v62 :: v_dual_mul_f32 v111, 0xc038aa3b, v63
        v_exp_f32 v96, v96
        v_exp_f32 v97, v97
        v_exp_f32 v98, v98
        v_exp_f32 v99, v99
        v_exp_f32 v100, v100
        v_exp_f32 v101, v101
        v_exp_f32 v102, v102
        v_exp_f32 v103, v103
        v_exp_f32 v104, v104
        v_exp_f32 v105, v105
        v_exp_f32 v106, v106
        v_exp_f32 v107, v107
        v_exp_f32 v108, v108
        v_exp_f32 v109, v109
        v_exp_f32 v110, v110
        v_exp_f32 v111, v111
        v_dual_mul_f32 v112, v24, v24 :: v_dual_mul_f32 v113, v25, v25
        v_dual_mul_f32 v114, v26, v26 :: v_dual_mul_f32 v115, v27, v27
        v_dual_mul_f32 v116, v28, v28 :: v_dual_mul_f32 v117, v29, v29
        v_dual_mul_f32 v118, v30, v30 :: v_dual_mul_f32 v119, v31, v31
        v_dual_mul_f32 v120, v56, v56 :: v_dual_mul_f32 v121, v57, v57
        v_dual_mul_f32 v122, v58, v58 :: v_dual_mul_f32 v123, v59, v59
        v_dual_mul_f32 v124, v60, v60 :: v_dual_mul_f32 v125, v61, v61
        v_dual_mul_f32 v126, v62, v62 :: v_dual_mul_f32 v127, v63, v63
        v_mov_b32 v128, 0x3cb327a4
        v_mov_b32 v129, 0x3cb327a4
        v_mov_b32 v130, 0x3cb327a4
        v_mov_b32 v131, 0x3cb327a4
        v_mov_b32 v132, 0x3cb327a4
        v_mov_b32 v133, 0x3cb327a4
        v_mov_b32 v134, 0x3cb327a4
        v_mov_b32 v135, 0x3cb327a4
        v_mov_b32 v136, 0x3cb327a4
        v_mov_b32 v137, 0x3cb327a4
        v_mov_b32 v138, 0x3cb327a4
        v_mov_b32 v139, 0x3cb327a4
        v_mov_b32 v140, 0x3cb327a4
        v_mov_b32 v141, 0x3cb327a4
        v_mov_b32 v142, 0x3cb327a4
        v_mov_b32 v143, 0x3cb327a4
        v_dual_sub_f32 v144, 1.0, v96 :: v_dual_sub_f32 v145, 1.0, v97
        v_dual_sub_f32 v146, 1.0, v98 :: v_dual_sub_f32 v147, 1.0, v99
        v_dual_sub_f32 v148, 1.0, v100 :: v_dual_sub_f32 v149, 1.0, v101
        v_dual_sub_f32 v150, 1.0, v102 :: v_dual_sub_f32 v151, 1.0, v103
        v_dual_sub_f32 v152, 1.0, v104 :: v_dual_sub_f32 v153, 1.0, v105
        v_dual_sub_f32 v154, 1.0, v106 :: v_dual_sub_f32 v155, 1.0, v107
        v_dual_sub_f32 v156, 1.0, v108 :: v_dual_sub_f32 v157, 1.0, v109
        v_dual_sub_f32 v158, 1.0, v110 :: v_dual_sub_f32 v159, 1.0, v111
        v_dual_add_f32 v160, 1.0, v96 :: v_dual_add_f32 v161, 1.0, v97
        v_dual_add_f32 v162, 1.0, v98 :: v_dual_add_f32 v163, 1.0, v99
        v_dual_add_f32 v164, 1.0, v100 :: v_dual_add_f32 v165, 1.0, v101
        v_dual_add_f32 v166, 1.0, v102 :: v_dual_add_f32 v167, 1.0, v103
        v_dual_add_f32 v168, 1.0, v104 :: v_dual_add_f32 v169, 1.0, v105
        v_dual_add_f32 v170, 1.0, v106 :: v_dual_add_f32 v171, 1.0, v107
        v_dual_add_f32 v172, 1.0, v108 :: v_dual_add_f32 v173, 1.0, v109
        v_dual_add_f32 v174, 1.0, v110 :: v_dual_add_f32 v175, 1.0, v111
        v_rcp_f32 v160, v160
        v_rcp_f32 v161, v161
        v_rcp_f32 v162, v162
        v_rcp_f32 v163, v163
        v_rcp_f32 v164, v164
        v_rcp_f32 v165, v165
        v_rcp_f32 v166, v166
        v_rcp_f32 v167, v167
        v_rcp_f32 v168, v168
        v_rcp_f32 v169, v169
        v_rcp_f32 v170, v170
        v_rcp_f32 v171, v171
        v_rcp_f32 v172, v172
        v_rcp_f32 v173, v173
        v_rcp_f32 v174, v174
        v_rcp_f32 v175, v175
        v_dual_fmaak_f32 v128, v128, v112, 0xbd5d0dd1 :: v_dual_fmaak_f32 v129, v129, v113, 0xbd5d0dd1
        v_dual_fmaak_f32 v130, v130, v114, 0xbd5d0dd1 :: v_dual_fmaak_f32 v131, v131, v115, 0xbd5d0dd1
        v_dual_fmaak_f32 v132, v132, v116, 0xbd5d0dd1 :: v_dual_fmaak_f32 v133, v133, v117, 0xbd5d0dd1
        v_dual_fmaak_f32 v134, v134, v118, 0xbd5d0dd1 :: v_dual_fmaak_f32 v135, v135, v119, 0xbd5d0dd1
        v_dual_fmaak_f32 v136, v136, v120, 0xbd5d0dd1 :: v_dual_fmaak_f32 v137, v137, v121, 0xbd5d0dd1
        v_dual_fmaak_f32 v138, v138, v122, 0xbd5d0dd1 :: v_dual_fmaak_f32 v139, v139, v123, 0xbd5d0dd1
        v_dual_fmaak_f32 v140, v140, v124, 0xbd5d0dd1 :: v_dual_fmaak_f32 v141, v141, v125, 0xbd5d0dd1
        v_dual_fmaak_f32 v142, v142, v126, 0xbd5d0dd1 :: v_dual_fmaak_f32 v143, v143, v127, 0xbd5d0dd1
        v_dual_fmaak_f32 v128, v128, v112, 0x3e088889 :: v_dual_fmaak_f32 v129, v129, v113, 0x3e088889
        v_dual_fmaak_f32 v130, v130, v114, 0x3e088889 :: v_dual_fmaak_f32 v131, v131, v115, 0x3e088889
        v_dual_fmaak_f32 v132, v132, v116, 0x3e088889 :: v_dual_fmaak_f32 v133, v133, v117, 0x3e088889
        v_dual_fmaak_f32 v134, v134, v118, 0x3e088889 :: v_dual_fmaak_f32 v135, v135, v119, 0x3e088889
        v_dual_fmaak_f32 v136, v136, v120, 0x3e088889 :: v_dual_fmaak_f32 v137, v137, v121, 0x3e088889
        v_dual_fmaak_f32 v138, v138, v122, 0x3e088889 :: v_dual_fmaak_f32 v139, v139, v123, 0x3e088889
        v_dual_fmaak_f32 v140, v140, v124, 0x3e088889 :: v_dual_fmaak_f32 v141, v141, v125, 0x3e088889
        v_dual_fmaak_f32 v142, v142, v126, 0x3e088889 :: v_dual_fmaak_f32 v143, v143, v127, 0x3e088889
        v_dual_fmaak_f32 v128, v128, v112, 0xbeaaaaab :: v_dual_fmaak_f32 v129, v129, v113, 0xbeaaaaab
        v_dual_fmaak_f32 v130, v130, v114, 0xbeaaaaab :: v_dual_fmaak_f32 v131, v131, v115, 0xbeaaaaab
        v_dual_fmaak_f32 v132, v132, v116, 0xbeaaaaab :: v_dual_fmaak_f32 v133, v133, v117, 0xbeaaaaab
        v_dual_fmaak_f32 v134, v134, v118, 0xbeaaaaab :: v_dual_fmaak_f32 v135, v135, v119, 0xbeaaaaab
        v_dual_fmaak_f32 v136, v136, v120, 0xbeaaaaab :: v_dual_fmaak_f32 v137, v137, v121, 0xbeaaaaab
        v_dual_fmaak_f32 v138, v138, v122, 0xbeaaaaab :: v_dual_fmaak_f32 v139, v139, v123, 0xbeaaaaab
        v_dual_fmaak_f32 v140, v140, v124, 0xbeaaaaab :: v_dual_fmaak_f32 v141, v141, v125, 0xbeaaaaab
        v_dual_fmaak_f32 v142, v142, v126, 0xbeaaaaab :: v_dual_fmaak_f32 v143, v143, v127, 0xbeaaaaab
        v_fma_f32 v128, v128, v112, 1.0
        v_fma_f32 v129, v129, v113, 1.0
        v_fma_f32 v130, v130, v114, 1.0
        v_fma_f32 v131, v131, v115, 1.0
        v_fma_f32 v132, v132, v116, 1.0
        v_fma_f32 v133, v133, v117, 1.0
        v_fma_f32 v134, v134, v118, 1.0
        v_fma_f32 v135, v135, v119, 1.0
        v_fma_f32 v136, v136, v120, 1.0
        v_fma_f32 v137, v137, v121, 1.0
        v_fma_f32 v138, v138, v122, 1.0
        v_fma_f32 v139, v139, v123, 1.0
        v_fma_f32 v140, v140, v124, 1.0
        v_fma_f32 v141, v141, v125, 1.0
        v_fma_f32 v142, v142, v126, 1.0
        v_fma_f32 v143, v143, v127, 1.0
        v_dual_mul_f32 v128, v128, v24 :: v_dual_mul_f32 v129, v129, v25
        v_dual_mul_f32 v130, v130, v26 :: v_dual_mul_f32 v131, v131, v27
        v_dual_mul_f32 v132, v132, v28 :: v_dual_mul_f32 v133, v133, v29
        v_dual_mul_f32 v134, v134, v30 :: v_dual_mul_f32 v135, v135, v31
        v_dual_mul_f32 v136, v136, v56 :: v_dual_mul_f32 v137, v137, v57
        v_dual_mul_f32 v138, v138, v58 :: v_dual_mul_f32 v139, v139, v59
        v_dual_mul_f32 v140, v140, v60 :: v_dual_mul_f32 v141, v141, v61
        v_dual_mul_f32 v142, v142, v62 :: v_dual_mul_f32 v143, v143, v63
        v_dual_mul_f32 v144, v144, v160 :: v_dual_mul_f32 v145, v145, v161
        v_dual_mul_f32 v146, v146, v162 :: v_dual_mul_f32 v147, v147, v163
        v_dual_mul_f32 v148, v148, v164 :: v_dual_mul_f32 v149, v149, v165
        v_dual_mul_f32 v150, v150, v166 :: v_dual_mul_f32 v151, v151, v167
        v_dual_mul_f32 v152, v152, v168 :: v_dual_mul_f32 v153, v153, v169
        v_dual_mul_f32 v154, v154, v170 :: v_dual_mul_f32 v155, v155, v171
        v_dual_mul_f32 v156, v156, v172 :: v_dual_mul_f32 v157, v157, v173
        v_dual_mul_f32 v158, v158, v174 :: v_dual_mul_f32 v159, v159, v175
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v24
        s_wait_alu 0xfffd
        v_cndmask_b32 v24, v144, v128, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v25
        s_wait_alu 0xfffd
        v_cndmask_b32 v25, v145, v129, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v26
        s_wait_alu 0xfffd
        v_cndmask_b32 v26, v146, v130, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, v147, v131, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v28, v148, v132, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v29, v149, v133, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v30, v150, v134, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v151, v135, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v56, v152, v136, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v57
        s_wait_alu 0xfffd
        v_cndmask_b32 v57, v153, v137, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v58
        s_wait_alu 0xfffd
        v_cndmask_b32 v58, v154, v138, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v155, v139, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v60
        s_wait_alu 0xfffd
        v_cndmask_b32 v60, v156, v140, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v61
        s_wait_alu 0xfffd
        v_cndmask_b32 v61, v157, v141, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v62
        s_wait_alu 0xfffd
        v_cndmask_b32 v62, v158, v142, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, v159, v143, vcc_lo
        v_dual_mul_f32 v24, 0x41800000, v24 :: v_dual_mul_f32 v25, 0x41800000, v25
        v_dual_mul_f32 v26, 0x41800000, v26 :: v_dual_mul_f32 v27, 0x41800000, v27
        v_dual_mul_f32 v28, 0x41800000, v28 :: v_dual_mul_f32 v29, 0x41800000, v29
        v_dual_mul_f32 v30, 0x41800000, v30 :: v_dual_mul_f32 v31, 0x41800000, v31
        v_dual_mul_f32 v56, 0x41800000, v56 :: v_dual_mul_f32 v57, 0x41800000, v57
        v_dual_mul_f32 v58, 0x41800000, v58 :: v_dual_mul_f32 v59, 0x41800000, v59
        v_dual_mul_f32 v60, 0x41800000, v60 :: v_dual_mul_f32 v61, 0x41800000, v61
        v_dual_mul_f32 v62, 0x41800000, v62 :: v_dual_mul_f32 v63, 0x41800000, v63
        v_dual_mul_f32 v24, v24, v24 :: v_dual_mul_f32 v25, v25, v25
        v_dual_mul_f32 v26, v26, v26 :: v_dual_mul_f32 v27, v27, v27
        v_dual_mul_f32 v28, v28, v28 :: v_dual_mul_f32 v29, v29, v29
        v_dual_mul_f32 v30, v30, v30 :: v_dual_mul_f32 v31, v31, v31
        v_dual_mul_f32 v56, v56, v56 :: v_dual_mul_f32 v57, v57, v57
        v_dual_mul_f32 v58, v58, v58 :: v_dual_mul_f32 v59, v59, v59
        v_dual_mul_f32 v60, v60, v60 :: v_dual_mul_f32 v61, v61, v61
        v_dual_mul_f32 v62, v62, v62 :: v_dual_mul_f32 v63, v63, v63
        // each token's largest value, over both row tiles and the sixteen lanes of its half
        v_maximum_f32 v96, v24, v56
        v_maximum_f32 v97, v25, v57
        v_maximum_f32 v98, v26, v58
        v_maximum_f32 v99, v27, v59
        v_maximum_f32 v100, v28, v60
        v_maximum_f32 v101, v29, v61
        v_maximum_f32 v102, v30, v62
        v_maximum_f32 v103, v31, v63
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v96, v96, v96 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v97, v97, v97 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v98, v98, v98 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v99, v99, v99 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v100, v100, v100 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v101, v101, v101 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v102, v102, v102 row_ror:1 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v103, v103, v103 row_ror:1 row_mask:0xf bank_mask:0xf
        // lane 16 h + e of v88 takes token 8 h + e, and past the live tokens zero
        s_mov_b32 exec_lo, 0x1010101
        v_mov_b32 v88, v96
        s_mov_b32 exec_lo, 0x2020202
        v_mov_b32 v88, v97
        s_mov_b32 exec_lo, 0x4040404
        v_mov_b32 v88, v98
        s_mov_b32 exec_lo, 0x8080808
        v_mov_b32 v88, v99
        s_mov_b32 exec_lo, 0x10101010
        v_mov_b32 v88, v100
        s_mov_b32 exec_lo, 0x20202020
        v_mov_b32 v88, v101
        s_mov_b32 exec_lo, 0x40404040
        v_mov_b32 v88, v102
        s_mov_b32 exec_lo, 0x80808080
        v_mov_b32 v88, v103
        s_mov_b32 exec_lo, -1
        v_lshl_add_u32 v89, v10, 3, v9
        v_add_nc_u32 v89, 16, v89
        v_cmp_gt_u32 vcc_lo, s49, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, 0, v88, vcc_lo
        v_div_scale_f32 v104, null, v95, v95, v88
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v88, v95, v88
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v90, v104, v95, v88
        v_div_scale_f32 v104, null, v88, v88, v95
        v_rcp_f32 v105, v104
        v_xor_b32 v104, 0x80000000, v104
        v_fma_f32 v106, v104, v105, 1.0
        v_fmac_f32 v105, v106, v105
        v_div_scale_f32 v106, vcc_lo, v95, v88, v95
        v_mul_f32 v107, v106, v105
        v_fma_f32 v108, v104, v107, v106
        v_fmac_f32 v107, v108, v105
        v_fmac_f32 v106, v104, v107
        s_wait_alu 0xfffd
        v_div_fmas_f32 v104, v106, v105, v107
        v_div_fixup_f32 v91, v104, v88, v95
        v_cmp_class_f32 s21, v88, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v88
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v90, v90, 0, s22
        v_cndmask_b32_e64 v90, v90, 0x7fc00000, s21
        s_wait_alu 0xfffe
        v_cndmask_b32 v91, v91, v94, vcc_lo
        s_mov_b32 exec_lo, 0x00ff00ff
        global_store_dword v6, v90, s[8:9]
        s_mov_b32 exec_lo, -1
        v_mul_f32_dpp v24, v91, v24 dpp8:[0,0,0,0,0,0,0,0]
        v_mul_f32_dpp v56, v91, v56 dpp8:[0,0,0,0,0,0,0,0]
        v_add_f32 v24, s59, v24
        v_lshrrev_b32 v92, 8, v24
        global_store_byte v5, v92, s[8:9] offset:64
        v_xor_b32 v24, 0x80, v24
        global_store_byte v5, v24, s[8:9] offset:576
        v_add_f32 v56, s59, v56
        v_lshrrev_b32 v92, 8, v56
        global_store_byte v5, v92, s[8:9] offset:72
        v_xor_b32 v56, 0x80, v56
        global_store_byte v5, v56, s[8:9] offset:584
        v_mul_f32_dpp v25, v91, v25 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_f32_dpp v57, v91, v57 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v25, s59, v25
        v_lshrrev_b32 v92, 8, v25
        global_store_byte v5, v92, s[8:9] offset:80
        v_xor_b32 v25, 0x80, v25
        global_store_byte v5, v25, s[8:9] offset:592
        v_add_f32 v57, s59, v57
        v_lshrrev_b32 v92, 8, v57
        global_store_byte v5, v92, s[8:9] offset:88
        v_xor_b32 v57, 0x80, v57
        global_store_byte v5, v57, s[8:9] offset:600
        v_mul_f32_dpp v26, v91, v26 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_f32_dpp v58, v91, v58 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v26, s59, v26
        v_lshrrev_b32 v92, 8, v26
        global_store_byte v5, v92, s[8:9] offset:96
        v_xor_b32 v26, 0x80, v26
        global_store_byte v5, v26, s[8:9] offset:608
        v_add_f32 v58, s59, v58
        v_lshrrev_b32 v92, 8, v58
        global_store_byte v5, v92, s[8:9] offset:104
        v_xor_b32 v58, 0x80, v58
        global_store_byte v5, v58, s[8:9] offset:616
        v_mul_f32_dpp v27, v91, v27 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_f32_dpp v59, v91, v59 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v27, s59, v27
        v_lshrrev_b32 v92, 8, v27
        global_store_byte v5, v92, s[8:9] offset:112
        v_xor_b32 v27, 0x80, v27
        global_store_byte v5, v27, s[8:9] offset:624
        v_add_f32 v59, s59, v59
        v_lshrrev_b32 v92, 8, v59
        global_store_byte v5, v92, s[8:9] offset:120
        v_xor_b32 v59, 0x80, v59
        global_store_byte v5, v59, s[8:9] offset:632
        v_mul_f32_dpp v28, v91, v28 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_f32_dpp v60, v91, v60 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v28, s59, v28
        v_lshrrev_b32 v92, 8, v28
        global_store_byte v5, v92, s[8:9] offset:128
        v_xor_b32 v28, 0x80, v28
        global_store_byte v5, v28, s[8:9] offset:640
        v_add_f32 v60, s59, v60
        v_lshrrev_b32 v92, 8, v60
        global_store_byte v5, v92, s[8:9] offset:136
        v_xor_b32 v60, 0x80, v60
        global_store_byte v5, v60, s[8:9] offset:648
        v_mul_f32_dpp v29, v91, v29 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_f32_dpp v61, v91, v61 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v29, s59, v29
        v_lshrrev_b32 v92, 8, v29
        global_store_byte v5, v92, s[8:9] offset:144
        v_xor_b32 v29, 0x80, v29
        global_store_byte v5, v29, s[8:9] offset:656
        v_add_f32 v61, s59, v61
        v_lshrrev_b32 v92, 8, v61
        global_store_byte v5, v92, s[8:9] offset:152
        v_xor_b32 v61, 0x80, v61
        global_store_byte v5, v61, s[8:9] offset:664
        v_mul_f32_dpp v30, v91, v30 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_f32_dpp v62, v91, v62 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v30, s59, v30
        v_lshrrev_b32 v92, 8, v30
        global_store_byte v5, v92, s[8:9] offset:160
        v_xor_b32 v30, 0x80, v30
        global_store_byte v5, v30, s[8:9] offset:672
        v_add_f32 v62, s59, v62
        v_lshrrev_b32 v92, 8, v62
        global_store_byte v5, v92, s[8:9] offset:168
        v_xor_b32 v62, 0x80, v62
        global_store_byte v5, v62, s[8:9] offset:680
        v_mul_f32_dpp v31, v91, v31 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_f32_dpp v63, v91, v63 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v31, s59, v31
        v_lshrrev_b32 v92, 8, v31
        global_store_byte v5, v92, s[8:9] offset:176
        v_xor_b32 v31, 0x80, v31
        global_store_byte v5, v31, s[8:9] offset:688
        v_add_f32 v63, s59, v63
        v_lshrrev_b32 v92, 8, v63
        global_store_byte v5, v92, s[8:9] offset:184
        v_xor_b32 v63, 0x80, v63
        global_store_byte v5, v63, s[8:9] offset:696
.Ldone:
        s_endpgm
