// =============================================================================
// File: nano_int8_q6k_gfx1201_v1.s
// Description: Q6_K rows by Q8B32 token tiles on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int8_q6k_gfx1201_v1.s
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
        s_cmp_gt_u32 s49, 16
        s_cselect_b32 s30, s30, 0
        s_add_u32 s34, s32, s30
        s_addc_u32 s35, s33, 0
        s_cmp_gt_u32 s49, 32
        s_cselect_b32 s30, s30, 0
        s_add_u32 s36, s34, s30
        s_addc_u32 s37, s35, 0
        s_cmp_gt_u32 s49, 48
        s_cselect_b32 s30, s30, 0
        s_add_u32 s38, s36, s30
        s_addc_u32 s39, s37, 0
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
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:0
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:16
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:64
        global_load_dwordx4 v[184:187], v4, s[36:37] offset:0
        global_load_dwordx4 v[188:191], v4, s[36:37] offset:16
        global_load_dwordx4 v[192:195], v3, s[36:37] offset:64
        global_load_dwordx4 v[196:199], v4, s[38:39] offset:0
        global_load_dwordx4 v[200:203], v4, s[38:39] offset:16
        global_load_dwordx4 v[204:207], v3, s[38:39] offset:64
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
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 210, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 210
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn4:
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:576
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:592
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:640
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:576
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:592
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:640
        global_load_dwordx4 v[232:235], v4, s[36:37] offset:576
        global_load_dwordx4 v[236:239], v4, s[36:37] offset:592
        global_load_dwordx4 v[240:243], v3, s[36:37] offset:640
        global_load_dwordx4 v[244:247], v4, s[38:39] offset:576
        global_load_dwordx4 v[248:251], v4, s[38:39] offset:592
        global_load_dwordx4 v[252:255], v3, s[38:39] offset:640
        s_wait_loadcnt 0x26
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:1152
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:1168
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:1216
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:1152
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:1168
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:1216
        global_load_dwordx4 v[184:187], v4, s[36:37] offset:1152
        global_load_dwordx4 v[188:191], v4, s[36:37] offset:1168
        global_load_dwordx4 v[192:195], v3, s[36:37] offset:1216
        global_load_dwordx4 v[196:199], v4, s[38:39] offset:1152
        global_load_dwordx4 v[200:203], v4, s[38:39] offset:1168
        global_load_dwordx4 v[204:207], v3, s[38:39] offset:1216
        s_wait_loadcnt 0xc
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:1728
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:1744
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:1792
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:1728
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:1744
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:1792
        global_load_dwordx4 v[232:235], v4, s[36:37] offset:1728
        global_load_dwordx4 v[236:239], v4, s[36:37] offset:1744
        global_load_dwordx4 v[240:243], v3, s[36:37] offset:1792
        global_load_dwordx4 v[244:247], v4, s[38:39] offset:1728
        global_load_dwordx4 v[248:251], v4, s[38:39] offset:1744
        global_load_dwordx4 v[252:255], v3, s[38:39] offset:1792
        s_wait_loadcnt 0xc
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:2304
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:2320
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:2368
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:2304
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:2320
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:2368
        global_load_dwordx4 v[184:187], v4, s[36:37] offset:2304
        global_load_dwordx4 v[188:191], v4, s[36:37] offset:2320
        global_load_dwordx4 v[192:195], v3, s[36:37] offset:2368
        global_load_dwordx4 v[196:199], v4, s[38:39] offset:2304
        global_load_dwordx4 v[200:203], v4, s[38:39] offset:2320
        global_load_dwordx4 v[204:207], v3, s[38:39] offset:2368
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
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
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:2880
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:2896
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:2944
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:2880
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:2896
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:2944
        global_load_dwordx4 v[232:235], v4, s[36:37] offset:2880
        global_load_dwordx4 v[236:239], v4, s[36:37] offset:2896
        global_load_dwordx4 v[240:243], v3, s[36:37] offset:2944
        global_load_dwordx4 v[244:247], v4, s[38:39] offset:2880
        global_load_dwordx4 v[248:251], v4, s[38:39] offset:2896
        global_load_dwordx4 v[252:255], v3, s[38:39] offset:2944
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:3456
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:3472
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:3520
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:3456
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:3472
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:3520
        global_load_dwordx4 v[184:187], v4, s[36:37] offset:3456
        global_load_dwordx4 v[188:191], v4, s[36:37] offset:3472
        global_load_dwordx4 v[192:195], v3, s[36:37] offset:3520
        global_load_dwordx4 v[196:199], v4, s[38:39] offset:3456
        global_load_dwordx4 v[200:203], v4, s[38:39] offset:3472
        global_load_dwordx4 v[204:207], v3, s[38:39] offset:3520
        s_wait_loadcnt 0xc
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:4032
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:4048
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:4096
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:4032
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:4048
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:4096
        global_load_dwordx4 v[232:235], v4, s[36:37] offset:4032
        global_load_dwordx4 v[236:239], v4, s[36:37] offset:4048
        global_load_dwordx4 v[240:243], v3, s[36:37] offset:4096
        global_load_dwordx4 v[244:247], v4, s[38:39] offset:4032
        global_load_dwordx4 v[248:251], v4, s[38:39] offset:4048
        global_load_dwordx4 v[252:255], v3, s[38:39] offset:4096
        s_wait_loadcnt 0xc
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
        s_sub_u32 s42, 4608, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 4608
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:0
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:16
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:64
        global_load_dwordx4 v[184:187], v4, s[36:37] offset:0
        global_load_dwordx4 v[188:191], v4, s[36:37] offset:16
        global_load_dwordx4 v[192:195], v3, s[36:37] offset:64
        global_load_dwordx4 v[196:199], v4, s[38:39] offset:0
        global_load_dwordx4 v[200:203], v4, s[38:39] offset:16
        global_load_dwordx4 v[204:207], v3, s[38:39] offset:64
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v154 :: v_dual_fmac_f32 v17, v81, v154
        v_dual_fmac_f32 v18, v82, v154 :: v_dual_fmac_f32 v19, v83, v154
        v_dual_fmac_f32 v20, v84, v154 :: v_dual_fmac_f32 v21, v85, v154
        v_dual_fmac_f32 v22, v86, v154 :: v_dual_fmac_f32 v23, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v24, v80, v154 :: v_dual_fmac_f32 v25, v81, v154
        v_dual_fmac_f32 v26, v82, v154 :: v_dual_fmac_f32 v27, v83, v154
        v_dual_fmac_f32 v28, v84, v154 :: v_dual_fmac_f32 v29, v85, v154
        v_dual_fmac_f32 v30, v86, v154 :: v_dual_fmac_f32 v31, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v154 :: v_dual_fmac_f32 v33, v81, v154
        v_dual_fmac_f32 v34, v82, v154 :: v_dual_fmac_f32 v35, v83, v154
        v_dual_fmac_f32 v36, v84, v154 :: v_dual_fmac_f32 v37, v85, v154
        v_dual_fmac_f32 v38, v86, v154 :: v_dual_fmac_f32 v39, v87, v154
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v40, v80, v154 :: v_dual_fmac_f32 v41, v81, v154
        v_dual_fmac_f32 v42, v82, v154 :: v_dual_fmac_f32 v43, v83, v154
        v_dual_fmac_f32 v44, v84, v154 :: v_dual_fmac_f32 v45, v85, v154
        v_dual_fmac_f32 v46, v86, v154 :: v_dual_fmac_f32 v47, v87, v154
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
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v155 :: v_dual_fmac_f32 v49, v81, v155
        v_dual_fmac_f32 v50, v82, v155 :: v_dual_fmac_f32 v51, v83, v155
        v_dual_fmac_f32 v52, v84, v155 :: v_dual_fmac_f32 v53, v85, v155
        v_dual_fmac_f32 v54, v86, v155 :: v_dual_fmac_f32 v55, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v220, v80 :: v_dual_mul_f32 v81, v221, v81
        v_dual_mul_f32 v82, v222, v82 :: v_dual_mul_f32 v83, v223, v83
        v_dual_mul_f32 v84, v224, v84 :: v_dual_mul_f32 v85, v225, v85
        v_dual_mul_f32 v86, v226, v86 :: v_dual_mul_f32 v87, v227, v87
        v_dual_fmac_f32 v56, v80, v155 :: v_dual_fmac_f32 v57, v81, v155
        v_dual_fmac_f32 v58, v82, v155 :: v_dual_fmac_f32 v59, v83, v155
        v_dual_fmac_f32 v60, v84, v155 :: v_dual_fmac_f32 v61, v85, v155
        v_dual_fmac_f32 v62, v86, v155 :: v_dual_fmac_f32 v63, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v155 :: v_dual_fmac_f32 v65, v81, v155
        v_dual_fmac_f32 v66, v82, v155 :: v_dual_fmac_f32 v67, v83, v155
        v_dual_fmac_f32 v68, v84, v155 :: v_dual_fmac_f32 v69, v85, v155
        v_dual_fmac_f32 v70, v86, v155 :: v_dual_fmac_f32 v71, v87, v155
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[8:15] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v80, v244, v80 :: v_dual_mul_f32 v81, v245, v81
        v_dual_mul_f32 v82, v246, v82 :: v_dual_mul_f32 v83, v247, v83
        v_dual_mul_f32 v84, v248, v84 :: v_dual_mul_f32 v85, v249, v85
        v_dual_mul_f32 v86, v250, v86 :: v_dual_mul_f32 v87, v251, v87
        v_dual_fmac_f32 v72, v80, v155 :: v_dual_fmac_f32 v73, v81, v155
        v_dual_fmac_f32 v74, v82, v155 :: v_dual_fmac_f32 v75, v83, v155
        v_dual_fmac_f32 v76, v84, v155 :: v_dual_fmac_f32 v77, v85, v155
        v_dual_fmac_f32 v78, v86, v155 :: v_dual_fmac_f32 v79, v87, v155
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
        s_cbranch_scc0 .Lturn4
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
