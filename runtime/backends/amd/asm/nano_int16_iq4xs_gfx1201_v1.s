// =============================================================================
// File: nano_int16_iq4xs_gfx1201_v1.s
// Description: IQ4_XS rows by Q16B32 token tiles on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int16_iq4xs_gfx1201_v1.s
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
        s_mov_b32 s64, 0x40529881
        s_mov_b32 s63, 0x091522cf
        s_mov_b32 s66, 0x26190dfe
        s_mov_b32 s65, 0x8ea6ba35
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
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:8
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:24
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:40
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:56
        global_load_dwordx2 v[128:129], v2, s[4:5] offset:0
        global_load_dwordx2 v[104:105], v1, s[28:29] offset:8
        global_load_dwordx2 v[106:107], v1, s[28:29] offset:24
        global_load_dwordx2 v[108:109], v1, s[28:29] offset:40
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:56
        global_load_dwordx2 v[130:131], v2, s[28:29] offset:0
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:576
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:0
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:16
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:64
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:576
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:72
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:88
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:104
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:120
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:72
        global_load_dwordx2 v[122:123], v1, s[28:29] offset:88
        global_load_dwordx2 v[124:125], v1, s[28:29] offset:104
        global_load_dwordx2 v[126:127], v1, s[28:29] offset:120
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 136
        s_mul_i32 s43, s15, 1088
        s_sub_u32 s42, 136, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 136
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
        s_wait_loadcnt 0x18
        s_wait_loadcnt 0x10
        v_mov_b32 v132, v128
        v_mov_b32 v133, v129
        v_cvt_f32_f16 v0, v128.l
        v_mov_b32 v134, v130
        v_mov_b32 v135, v131
        v_cvt_f32_f16 v7, v130.l
        v_and_b32 v136, s61, v96
        v_lshrrev_b32 v96, 4, v96
        v_and_b32 v138, s61, v96
        v_and_b32 v137, s61, v97
        v_lshrrev_b32 v97, 4, v97
        v_and_b32 v139, s61, v97
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 0, 4
        v_bfe_u32 v6, v132, 16, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v104
        v_lshrrev_b32 v104, 4, v104
        v_and_b32 v138, s61, v104
        v_and_b32 v137, s61, v105
        v_lshrrev_b32 v105, 4, v105
        v_and_b32 v139, s61, v105
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 0, 4
        v_bfe_u32 v6, v134, 16, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:2176
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:2192
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:2240
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:2752
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:2176
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:2192
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:2240
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:2752
        s_wait_loadcnt 0x8
        v_and_b32 v136, s61, v98
        v_lshrrev_b32 v98, 4, v98
        v_and_b32 v138, s61, v98
        v_and_b32 v137, s61, v99
        v_lshrrev_b32 v99, 4, v99
        v_and_b32 v139, s61, v99
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 4, 4
        v_bfe_u32 v6, v132, 18, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v106
        v_lshrrev_b32 v106, 4, v106
        v_and_b32 v138, s61, v106
        v_and_b32 v137, s61, v107
        v_lshrrev_b32 v107, 4, v107
        v_and_b32 v139, s61, v107
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 4, 4
        v_bfe_u32 v6, v134, 18, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:3264
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:3280
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:3328
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:3840
        global_load_dwordx4 v[208:211], v4, s[34:35] offset:3264
        global_load_dwordx4 v[212:215], v4, s[34:35] offset:3280
        global_load_dwordx4 v[216:219], v3, s[34:35] offset:3328
        global_load_dwordx4 v[220:223], v3, s[34:35] offset:3840
        s_wait_loadcnt 0x8
        v_and_b32 v136, s61, v100
        v_lshrrev_b32 v100, 4, v100
        v_and_b32 v138, s61, v100
        v_and_b32 v137, s61, v101
        v_lshrrev_b32 v101, 4, v101
        v_and_b32 v139, s61, v101
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 8, 4
        v_bfe_u32 v6, v132, 20, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v108
        v_lshrrev_b32 v108, 4, v108
        v_and_b32 v138, s61, v108
        v_and_b32 v137, s61, v109
        v_lshrrev_b32 v109, 4, v109
        v_and_b32 v139, s61, v109
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 8, 4
        v_bfe_u32 v6, v134, 20, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:4352
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:4368
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:4416
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:4928
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:4352
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:4368
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:4416
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:4928
        s_wait_loadcnt 0x8
        v_and_b32 v136, s61, v102
        v_lshrrev_b32 v102, 4, v102
        v_and_b32 v138, s61, v102
        v_and_b32 v137, s61, v103
        v_lshrrev_b32 v103, 4, v103
        v_and_b32 v139, s61, v103
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 12, 4
        v_bfe_u32 v6, v132, 22, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v110
        v_lshrrev_b32 v110, 4, v110
        v_and_b32 v138, s61, v110
        v_and_b32 v137, s61, v111
        v_lshrrev_b32 v111, 4, v111
        v_and_b32 v139, s61, v111
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 12, 4
        v_bfe_u32 v6, v134, 22, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:8
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:24
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:40
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:56
        global_load_dwordx2 v[128:129], v2, s[4:5] offset:0
        global_load_dwordx2 v[104:105], v1, s[28:29] offset:8
        global_load_dwordx2 v[106:107], v1, s[28:29] offset:24
        global_load_dwordx2 v[108:109], v1, s[28:29] offset:40
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:56
        global_load_dwordx2 v[130:131], v2, s[28:29] offset:0
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:5440
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:5456
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:5504
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:6016
        global_load_dwordx4 v[208:211], v4, s[34:35] offset:5440
        global_load_dwordx4 v[212:215], v4, s[34:35] offset:5456
        global_load_dwordx4 v[216:219], v3, s[34:35] offset:5504
        global_load_dwordx4 v[220:223], v3, s[34:35] offset:6016
        s_wait_loadcnt 0x12
        v_and_b32 v136, s61, v112
        v_lshrrev_b32 v112, 4, v112
        v_and_b32 v138, s61, v112
        v_and_b32 v137, s61, v113
        v_lshrrev_b32 v113, 4, v113
        v_and_b32 v139, s61, v113
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 16, 4
        v_bfe_u32 v6, v132, 24, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v138, s61, v120
        v_and_b32 v137, s61, v121
        v_lshrrev_b32 v121, 4, v121
        v_and_b32 v139, s61, v121
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 16, 4
        v_bfe_u32 v6, v134, 24, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:6528
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:6544
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:6592
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:7104
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:6528
        global_load_dwordx4 v[180:183], v4, s[34:35] offset:6544
        global_load_dwordx4 v[184:187], v3, s[34:35] offset:6592
        global_load_dwordx4 v[188:191], v3, s[34:35] offset:7104
        s_wait_loadcnt 0x8
        v_and_b32 v136, s61, v114
        v_lshrrev_b32 v114, 4, v114
        v_and_b32 v138, s61, v114
        v_and_b32 v137, s61, v115
        v_lshrrev_b32 v115, 4, v115
        v_and_b32 v139, s61, v115
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 20, 4
        v_bfe_u32 v6, v132, 26, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v122
        v_lshrrev_b32 v122, 4, v122
        v_and_b32 v138, s61, v122
        v_and_b32 v137, s61, v123
        v_lshrrev_b32 v123, 4, v123
        v_and_b32 v139, s61, v123
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 20, 4
        v_bfe_u32 v6, v134, 26, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:7616
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:7632
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:7680
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:8192
        global_load_dwordx4 v[208:211], v4, s[34:35] offset:7616
        global_load_dwordx4 v[212:215], v4, s[34:35] offset:7632
        global_load_dwordx4 v[216:219], v3, s[34:35] offset:7680
        global_load_dwordx4 v[220:223], v3, s[34:35] offset:8192
        s_wait_loadcnt 0x8
        v_and_b32 v136, s61, v116
        v_lshrrev_b32 v116, 4, v116
        v_and_b32 v138, s61, v116
        v_and_b32 v137, s61, v117
        v_lshrrev_b32 v117, 4, v117
        v_and_b32 v139, s61, v117
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 24, 4
        v_bfe_u32 v6, v132, 28, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v124
        v_lshrrev_b32 v124, 4, v124
        v_and_b32 v138, s61, v124
        v_and_b32 v137, s61, v125
        v_lshrrev_b32 v125, 4, v125
        v_and_b32 v139, s61, v125
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 24, 4
        v_bfe_u32 v6, v134, 28, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[186:187], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[190:191], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v176, v40 :: v_dual_mul_f32 v41, v177, v41
        v_dual_mul_f32 v42, v178, v42 :: v_dual_mul_f32 v43, v179, v43
        v_dual_mul_f32 v44, v180, v44 :: v_dual_mul_f32 v45, v181, v45
        v_dual_mul_f32 v46, v182, v46 :: v_dual_mul_f32 v47, v183, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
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
        v_and_b32 v136, s61, v118
        v_lshrrev_b32 v118, 4, v118
        v_and_b32 v138, s61, v118
        v_and_b32 v137, s61, v119
        v_lshrrev_b32 v119, 4, v119
        v_and_b32 v139, s61, v119
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 28, 4
        v_bfe_u32 v6, v132, 30, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v24, v40, v5 :: v_dual_fmac_f32 v25, v41, v5
        v_dual_fmac_f32 v26, v42, v5 :: v_dual_fmac_f32 v27, v43, v5
        v_dual_fmac_f32 v28, v44, v5 :: v_dual_fmac_f32 v29, v45, v5
        v_dual_fmac_f32 v30, v46, v5 :: v_dual_fmac_f32 v31, v47, v5
        v_and_b32 v136, s61, v126
        v_lshrrev_b32 v126, 4, v126
        v_and_b32 v138, s61, v126
        v_and_b32 v137, s61, v127
        v_lshrrev_b32 v127, 4, v127
        v_and_b32 v139, s61, v127
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 28, 4
        v_bfe_u32 v6, v134, 30, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[138:139], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[222:223], v[138:139], v[40:47] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v40, v208, v40 :: v_dual_mul_f32 v41, v209, v41
        v_dual_mul_f32 v42, v210, v42 :: v_dual_mul_f32 v43, v211, v43
        v_dual_mul_f32 v44, v212, v44 :: v_dual_mul_f32 v45, v213, v45
        v_dual_mul_f32 v46, v214, v46 :: v_dual_mul_f32 v47, v215, v47
        v_dual_fmac_f32 v56, v40, v5 :: v_dual_fmac_f32 v57, v41, v5
        v_dual_fmac_f32 v58, v42, v5 :: v_dual_fmac_f32 v59, v43, v5
        v_dual_fmac_f32 v60, v44, v5 :: v_dual_fmac_f32 v61, v45, v5
        v_dual_fmac_f32 v62, v46, v5 :: v_dual_fmac_f32 v63, v47, v5
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:72
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:88
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:104
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:120
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:72
        global_load_dwordx2 v[122:123], v1, s[28:29] offset:88
        global_load_dwordx2 v[124:125], v1, s[28:29] offset:104
        global_load_dwordx2 v[126:127], v1, s[28:29] offset:120
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 136, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 136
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
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:8
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:24
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:40
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:56
        global_load_dwordx2 v[128:129], v2, s[4:5] offset:0
        global_load_dwordx2 v[104:105], v1, s[28:29] offset:8
        global_load_dwordx2 v[106:107], v1, s[28:29] offset:24
        global_load_dwordx2 v[108:109], v1, s[28:29] offset:40
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:56
        global_load_dwordx2 v[130:131], v2, s[28:29] offset:0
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
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:72
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:88
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:104
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:120
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:72
        global_load_dwordx2 v[122:123], v1, s[28:29] offset:88
        global_load_dwordx2 v[124:125], v1, s[28:29] offset:104
        global_load_dwordx2 v[126:127], v1, s[28:29] offset:120
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 136
        s_mul_i32 s43, s15, 1088
        s_sub_u32 s42, 136, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 136
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
.Lturn1:
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:3264
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:3280
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:3328
        global_load_dwordx4 v[220:223], v3, s[32:33] offset:3840
        s_wait_loadcnt 0x18
        s_wait_loadcnt 0x14
        v_mov_b32 v132, v128
        v_mov_b32 v133, v129
        v_cvt_f32_f16 v0, v128.l
        v_mov_b32 v134, v130
        v_mov_b32 v135, v131
        v_cvt_f32_f16 v7, v130.l
        v_and_b32 v136, s61, v96
        v_lshrrev_b32 v96, 4, v96
        v_and_b32 v138, s61, v96
        v_and_b32 v137, s61, v97
        v_lshrrev_b32 v97, 4, v97
        v_and_b32 v139, s61, v97
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 0, 4
        v_bfe_u32 v6, v132, 16, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v104
        v_lshrrev_b32 v104, 4, v104
        v_and_b32 v138, s61, v104
        v_and_b32 v137, s61, v105
        v_lshrrev_b32 v105, 4, v105
        v_and_b32 v139, s61, v105
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 0, 4
        v_bfe_u32 v6, v134, 16, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:4352
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:4368
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:4416
        global_load_dwordx4 v[172:175], v3, s[32:33] offset:4928
        s_wait_loadcnt 0x14
        v_and_b32 v136, s61, v98
        v_lshrrev_b32 v98, 4, v98
        v_and_b32 v138, s61, v98
        v_and_b32 v137, s61, v99
        v_lshrrev_b32 v99, 4, v99
        v_and_b32 v139, s61, v99
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 4, 4
        v_bfe_u32 v6, v132, 18, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[186:187], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[190:191], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v106
        v_lshrrev_b32 v106, 4, v106
        v_and_b32 v138, s61, v106
        v_and_b32 v137, s61, v107
        v_lshrrev_b32 v107, 4, v107
        v_and_b32 v139, s61, v107
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 4, 4
        v_bfe_u32 v6, v134, 18, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[186:187], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[190:191], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:5440
        global_load_dwordx4 v[180:183], v4, s[32:33] offset:5456
        global_load_dwordx4 v[184:187], v3, s[32:33] offset:5504
        global_load_dwordx4 v[188:191], v3, s[32:33] offset:6016
        s_wait_loadcnt 0x14
        v_and_b32 v136, s61, v100
        v_lshrrev_b32 v100, 4, v100
        v_and_b32 v138, s61, v100
        v_and_b32 v137, s61, v101
        v_lshrrev_b32 v101, 4, v101
        v_and_b32 v139, s61, v101
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 8, 4
        v_bfe_u32 v6, v132, 20, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v108
        v_lshrrev_b32 v108, 4, v108
        v_and_b32 v138, s61, v108
        v_and_b32 v137, s61, v109
        v_lshrrev_b32 v109, 4, v109
        v_and_b32 v139, s61, v109
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 8, 4
        v_bfe_u32 v6, v134, 20, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:6528
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:6544
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:6592
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:7104
        s_wait_loadcnt 0xc
        v_and_b32 v136, s61, v102
        v_lshrrev_b32 v102, 4, v102
        v_and_b32 v138, s61, v102
        v_and_b32 v137, s61, v103
        v_lshrrev_b32 v103, 4, v103
        v_and_b32 v139, s61, v103
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 12, 4
        v_bfe_u32 v6, v132, 22, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[222:223], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v110
        v_lshrrev_b32 v110, 4, v110
        v_and_b32 v138, s61, v110
        v_and_b32 v137, s61, v111
        v_lshrrev_b32 v111, 4, v111
        v_and_b32 v139, s61, v111
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 12, 4
        v_bfe_u32 v6, v134, 22, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[222:223], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:8
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:24
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:40
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:56
        global_load_dwordx2 v[128:129], v2, s[4:5] offset:0
        global_load_dwordx2 v[104:105], v1, s[28:29] offset:8
        global_load_dwordx2 v[106:107], v1, s[28:29] offset:24
        global_load_dwordx2 v[108:109], v1, s[28:29] offset:40
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:56
        global_load_dwordx2 v[130:131], v2, s[28:29] offset:0
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:7616
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:7632
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:7680
        global_load_dwordx4 v[220:223], v3, s[32:33] offset:8192
        s_wait_loadcnt 0x16
        v_and_b32 v136, s61, v112
        v_lshrrev_b32 v112, 4, v112
        v_and_b32 v138, s61, v112
        v_and_b32 v137, s61, v113
        v_lshrrev_b32 v113, 4, v113
        v_and_b32 v139, s61, v113
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 16, 4
        v_bfe_u32 v6, v132, 24, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v138, s61, v120
        v_and_b32 v137, s61, v121
        v_lshrrev_b32 v121, 4, v121
        v_and_b32 v139, s61, v121
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 16, 4
        v_bfe_u32 v6, v134, 24, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[172:173], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[174:175], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v160, v32 :: v_dual_mul_f32 v33, v161, v33
        v_dual_mul_f32 v34, v162, v34 :: v_dual_mul_f32 v35, v163, v35
        v_dual_mul_f32 v36, v164, v36 :: v_dual_mul_f32 v37, v165, v37
        v_dual_mul_f32 v38, v166, v38 :: v_dual_mul_f32 v39, v167, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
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
        s_wait_loadcnt 0x16
        v_and_b32 v136, s61, v114
        v_lshrrev_b32 v114, 4, v114
        v_and_b32 v138, s61, v114
        v_and_b32 v137, s61, v115
        v_lshrrev_b32 v115, 4, v115
        v_and_b32 v139, s61, v115
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 20, 4
        v_bfe_u32 v6, v132, 26, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[186:187], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[190:191], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v122
        v_lshrrev_b32 v122, 4, v122
        v_and_b32 v138, s61, v122
        v_and_b32 v137, s61, v123
        v_lshrrev_b32 v123, 4, v123
        v_and_b32 v139, s61, v123
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 20, 4
        v_bfe_u32 v6, v134, 26, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[184:185], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[186:187], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[188:189], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[190:191], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v176, v32 :: v_dual_mul_f32 v33, v177, v33
        v_dual_mul_f32 v34, v178, v34 :: v_dual_mul_f32 v35, v179, v35
        v_dual_mul_f32 v36, v180, v36 :: v_dual_mul_f32 v37, v181, v37
        v_dual_mul_f32 v38, v182, v38 :: v_dual_mul_f32 v39, v183, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:1088
        global_load_dwordx4 v[180:183], v4, s[32:33] offset:1104
        global_load_dwordx4 v[184:187], v3, s[32:33] offset:1152
        global_load_dwordx4 v[188:191], v3, s[32:33] offset:1664
        s_wait_loadcnt 0x16
        v_and_b32 v136, s61, v116
        v_lshrrev_b32 v116, 4, v116
        v_and_b32 v138, s61, v116
        v_and_b32 v137, s61, v117
        v_lshrrev_b32 v117, 4, v117
        v_and_b32 v139, s61, v117
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 24, 4
        v_bfe_u32 v6, v132, 28, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v124
        v_lshrrev_b32 v124, 4, v124
        v_and_b32 v138, s61, v124
        v_and_b32 v137, s61, v125
        v_lshrrev_b32 v125, 4, v125
        v_and_b32 v139, s61, v125
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 24, 4
        v_bfe_u32 v6, v134, 28, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[200:201], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[202:203], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[204:205], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[206:207], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v192, v32 :: v_dual_mul_f32 v33, v193, v33
        v_dual_mul_f32 v34, v194, v34 :: v_dual_mul_f32 v35, v195, v35
        v_dual_mul_f32 v36, v196, v36 :: v_dual_mul_f32 v37, v197, v37
        v_dual_mul_f32 v38, v198, v38 :: v_dual_mul_f32 v39, v199, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        global_load_dwordx4 v[192:195], v4, s[32:33] offset:2176
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:2192
        global_load_dwordx4 v[200:203], v3, s[32:33] offset:2240
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:2752
        s_wait_loadcnt 0xc
        v_and_b32 v136, s61, v118
        v_lshrrev_b32 v118, 4, v118
        v_and_b32 v138, s61, v118
        v_and_b32 v137, s61, v119
        v_lshrrev_b32 v119, 4, v119
        v_and_b32 v139, s61, v119
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v133, 28, 4
        v_bfe_u32 v6, v132, 30, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[222:223], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v17, v33, v5
        v_dual_fmac_f32 v18, v34, v5 :: v_dual_fmac_f32 v19, v35, v5
        v_dual_fmac_f32 v20, v36, v5 :: v_dual_fmac_f32 v21, v37, v5
        v_dual_fmac_f32 v22, v38, v5 :: v_dual_fmac_f32 v23, v39, v5
        v_and_b32 v136, s61, v126
        v_lshrrev_b32 v126, 4, v126
        v_and_b32 v138, s61, v126
        v_and_b32 v137, s61, v127
        v_lshrrev_b32 v127, 4, v127
        v_and_b32 v139, s61, v127
        v_perm_b32 v140, s63, s64, v136
        v_xor_b32 v136, s62, v136
        v_perm_b32 v136, s65, s66, v136
        v_xor_b32 v136, v136, v140
        v_perm_b32 v140, s63, s64, v137
        v_xor_b32 v137, s62, v137
        v_perm_b32 v137, s65, s66, v137
        v_xor_b32 v137, v137, v140
        v_perm_b32 v140, s63, s64, v138
        v_xor_b32 v138, s62, v138
        v_perm_b32 v138, s65, s66, v138
        v_xor_b32 v138, v138, v140
        v_perm_b32 v140, s63, s64, v139
        v_xor_b32 v139, s62, v139
        v_perm_b32 v139, s65, s66, v139
        v_xor_b32 v139, v139, v140
        v_bfe_u32 v5, v135, 28, 4
        v_bfe_u32 v6, v134, 30, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[138:139], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[220:221], v[136:137], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[222:223], v[138:139], v[32:39] neg_lo:[1,1,0]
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
        v_dual_mul_f32 v32, v208, v32 :: v_dual_mul_f32 v33, v209, v33
        v_dual_mul_f32 v34, v210, v34 :: v_dual_mul_f32 v35, v211, v35
        v_dual_mul_f32 v36, v212, v36 :: v_dual_mul_f32 v37, v213, v37
        v_dual_mul_f32 v38, v214, v38 :: v_dual_mul_f32 v39, v215, v39
        v_dual_fmac_f32 v48, v32, v5 :: v_dual_fmac_f32 v49, v33, v5
        v_dual_fmac_f32 v50, v34, v5 :: v_dual_fmac_f32 v51, v35, v5
        v_dual_fmac_f32 v52, v36, v5 :: v_dual_fmac_f32 v53, v37, v5
        v_dual_fmac_f32 v54, v38, v5 :: v_dual_fmac_f32 v55, v39, v5
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:72
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:88
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:104
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:120
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:72
        global_load_dwordx2 v[122:123], v1, s[28:29] offset:88
        global_load_dwordx2 v[124:125], v1, s[28:29] offset:104
        global_load_dwordx2 v[126:127], v1, s[28:29] offset:120
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 136, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 136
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
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:8
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:24
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:40
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:56
        global_load_dwordx2 v[128:129], v2, s[4:5] offset:0
        global_load_dwordx2 v[104:105], v1, s[28:29] offset:8
        global_load_dwordx2 v[106:107], v1, s[28:29] offset:24
        global_load_dwordx2 v[108:109], v1, s[28:29] offset:40
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:56
        global_load_dwordx2 v[130:131], v2, s[28:29] offset:0
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:72
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:88
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:104
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:120
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:72
        global_load_dwordx2 v[122:123], v1, s[28:29] offset:88
        global_load_dwordx2 v[124:125], v1, s[28:29] offset:104
        global_load_dwordx2 v[126:127], v1, s[28:29] offset:120
        v_add_nc_u32 v1, 136, v1
        v_add_nc_u32 v2, 136, v2
        s_wait_loadcnt 0x12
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
        s_wait_loadcnt 0xb
        v_mov_b32 v132, v128
        v_mov_b32 v133, v129
        v_cvt_f32_f16 v0, v128.l
        v_mov_b32 v134, v130
        v_mov_b32 v135, v131
        v_cvt_f32_f16 v7, v130.l
        v_and_b32 v200, s61, v96
        v_and_b32 v201, s61, v97
        v_lshrrev_b32 v96, 4, v96
        v_lshrrev_b32 v97, 4, v97
        v_and_b32 v202, s61, v96
        v_and_b32 v203, s61, v97
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 0, 4
        v_bfe_u32 v6, v132, 16, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v104
        v_and_b32 v209, s61, v105
        v_lshrrev_b32 v104, 4, v104
        v_lshrrev_b32 v105, 4, v105
        v_and_b32 v210, s61, v104
        v_and_b32 v211, s61, v105
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 0, 4
        v_bfe_u32 v217, v134, 16, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v219, s60, v219
        v_dual_subrev_f32 v32, s60, v32 :: v_dual_subrev_f32 v235, s60, v235
        v_dual_fmac_f32 v32, s58, v80 :: v_dual_fmac_f32 v235, s58, v219
        v_mul_f32_dpp v32, v184, v32 row_share:0 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v235, v184, v235 row_share:0 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v32, v5 :: v_dual_fmac_f32 v49, v235, v216
        v_and_b32 v200, s61, v98
        v_and_b32 v201, s61, v99
        v_lshrrev_b32 v98, 4, v98
        v_lshrrev_b32 v99, 4, v99
        v_and_b32 v202, s61, v98
        v_and_b32 v203, s61, v99
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 4, 4
        v_bfe_u32 v6, v132, 18, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v106
        v_and_b32 v209, s61, v107
        v_lshrrev_b32 v106, 4, v106
        v_lshrrev_b32 v107, 4, v107
        v_and_b32 v210, s61, v106
        v_and_b32 v211, s61, v107
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 4, 4
        v_bfe_u32 v217, v134, 18, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v81, s60, v81 :: v_dual_subrev_f32 v220, s60, v220
        v_dual_subrev_f32 v33, s60, v33 :: v_dual_subrev_f32 v236, s60, v236
        v_dual_fmac_f32 v33, s58, v81 :: v_dual_fmac_f32 v236, s58, v220
        v_mul_f32_dpp v33, v184, v33 row_share:1 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v236, v184, v236 row_share:1 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v33, v5 :: v_dual_fmac_f32 v49, v236, v216
        v_and_b32 v200, s61, v100
        v_and_b32 v201, s61, v101
        v_lshrrev_b32 v100, 4, v100
        v_lshrrev_b32 v101, 4, v101
        v_and_b32 v202, s61, v100
        v_and_b32 v203, s61, v101
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 8, 4
        v_bfe_u32 v6, v132, 20, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v108
        v_and_b32 v209, s61, v109
        v_lshrrev_b32 v108, 4, v108
        v_lshrrev_b32 v109, 4, v109
        v_and_b32 v210, s61, v108
        v_and_b32 v211, s61, v109
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 8, 4
        v_bfe_u32 v217, v134, 20, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v221, s60, v221
        v_dual_subrev_f32 v34, s60, v34 :: v_dual_subrev_f32 v237, s60, v237
        v_dual_fmac_f32 v34, s58, v82 :: v_dual_fmac_f32 v237, s58, v221
        v_mul_f32_dpp v34, v184, v34 row_share:2 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v237, v184, v237 row_share:2 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v34, v5 :: v_dual_fmac_f32 v49, v237, v216
        v_and_b32 v200, s61, v102
        v_and_b32 v201, s61, v103
        v_lshrrev_b32 v102, 4, v102
        v_lshrrev_b32 v103, 4, v103
        v_and_b32 v202, s61, v102
        v_and_b32 v203, s61, v103
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 12, 4
        v_bfe_u32 v6, v132, 22, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v110
        v_and_b32 v209, s61, v111
        v_lshrrev_b32 v110, 4, v110
        v_lshrrev_b32 v111, 4, v111
        v_and_b32 v210, s61, v110
        v_and_b32 v211, s61, v111
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 12, 4
        v_bfe_u32 v217, v134, 22, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v83, s60, v83 :: v_dual_subrev_f32 v222, s60, v222
        v_dual_subrev_f32 v35, s60, v35 :: v_dual_subrev_f32 v238, s60, v238
        v_dual_fmac_f32 v35, s58, v83 :: v_dual_fmac_f32 v238, s58, v222
        v_mul_f32_dpp v35, v184, v35 row_share:3 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v238, v184, v238 row_share:3 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v35, v5 :: v_dual_fmac_f32 v49, v238, v216
        s_mov_b32 exec_lo, s42
        global_load_dwordx2 v[96:97], v1, s[4:5] offset:8
        global_load_dwordx2 v[98:99], v1, s[4:5] offset:24
        global_load_dwordx2 v[100:101], v1, s[4:5] offset:40
        global_load_dwordx2 v[102:103], v1, s[4:5] offset:56
        global_load_dwordx2 v[128:129], v2, s[4:5] offset:0
        global_load_dwordx2 v[104:105], v1, s[28:29] offset:8
        global_load_dwordx2 v[106:107], v1, s[28:29] offset:24
        global_load_dwordx2 v[108:109], v1, s[28:29] offset:40
        global_load_dwordx2 v[110:111], v1, s[28:29] offset:56
        global_load_dwordx2 v[130:131], v2, s[28:29] offset:0
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0xd
        v_and_b32 v200, s61, v112
        v_and_b32 v201, s61, v113
        v_lshrrev_b32 v112, 4, v112
        v_lshrrev_b32 v113, 4, v113
        v_and_b32 v202, s61, v112
        v_and_b32 v203, s61, v113
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 16, 4
        v_bfe_u32 v6, v132, 24, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v120
        v_and_b32 v209, s61, v121
        v_lshrrev_b32 v120, 4, v120
        v_lshrrev_b32 v121, 4, v121
        v_and_b32 v210, s61, v120
        v_and_b32 v211, s61, v121
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 16, 4
        v_bfe_u32 v217, v134, 24, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v223, s60, v223
        v_dual_subrev_f32 v36, s60, v36 :: v_dual_subrev_f32 v239, s60, v239
        v_dual_fmac_f32 v36, s58, v84 :: v_dual_fmac_f32 v239, s58, v223
        v_mul_f32_dpp v36, v184, v36 row_share:4 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v239, v184, v239 row_share:4 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v36, v5 :: v_dual_fmac_f32 v49, v239, v216
        v_and_b32 v200, s61, v114
        v_and_b32 v201, s61, v115
        v_lshrrev_b32 v114, 4, v114
        v_lshrrev_b32 v115, 4, v115
        v_and_b32 v202, s61, v114
        v_and_b32 v203, s61, v115
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 20, 4
        v_bfe_u32 v6, v132, 26, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v122
        v_and_b32 v209, s61, v123
        v_lshrrev_b32 v122, 4, v122
        v_lshrrev_b32 v123, 4, v123
        v_and_b32 v210, s61, v122
        v_and_b32 v211, s61, v123
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 20, 4
        v_bfe_u32 v217, v134, 26, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v85, s60, v85 :: v_dual_subrev_f32 v224, s60, v224
        v_dual_subrev_f32 v37, s60, v37 :: v_dual_subrev_f32 v240, s60, v240
        v_dual_fmac_f32 v37, s58, v85 :: v_dual_fmac_f32 v240, s58, v224
        v_mul_f32_dpp v37, v184, v37 row_share:5 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v240, v184, v240 row_share:5 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v37, v5 :: v_dual_fmac_f32 v49, v240, v216
        v_and_b32 v200, s61, v116
        v_and_b32 v201, s61, v117
        v_lshrrev_b32 v116, 4, v116
        v_lshrrev_b32 v117, 4, v117
        v_and_b32 v202, s61, v116
        v_and_b32 v203, s61, v117
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 24, 4
        v_bfe_u32 v6, v132, 28, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v124
        v_and_b32 v209, s61, v125
        v_lshrrev_b32 v124, 4, v124
        v_lshrrev_b32 v125, 4, v125
        v_and_b32 v210, s61, v124
        v_and_b32 v211, s61, v125
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 24, 4
        v_bfe_u32 v217, v134, 28, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v225, s60, v225
        v_dual_subrev_f32 v38, s60, v38 :: v_dual_subrev_f32 v241, s60, v241
        v_dual_fmac_f32 v38, s58, v86 :: v_dual_fmac_f32 v241, s58, v225
        v_mul_f32_dpp v38, v184, v38 row_share:6 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v241, v184, v241 row_share:6 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v38, v5 :: v_dual_fmac_f32 v49, v241, v216
        v_and_b32 v200, s61, v118
        v_and_b32 v201, s61, v119
        v_lshrrev_b32 v118, 4, v118
        v_lshrrev_b32 v119, 4, v119
        v_and_b32 v202, s61, v118
        v_and_b32 v203, s61, v119
        v_perm_b32 v204, s63, s64, v200
        v_perm_b32 v205, s63, s64, v201
        v_perm_b32 v206, s63, s64, v202
        v_perm_b32 v207, s63, s64, v203
        v_xor_b32 v200, s62, v200
        v_xor_b32 v201, s62, v201
        v_xor_b32 v202, s62, v202
        v_xor_b32 v203, s62, v203
        v_perm_b32 v200, s65, s66, v200
        v_perm_b32 v201, s65, s66, v201
        v_perm_b32 v202, s65, s66, v202
        v_perm_b32 v203, s65, s66, v203
        v_xor_b32 v200, v200, v204
        v_xor_b32 v201, v201, v205
        v_xor_b32 v202, v202, v206
        v_xor_b32 v203, v203, v207
        v_bfe_u32 v5, v133, 28, 4
        v_bfe_u32 v6, v132, 30, 2
        v_lshl_or_b32 v5, v6, 4, v5
        v_subrev_nc_u32 v5, 32, v5
        v_cvt_f32_i32 v5, v5
        v_mul_f32 v5, v5, v0
        v_and_b32 v208, s61, v126
        v_and_b32 v209, s61, v127
        v_lshrrev_b32 v126, 4, v126
        v_lshrrev_b32 v127, 4, v127
        v_and_b32 v210, s61, v126
        v_and_b32 v211, s61, v127
        v_perm_b32 v212, s63, s64, v208
        v_perm_b32 v213, s63, s64, v209
        v_perm_b32 v214, s63, s64, v210
        v_perm_b32 v215, s63, s64, v211
        v_xor_b32 v208, s62, v208
        v_xor_b32 v209, s62, v209
        v_xor_b32 v210, s62, v210
        v_xor_b32 v211, s62, v211
        v_perm_b32 v208, s65, s66, v208
        v_perm_b32 v209, s65, s66, v209
        v_perm_b32 v210, s65, s66, v210
        v_perm_b32 v211, s65, s66, v211
        v_xor_b32 v208, v208, v212
        v_xor_b32 v209, v209, v213
        v_xor_b32 v210, v210, v214
        v_xor_b32 v211, v211, v215
        v_bfe_u32 v216, v135, 28, 4
        v_bfe_u32 v217, v134, 30, 2
        v_lshl_or_b32 v216, v217, 4, v216
        v_subrev_nc_u32 v216, 32, v216
        v_cvt_f32_i32 v216, v216
        v_mul_f32 v216, v216, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[176:177], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[180:181], v[200:201], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[176:177], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[180:181], v[208:209], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[178:179], v[202:203], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[182:183], v[202:203], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[219:226], v[178:179], v[210:211], v[219:226] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[235:242], v[182:183], v[210:211], v[235:242] neg_lo:[1,1,0]
        v_dual_subrev_f32 v87, s60, v87 :: v_dual_subrev_f32 v226, s60, v226
        v_dual_subrev_f32 v39, s60, v39 :: v_dual_subrev_f32 v242, s60, v242
        v_dual_fmac_f32 v39, s58, v87 :: v_dual_fmac_f32 v242, s58, v226
        v_mul_f32_dpp v39, v184, v39 row_share:7 row_mask:0xf bank_mask:0xf
        v_mul_f32_dpp v242, v184, v242 row_share:7 row_mask:0xf bank_mask:0xf
        v_dual_fmac_f32 v16, v39, v5 :: v_dual_fmac_f32 v49, v242, v216
        s_mov_b32 exec_lo, s42
        global_load_dwordx2 v[112:113], v1, s[4:5] offset:72
        global_load_dwordx2 v[114:115], v1, s[4:5] offset:88
        global_load_dwordx2 v[116:117], v1, s[4:5] offset:104
        global_load_dwordx2 v[118:119], v1, s[4:5] offset:120
        global_load_dwordx2 v[120:121], v1, s[28:29] offset:72
        global_load_dwordx2 v[122:123], v1, s[28:29] offset:88
        global_load_dwordx2 v[124:125], v1, s[28:29] offset:104
        global_load_dwordx2 v[126:127], v1, s[28:29] offset:120
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v1, 136, v1
        v_add_nc_u32 v2, 136, v2
        s_wait_loadcnt 0x12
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
        v_mbcnt_lo_u32_b32 v0, -1, 0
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
