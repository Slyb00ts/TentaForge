// =============================================================================
// File: nano_int8_iq2xs_up_gfx1201_v1.s
// Description: IQ2_XS rows by Q8B32 token tiles on the integer matrix unit, activated and stored as Q8B32 token tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int8_iq2xs_up_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_mov_b32 s60, 0x4b400000
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s43, v1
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
        s_lshl_b32 s27, s27, 2
        s_add_u32 s27, s27, s43
        s_lshl_b32 s28, s26, 5
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[44:51], s[10:11], 0x0
        s_mul_i32 s28, s27, s16
        s_lshl_b32 s28, s28, 5
        s_wait_kmcnt 0x0
        s_mov_b32 s50, s43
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
        v_lshlrev_b32 v7, 4, v0
        global_load_dwordx4 v[80:83], v7, s[18:19] offset:0
        global_load_dwordx4 v[84:87], v7, s[18:19] offset:512
        global_load_dwordx4 v[88:91], v7, s[18:19] offset:1024
        global_load_dwordx4 v[92:95], v7, s[18:19] offset:1536
        global_load_dwordx4 v[96:99], v7, s[18:19] offset:2048
        global_load_dwordx4 v[100:103], v7, s[18:19] offset:2560
        global_load_dwordx4 v[104:107], v7, s[18:19] offset:3072
        global_load_dwordx4 v[108:111], v7, s[18:19] offset:3584
        s_wait_loadcnt 0x0
        ds_store_b128 v7, v[80:83] offset:0
        ds_store_b128 v7, v[84:87] offset:512
        ds_store_b128 v7, v[88:91] offset:1024
        ds_store_b128 v7, v[92:95] offset:1536
        ds_store_b128 v7, v[96:99] offset:2048
        ds_store_b128 v7, v[100:103] offset:2560
        ds_store_b128 v7, v[104:107] offset:3072
        ds_store_b128 v7, v[108:111] offset:3584
        s_wait_dscnt 0
        s_mov_b32 s61, 0x7fc
        s_mov_b32 s63, 0x3f8
        s_mov_b32 s64, 0x01010101
        s_mov_b32 s65, 0x03030303
        s_mov_b32 s66, 0x002b1908
        // the lane's row of a row tile, its half's codes, its token and its half's scales
        v_and_b32 v5, 15, v0
        v_lshrrev_b32 v6, 4, v0
        v_mul_u32_u24 v2, s16, v5
        v_mul_u32_u24 v7, 2, v6
        v_add_nc_u32 v1, v2, v7
        v_lshlrev_b32 v3, 4, v0
        v_lshlrev_b32 v4, 5, v6
        v_lshlrev_b32 v1, 4, v6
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
        global_load_dwordx4 v[96:99], v2, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v2, s[4:5] offset:18
        global_load_dword v104, v2, s[4:5] offset:66
        global_load_u16 v105, v2, s[4:5] offset:0
        global_load_dwordx4 v[106:109], v2, s[28:29] offset:2
        global_load_dwordx4 v[110:113], v2, s[28:29] offset:18
        global_load_dword v114, v2, s[28:29] offset:66
        global_load_u16 v115, v2, s[28:29] offset:0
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
        global_load_dwordx4 v[116:119], v2, s[4:5] offset:34
        global_load_dwordx4 v[120:123], v2, s[4:5] offset:50
        global_load_dword v124, v2, s[4:5] offset:70
        global_load_dwordx4 v[126:129], v2, s[28:29] offset:34
        global_load_dwordx4 v[130:133], v2, s[28:29] offset:50
        global_load_dword v134, v2, s[28:29] offset:70
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 74
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 74, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 74
        v_add_nc_u32 v2, s42, v2
.Lturn4:
        s_cmp_gt_u32 s49, 32
        s_cselect_b32 vcc_lo, -1, 0
        s_cmp_gt_u32 s49, 16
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
        s_wait_loadcnt 0x1e
        s_wait_loadcnt 0x12
        v_cvt_f32_f16 v0, v105.l
        v_mul_f32 v0, 0.125, v0
        v_cvt_f32_f16 v7, v115.l
        v_mul_f32 v7, 0.125, v7
        v_lshrrev_b32 v80, v1, v96
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v97
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v106
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v107
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v104, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v104, 4, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast0x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast0x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast0x0:
        v_bfe_u32 v5, v114, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v114, 4, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast0x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast0x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast0x1:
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
        v_lshrrev_b32 v80, v1, v98
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v99
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v108
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v109
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v104, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v104, 12, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast1x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast1x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast1x0:
        v_bfe_u32 v5, v114, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v114, 12, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast1x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast1x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast1x1:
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
        v_lshrrev_b32 v80, v1, v100
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v101
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v110
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v111
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v104, 16, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v104, 20, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast2x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast2x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast2x0:
        v_bfe_u32 v5, v114, 16, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v114, 20, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast2x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast2x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast2x1:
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
        v_lshrrev_b32 v80, v1, v102
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v103
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v112
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v113
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v104, 24, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v104, 28, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast3x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast3x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast3x0:
        v_bfe_u32 v5, v114, 24, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v114, 28, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast3x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast3x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast3x1:
        global_load_dwordx4 v[96:99], v2, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v2, s[4:5] offset:18
        global_load_dword v104, v2, s[4:5] offset:66
        global_load_u16 v105, v2, s[4:5] offset:0
        global_load_dwordx4 v[106:109], v2, s[28:29] offset:2
        global_load_dwordx4 v[110:113], v2, s[28:29] offset:18
        global_load_dword v114, v2, s[28:29] offset:66
        global_load_u16 v115, v2, s[28:29] offset:0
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
        s_wait_loadcnt 0x14
        v_lshrrev_b32 v80, v1, v116
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v117
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v126
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v127
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v124, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v124, 4, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast4x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast4x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast4x0:
        v_bfe_u32 v5, v134, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v134, 4, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast4x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast4x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast4x1:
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
        v_lshrrev_b32 v80, v1, v118
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v119
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v128
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v129
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v124, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v124, 12, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast5x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast5x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast5x0:
        v_bfe_u32 v5, v134, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v134, 12, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast5x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast5x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast5x1:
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
        v_lshrrev_b32 v80, v1, v120
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v121
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v130
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v131
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v124, 16, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v124, 20, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[170:171], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast6x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast6x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[194:195], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast6x0:
        v_bfe_u32 v5, v134, 16, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v134, 20, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast6x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast6x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast6x1:
        s_sub_u32 s42, 4608, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 4608
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        s_cmp_gt_u32 s49, 16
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
        v_lshrrev_b32 v80, v1, v122
        v_lshrrev_b32 v84, 6, v80
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v80, 2, v80
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v81, v1, v123
        v_lshrrev_b32 v85, 6, v81
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v81, 2, v81
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v88, v1, v132
        v_lshrrev_b32 v92, 6, v88
        v_and_b32 v92, s63, v92
        v_lshlrev_b32 v88, 2, v88
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v89, v1, v133
        v_lshrrev_b32 v93, 6, v89
        v_and_b32 v93, s63, v93
        v_lshlrev_b32 v89, 2, v89
        v_and_b32 v89, s61, v89
        ds_load_b32 v152, v80
        ds_load_b32 v154, v81
        ds_load_b32 v156, v88
        ds_load_b32 v158, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[88:89], v92 offset:2048
        ds_load_b64 v[90:91], v93 offset:2048
        s_wait_dscnt 0
        v_lshrrev_b32 v153, 2, v152
        v_and_b32 v153, s65, v153
        v_and_b32 v152, s65, v152
        v_perm_b32 v152, s66, s66, v152
        v_perm_b32 v153, s66, s66, v153
        v_lshrrev_b32 v155, 2, v154
        v_and_b32 v155, s65, v155
        v_and_b32 v154, s65, v154
        v_perm_b32 v154, s66, s66, v154
        v_perm_b32 v155, s66, s66, v155
        v_and_b32 v5, s64, v80
        v_xad_u32 v152, v152, v80, v5
        v_and_b32 v5, s64, v81
        v_xad_u32 v153, v153, v81, v5
        v_and_b32 v5, s64, v82
        v_xad_u32 v154, v154, v82, v5
        v_and_b32 v5, s64, v83
        v_xad_u32 v155, v155, v83, v5
        v_lshrrev_b32 v157, 2, v156
        v_and_b32 v157, s65, v157
        v_and_b32 v156, s65, v156
        v_perm_b32 v156, s66, s66, v156
        v_perm_b32 v157, s66, s66, v157
        v_lshrrev_b32 v159, 2, v158
        v_and_b32 v159, s65, v159
        v_and_b32 v158, s65, v158
        v_perm_b32 v158, s66, s66, v158
        v_perm_b32 v159, s66, s66, v159
        v_and_b32 v5, s64, v88
        v_xad_u32 v156, v156, v88, v5
        v_and_b32 v5, s64, v89
        v_xad_u32 v157, v157, v89, v5
        v_and_b32 v5, s64, v90
        v_xad_u32 v158, v158, v90, v5
        v_and_b32 v5, s64, v91
        v_xad_u32 v159, v159, v91, v5
        v_bfe_u32 v5, v124, 24, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v124, 28, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[218:219], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v16, v80, v0 :: v_dual_fmac_f32 v17, v81, v0
        v_dual_fmac_f32 v18, v82, v0 :: v_dual_fmac_f32 v19, v83, v0
        v_dual_fmac_f32 v20, v84, v0 :: v_dual_fmac_f32 v21, v85, v0
        v_dual_fmac_f32 v22, v86, v0 :: v_dual_fmac_f32 v23, v87, v0
        s_cbranch_scc0 .Lpast7x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v24, v80, v0 :: v_dual_fmac_f32 v25, v81, v0
        v_dual_fmac_f32 v26, v82, v0 :: v_dual_fmac_f32 v27, v83, v0
        v_dual_fmac_f32 v28, v84, v0 :: v_dual_fmac_f32 v29, v85, v0
        v_dual_fmac_f32 v30, v86, v0 :: v_dual_fmac_f32 v31, v87, v0
        s_cbranch_vccz .Lpast7x0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[242:243], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v32, v80, v0 :: v_dual_fmac_f32 v33, v81, v0
        v_dual_fmac_f32 v34, v82, v0 :: v_dual_fmac_f32 v35, v83, v0
        v_dual_fmac_f32 v36, v84, v0 :: v_dual_fmac_f32 v37, v85, v0
        v_dual_fmac_f32 v38, v86, v0 :: v_dual_fmac_f32 v39, v87, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[8:15] neg_lo:[1,1,0]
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
        v_dual_fmac_f32 v40, v80, v0 :: v_dual_fmac_f32 v41, v81, v0
        v_dual_fmac_f32 v42, v82, v0 :: v_dual_fmac_f32 v43, v83, v0
        v_dual_fmac_f32 v44, v84, v0 :: v_dual_fmac_f32 v45, v85, v0
        v_dual_fmac_f32 v46, v86, v0 :: v_dual_fmac_f32 v47, v87, v0
.Lpast7x0:
        v_bfe_u32 v5, v134, 24, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_bfe_u32 v6, v134, 28, 4
        v_cvt_f32_u32 v6, v6
        v_fma_f32 v6, v6, 2.0, 1.0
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
        v_dual_fmac_f32 v48, v80, v7 :: v_dual_fmac_f32 v49, v81, v7
        v_dual_fmac_f32 v50, v82, v7 :: v_dual_fmac_f32 v51, v83, v7
        v_dual_fmac_f32 v52, v84, v7 :: v_dual_fmac_f32 v53, v85, v7
        v_dual_fmac_f32 v54, v86, v7 :: v_dual_fmac_f32 v55, v87, v7
        s_cbranch_scc0 .Lpast7x1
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
        v_dual_fmac_f32 v56, v80, v7 :: v_dual_fmac_f32 v57, v81, v7
        v_dual_fmac_f32 v58, v82, v7 :: v_dual_fmac_f32 v59, v83, v7
        v_dual_fmac_f32 v60, v84, v7 :: v_dual_fmac_f32 v61, v85, v7
        v_dual_fmac_f32 v62, v86, v7 :: v_dual_fmac_f32 v63, v87, v7
        s_cbranch_vccz .Lpast7x1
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
        v_dual_fmac_f32 v64, v80, v7 :: v_dual_fmac_f32 v65, v81, v7
        v_dual_fmac_f32 v66, v82, v7 :: v_dual_fmac_f32 v67, v83, v7
        v_dual_fmac_f32 v68, v84, v7 :: v_dual_fmac_f32 v69, v85, v7
        v_dual_fmac_f32 v70, v86, v7 :: v_dual_fmac_f32 v71, v87, v7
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
        v_dual_fmac_f32 v72, v80, v7 :: v_dual_fmac_f32 v73, v81, v7
        v_dual_fmac_f32 v74, v82, v7 :: v_dual_fmac_f32 v75, v83, v7
        v_dual_fmac_f32 v76, v84, v7 :: v_dual_fmac_f32 v77, v85, v7
        v_dual_fmac_f32 v78, v86, v7 :: v_dual_fmac_f32 v79, v87, v7
.Lpast7x1:
        global_load_dwordx4 v[116:119], v2, s[4:5] offset:34
        global_load_dwordx4 v[120:123], v2, s[4:5] offset:50
        global_load_dword v124, v2, s[4:5] offset:70
        global_load_dwordx4 v[126:129], v2, s[28:29] offset:34
        global_load_dwordx4 v[130:133], v2, s[28:29] offset:50
        global_load_dword v134, v2, s[28:29] offset:70
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 74, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 74
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s42, v2
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn4
.Lstore:
        // the last turn's loads land in registers the stores use
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mbcnt_lo_u32_b32 v0, -1, 0
        s_mul_i32 s28, s27, 576
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        v_mov_b32 v95, 0x42fe0000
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
        v_lshlrev_b32 v110, 2, v0
        s_lshl_b32 s28, s50, 7
        v_add_nc_u32 v111, s28, v110
        ds_store_b32 v111, v88 offset:4096
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v112, v110 offset:4096
        ds_load_b32 v113, v110 offset:4224
        ds_load_b32 v114, v110 offset:4352
        ds_load_b32 v115, v110 offset:4480
        s_wait_dscnt 0
        v_maximum_f32 v88, v88, v112
        v_maximum_f32 v88, v88, v113
        v_maximum_f32 v88, v88, v114
        v_maximum_f32 v88, v88, v115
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
        v_add_f32 v16, s60, v16
        global_store_byte v5, v16, s[8:9] offset:64
        v_add_f32 v48, s60, v48
        global_store_byte v5, v48, s[8:9] offset:72
        v_mul_f32_dpp v17, v91, v17 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_f32_dpp v49, v91, v49 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v17, s60, v17
        global_store_byte v5, v17, s[8:9] offset:80
        v_add_f32 v49, s60, v49
        global_store_byte v5, v49, s[8:9] offset:88
        v_mul_f32_dpp v18, v91, v18 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_f32_dpp v50, v91, v50 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v18, s60, v18
        global_store_byte v5, v18, s[8:9] offset:96
        v_add_f32 v50, s60, v50
        global_store_byte v5, v50, s[8:9] offset:104
        v_mul_f32_dpp v19, v91, v19 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_f32_dpp v51, v91, v51 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v19, s60, v19
        global_store_byte v5, v19, s[8:9] offset:112
        v_add_f32 v51, s60, v51
        global_store_byte v5, v51, s[8:9] offset:120
        v_mul_f32_dpp v20, v91, v20 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_f32_dpp v52, v91, v52 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v20, s60, v20
        global_store_byte v5, v20, s[8:9] offset:128
        v_add_f32 v52, s60, v52
        global_store_byte v5, v52, s[8:9] offset:136
        v_mul_f32_dpp v21, v91, v21 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_f32_dpp v53, v91, v53 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v21, s60, v21
        global_store_byte v5, v21, s[8:9] offset:144
        v_add_f32 v53, s60, v53
        global_store_byte v5, v53, s[8:9] offset:152
        v_mul_f32_dpp v22, v91, v22 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_f32_dpp v54, v91, v54 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v22, s60, v22
        global_store_byte v5, v22, s[8:9] offset:160
        v_add_f32 v54, s60, v54
        global_store_byte v5, v54, s[8:9] offset:168
        v_mul_f32_dpp v23, v91, v23 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_f32_dpp v55, v91, v55 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v23, s60, v23
        global_store_byte v5, v23, s[8:9] offset:176
        v_add_f32 v55, s60, v55
        global_store_byte v5, v55, s[8:9] offset:184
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
        v_lshlrev_b32 v110, 2, v0
        s_lshl_b32 s28, s50, 7
        s_wait_alu 0xfffe
        v_add_nc_u32 v111, s28, v110
        ds_store_b32 v111, v88 offset:4608
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v112, v110 offset:4608
        ds_load_b32 v113, v110 offset:4736
        ds_load_b32 v114, v110 offset:4864
        ds_load_b32 v115, v110 offset:4992
        s_wait_dscnt 0
        v_maximum_f32 v88, v88, v112
        v_maximum_f32 v88, v88, v113
        v_maximum_f32 v88, v88, v114
        v_maximum_f32 v88, v88, v115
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
        v_add_f32 v24, s60, v24
        global_store_byte v5, v24, s[8:9] offset:64
        v_add_f32 v56, s60, v56
        global_store_byte v5, v56, s[8:9] offset:72
        v_mul_f32_dpp v25, v91, v25 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_f32_dpp v57, v91, v57 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v25, s60, v25
        global_store_byte v5, v25, s[8:9] offset:80
        v_add_f32 v57, s60, v57
        global_store_byte v5, v57, s[8:9] offset:88
        v_mul_f32_dpp v26, v91, v26 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_f32_dpp v58, v91, v58 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v26, s60, v26
        global_store_byte v5, v26, s[8:9] offset:96
        v_add_f32 v58, s60, v58
        global_store_byte v5, v58, s[8:9] offset:104
        v_mul_f32_dpp v27, v91, v27 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_f32_dpp v59, v91, v59 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v27, s60, v27
        global_store_byte v5, v27, s[8:9] offset:112
        v_add_f32 v59, s60, v59
        global_store_byte v5, v59, s[8:9] offset:120
        v_mul_f32_dpp v28, v91, v28 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_f32_dpp v60, v91, v60 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v28, s60, v28
        global_store_byte v5, v28, s[8:9] offset:128
        v_add_f32 v60, s60, v60
        global_store_byte v5, v60, s[8:9] offset:136
        v_mul_f32_dpp v29, v91, v29 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_f32_dpp v61, v91, v61 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v29, s60, v29
        global_store_byte v5, v29, s[8:9] offset:144
        v_add_f32 v61, s60, v61
        global_store_byte v5, v61, s[8:9] offset:152
        v_mul_f32_dpp v30, v91, v30 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_f32_dpp v62, v91, v62 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v30, s60, v30
        global_store_byte v5, v30, s[8:9] offset:160
        v_add_f32 v62, s60, v62
        global_store_byte v5, v62, s[8:9] offset:168
        v_mul_f32_dpp v31, v91, v31 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_f32_dpp v63, v91, v63 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v31, s60, v31
        global_store_byte v5, v31, s[8:9] offset:176
        v_add_f32 v63, s60, v63
        global_store_byte v5, v63, s[8:9] offset:184
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Ldone
        s_add_u32 s8, s8, s17
        s_addc_u32 s9, s9, 0
        v_maximum_f32 v32, v32, 0
        v_maximum_f32 v33, v33, 0
        v_maximum_f32 v34, v34, 0
        v_maximum_f32 v35, v35, 0
        v_maximum_f32 v36, v36, 0
        v_maximum_f32 v37, v37, 0
        v_maximum_f32 v38, v38, 0
        v_maximum_f32 v39, v39, 0
        v_maximum_f32 v64, v64, 0
        v_maximum_f32 v65, v65, 0
        v_maximum_f32 v66, v66, 0
        v_maximum_f32 v67, v67, 0
        v_maximum_f32 v68, v68, 0
        v_maximum_f32 v69, v69, 0
        v_maximum_f32 v70, v70, 0
        v_maximum_f32 v71, v71, 0
        v_dual_mul_f32 v32, 0x3d800000, v32 :: v_dual_mul_f32 v33, 0x3d800000, v33
        v_dual_mul_f32 v34, 0x3d800000, v34 :: v_dual_mul_f32 v35, 0x3d800000, v35
        v_dual_mul_f32 v36, 0x3d800000, v36 :: v_dual_mul_f32 v37, 0x3d800000, v37
        v_dual_mul_f32 v38, 0x3d800000, v38 :: v_dual_mul_f32 v39, 0x3d800000, v39
        v_dual_mul_f32 v64, 0x3d800000, v64 :: v_dual_mul_f32 v65, 0x3d800000, v65
        v_dual_mul_f32 v66, 0x3d800000, v66 :: v_dual_mul_f32 v67, 0x3d800000, v67
        v_dual_mul_f32 v68, 0x3d800000, v68 :: v_dual_mul_f32 v69, 0x3d800000, v69
        v_dual_mul_f32 v70, 0x3d800000, v70 :: v_dual_mul_f32 v71, 0x3d800000, v71
        v_dual_mul_f32 v96, 0xc038aa3b, v32 :: v_dual_mul_f32 v97, 0xc038aa3b, v33
        v_dual_mul_f32 v98, 0xc038aa3b, v34 :: v_dual_mul_f32 v99, 0xc038aa3b, v35
        v_dual_mul_f32 v100, 0xc038aa3b, v36 :: v_dual_mul_f32 v101, 0xc038aa3b, v37
        v_dual_mul_f32 v102, 0xc038aa3b, v38 :: v_dual_mul_f32 v103, 0xc038aa3b, v39
        v_dual_mul_f32 v104, 0xc038aa3b, v64 :: v_dual_mul_f32 v105, 0xc038aa3b, v65
        v_dual_mul_f32 v106, 0xc038aa3b, v66 :: v_dual_mul_f32 v107, 0xc038aa3b, v67
        v_dual_mul_f32 v108, 0xc038aa3b, v68 :: v_dual_mul_f32 v109, 0xc038aa3b, v69
        v_dual_mul_f32 v110, 0xc038aa3b, v70 :: v_dual_mul_f32 v111, 0xc038aa3b, v71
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
        v_dual_mul_f32 v112, v32, v32 :: v_dual_mul_f32 v113, v33, v33
        v_dual_mul_f32 v114, v34, v34 :: v_dual_mul_f32 v115, v35, v35
        v_dual_mul_f32 v116, v36, v36 :: v_dual_mul_f32 v117, v37, v37
        v_dual_mul_f32 v118, v38, v38 :: v_dual_mul_f32 v119, v39, v39
        v_dual_mul_f32 v120, v64, v64 :: v_dual_mul_f32 v121, v65, v65
        v_dual_mul_f32 v122, v66, v66 :: v_dual_mul_f32 v123, v67, v67
        v_dual_mul_f32 v124, v68, v68 :: v_dual_mul_f32 v125, v69, v69
        v_dual_mul_f32 v126, v70, v70 :: v_dual_mul_f32 v127, v71, v71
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
        v_dual_mul_f32 v128, v128, v32 :: v_dual_mul_f32 v129, v129, v33
        v_dual_mul_f32 v130, v130, v34 :: v_dual_mul_f32 v131, v131, v35
        v_dual_mul_f32 v132, v132, v36 :: v_dual_mul_f32 v133, v133, v37
        v_dual_mul_f32 v134, v134, v38 :: v_dual_mul_f32 v135, v135, v39
        v_dual_mul_f32 v136, v136, v64 :: v_dual_mul_f32 v137, v137, v65
        v_dual_mul_f32 v138, v138, v66 :: v_dual_mul_f32 v139, v139, v67
        v_dual_mul_f32 v140, v140, v68 :: v_dual_mul_f32 v141, v141, v69
        v_dual_mul_f32 v142, v142, v70 :: v_dual_mul_f32 v143, v143, v71
        v_dual_mul_f32 v144, v144, v160 :: v_dual_mul_f32 v145, v145, v161
        v_dual_mul_f32 v146, v146, v162 :: v_dual_mul_f32 v147, v147, v163
        v_dual_mul_f32 v148, v148, v164 :: v_dual_mul_f32 v149, v149, v165
        v_dual_mul_f32 v150, v150, v166 :: v_dual_mul_f32 v151, v151, v167
        v_dual_mul_f32 v152, v152, v168 :: v_dual_mul_f32 v153, v153, v169
        v_dual_mul_f32 v154, v154, v170 :: v_dual_mul_f32 v155, v155, v171
        v_dual_mul_f32 v156, v156, v172 :: v_dual_mul_f32 v157, v157, v173
        v_dual_mul_f32 v158, v158, v174 :: v_dual_mul_f32 v159, v159, v175
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v32
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v144, v128, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v33, v145, v129, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v34
        s_wait_alu 0xfffd
        v_cndmask_b32 v34, v146, v130, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, v147, v131, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v36, v148, v132, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v37
        s_wait_alu 0xfffd
        v_cndmask_b32 v37, v149, v133, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v150, v134, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v39
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, v151, v135, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v64
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v152, v136, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v65
        s_wait_alu 0xfffd
        v_cndmask_b32 v65, v153, v137, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v154, v138, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, v155, v139, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v68
        s_wait_alu 0xfffd
        v_cndmask_b32 v68, v156, v140, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v69
        s_wait_alu 0xfffd
        v_cndmask_b32 v69, v157, v141, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v70, v158, v142, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, v159, v143, vcc_lo
        v_dual_mul_f32 v32, 0x41800000, v32 :: v_dual_mul_f32 v33, 0x41800000, v33
        v_dual_mul_f32 v34, 0x41800000, v34 :: v_dual_mul_f32 v35, 0x41800000, v35
        v_dual_mul_f32 v36, 0x41800000, v36 :: v_dual_mul_f32 v37, 0x41800000, v37
        v_dual_mul_f32 v38, 0x41800000, v38 :: v_dual_mul_f32 v39, 0x41800000, v39
        v_dual_mul_f32 v64, 0x41800000, v64 :: v_dual_mul_f32 v65, 0x41800000, v65
        v_dual_mul_f32 v66, 0x41800000, v66 :: v_dual_mul_f32 v67, 0x41800000, v67
        v_dual_mul_f32 v68, 0x41800000, v68 :: v_dual_mul_f32 v69, 0x41800000, v69
        v_dual_mul_f32 v70, 0x41800000, v70 :: v_dual_mul_f32 v71, 0x41800000, v71
        v_dual_mul_f32 v32, v32, v32 :: v_dual_mul_f32 v33, v33, v33
        v_dual_mul_f32 v34, v34, v34 :: v_dual_mul_f32 v35, v35, v35
        v_dual_mul_f32 v36, v36, v36 :: v_dual_mul_f32 v37, v37, v37
        v_dual_mul_f32 v38, v38, v38 :: v_dual_mul_f32 v39, v39, v39
        v_dual_mul_f32 v64, v64, v64 :: v_dual_mul_f32 v65, v65, v65
        v_dual_mul_f32 v66, v66, v66 :: v_dual_mul_f32 v67, v67, v67
        v_dual_mul_f32 v68, v68, v68 :: v_dual_mul_f32 v69, v69, v69
        v_dual_mul_f32 v70, v70, v70 :: v_dual_mul_f32 v71, v71, v71
        // each token's largest value, over both row tiles and the sixteen lanes of its half
        v_maximum_f32 v96, v32, v64
        v_maximum_f32 v97, v33, v65
        v_maximum_f32 v98, v34, v66
        v_maximum_f32 v99, v35, v67
        v_maximum_f32 v100, v36, v68
        v_maximum_f32 v101, v37, v69
        v_maximum_f32 v102, v38, v70
        v_maximum_f32 v103, v39, v71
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
        v_add_nc_u32 v89, 32, v89
        v_cmp_gt_u32 vcc_lo, s49, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, 0, v88, vcc_lo
        v_lshlrev_b32 v110, 2, v0
        s_lshl_b32 s28, s50, 7
        s_wait_alu 0xfffe
        v_add_nc_u32 v111, s28, v110
        ds_store_b32 v111, v88 offset:5120
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v112, v110 offset:5120
        ds_load_b32 v113, v110 offset:5248
        ds_load_b32 v114, v110 offset:5376
        ds_load_b32 v115, v110 offset:5504
        s_wait_dscnt 0
        v_maximum_f32 v88, v88, v112
        v_maximum_f32 v88, v88, v113
        v_maximum_f32 v88, v88, v114
        v_maximum_f32 v88, v88, v115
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
        v_mul_f32_dpp v32, v91, v32 dpp8:[0,0,0,0,0,0,0,0]
        v_mul_f32_dpp v64, v91, v64 dpp8:[0,0,0,0,0,0,0,0]
        v_add_f32 v32, s60, v32
        global_store_byte v5, v32, s[8:9] offset:64
        v_add_f32 v64, s60, v64
        global_store_byte v5, v64, s[8:9] offset:72
        v_mul_f32_dpp v33, v91, v33 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_f32_dpp v65, v91, v65 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v33, s60, v33
        global_store_byte v5, v33, s[8:9] offset:80
        v_add_f32 v65, s60, v65
        global_store_byte v5, v65, s[8:9] offset:88
        v_mul_f32_dpp v34, v91, v34 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_f32_dpp v66, v91, v66 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v34, s60, v34
        global_store_byte v5, v34, s[8:9] offset:96
        v_add_f32 v66, s60, v66
        global_store_byte v5, v66, s[8:9] offset:104
        v_mul_f32_dpp v35, v91, v35 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_f32_dpp v67, v91, v67 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v35, s60, v35
        global_store_byte v5, v35, s[8:9] offset:112
        v_add_f32 v67, s60, v67
        global_store_byte v5, v67, s[8:9] offset:120
        v_mul_f32_dpp v36, v91, v36 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_f32_dpp v68, v91, v68 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v36, s60, v36
        global_store_byte v5, v36, s[8:9] offset:128
        v_add_f32 v68, s60, v68
        global_store_byte v5, v68, s[8:9] offset:136
        v_mul_f32_dpp v37, v91, v37 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_f32_dpp v69, v91, v69 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v37, s60, v37
        global_store_byte v5, v37, s[8:9] offset:144
        v_add_f32 v69, s60, v69
        global_store_byte v5, v69, s[8:9] offset:152
        v_mul_f32_dpp v38, v91, v38 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_f32_dpp v70, v91, v70 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v38, s60, v38
        global_store_byte v5, v38, s[8:9] offset:160
        v_add_f32 v70, s60, v70
        global_store_byte v5, v70, s[8:9] offset:168
        v_mul_f32_dpp v39, v91, v39 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_f32_dpp v71, v91, v71 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v39, s60, v39
        global_store_byte v5, v39, s[8:9] offset:176
        v_add_f32 v71, s60, v71
        global_store_byte v5, v71, s[8:9] offset:184
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Ldone
        s_add_u32 s8, s8, s17
        s_addc_u32 s9, s9, 0
        v_maximum_f32 v40, v40, 0
        v_maximum_f32 v41, v41, 0
        v_maximum_f32 v42, v42, 0
        v_maximum_f32 v43, v43, 0
        v_maximum_f32 v44, v44, 0
        v_maximum_f32 v45, v45, 0
        v_maximum_f32 v46, v46, 0
        v_maximum_f32 v47, v47, 0
        v_maximum_f32 v72, v72, 0
        v_maximum_f32 v73, v73, 0
        v_maximum_f32 v74, v74, 0
        v_maximum_f32 v75, v75, 0
        v_maximum_f32 v76, v76, 0
        v_maximum_f32 v77, v77, 0
        v_maximum_f32 v78, v78, 0
        v_maximum_f32 v79, v79, 0
        v_dual_mul_f32 v40, 0x3d800000, v40 :: v_dual_mul_f32 v41, 0x3d800000, v41
        v_dual_mul_f32 v42, 0x3d800000, v42 :: v_dual_mul_f32 v43, 0x3d800000, v43
        v_dual_mul_f32 v44, 0x3d800000, v44 :: v_dual_mul_f32 v45, 0x3d800000, v45
        v_dual_mul_f32 v46, 0x3d800000, v46 :: v_dual_mul_f32 v47, 0x3d800000, v47
        v_dual_mul_f32 v72, 0x3d800000, v72 :: v_dual_mul_f32 v73, 0x3d800000, v73
        v_dual_mul_f32 v74, 0x3d800000, v74 :: v_dual_mul_f32 v75, 0x3d800000, v75
        v_dual_mul_f32 v76, 0x3d800000, v76 :: v_dual_mul_f32 v77, 0x3d800000, v77
        v_dual_mul_f32 v78, 0x3d800000, v78 :: v_dual_mul_f32 v79, 0x3d800000, v79
        v_dual_mul_f32 v96, 0xc038aa3b, v40 :: v_dual_mul_f32 v97, 0xc038aa3b, v41
        v_dual_mul_f32 v98, 0xc038aa3b, v42 :: v_dual_mul_f32 v99, 0xc038aa3b, v43
        v_dual_mul_f32 v100, 0xc038aa3b, v44 :: v_dual_mul_f32 v101, 0xc038aa3b, v45
        v_dual_mul_f32 v102, 0xc038aa3b, v46 :: v_dual_mul_f32 v103, 0xc038aa3b, v47
        v_dual_mul_f32 v104, 0xc038aa3b, v72 :: v_dual_mul_f32 v105, 0xc038aa3b, v73
        v_dual_mul_f32 v106, 0xc038aa3b, v74 :: v_dual_mul_f32 v107, 0xc038aa3b, v75
        v_dual_mul_f32 v108, 0xc038aa3b, v76 :: v_dual_mul_f32 v109, 0xc038aa3b, v77
        v_dual_mul_f32 v110, 0xc038aa3b, v78 :: v_dual_mul_f32 v111, 0xc038aa3b, v79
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
        v_dual_mul_f32 v112, v40, v40 :: v_dual_mul_f32 v113, v41, v41
        v_dual_mul_f32 v114, v42, v42 :: v_dual_mul_f32 v115, v43, v43
        v_dual_mul_f32 v116, v44, v44 :: v_dual_mul_f32 v117, v45, v45
        v_dual_mul_f32 v118, v46, v46 :: v_dual_mul_f32 v119, v47, v47
        v_dual_mul_f32 v120, v72, v72 :: v_dual_mul_f32 v121, v73, v73
        v_dual_mul_f32 v122, v74, v74 :: v_dual_mul_f32 v123, v75, v75
        v_dual_mul_f32 v124, v76, v76 :: v_dual_mul_f32 v125, v77, v77
        v_dual_mul_f32 v126, v78, v78 :: v_dual_mul_f32 v127, v79, v79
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
        v_dual_mul_f32 v128, v128, v40 :: v_dual_mul_f32 v129, v129, v41
        v_dual_mul_f32 v130, v130, v42 :: v_dual_mul_f32 v131, v131, v43
        v_dual_mul_f32 v132, v132, v44 :: v_dual_mul_f32 v133, v133, v45
        v_dual_mul_f32 v134, v134, v46 :: v_dual_mul_f32 v135, v135, v47
        v_dual_mul_f32 v136, v136, v72 :: v_dual_mul_f32 v137, v137, v73
        v_dual_mul_f32 v138, v138, v74 :: v_dual_mul_f32 v139, v139, v75
        v_dual_mul_f32 v140, v140, v76 :: v_dual_mul_f32 v141, v141, v77
        v_dual_mul_f32 v142, v142, v78 :: v_dual_mul_f32 v143, v143, v79
        v_dual_mul_f32 v144, v144, v160 :: v_dual_mul_f32 v145, v145, v161
        v_dual_mul_f32 v146, v146, v162 :: v_dual_mul_f32 v147, v147, v163
        v_dual_mul_f32 v148, v148, v164 :: v_dual_mul_f32 v149, v149, v165
        v_dual_mul_f32 v150, v150, v166 :: v_dual_mul_f32 v151, v151, v167
        v_dual_mul_f32 v152, v152, v168 :: v_dual_mul_f32 v153, v153, v169
        v_dual_mul_f32 v154, v154, v170 :: v_dual_mul_f32 v155, v155, v171
        v_dual_mul_f32 v156, v156, v172 :: v_dual_mul_f32 v157, v157, v173
        v_dual_mul_f32 v158, v158, v174 :: v_dual_mul_f32 v159, v159, v175
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v40
        s_wait_alu 0xfffd
        v_cndmask_b32 v40, v144, v128, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v41
        s_wait_alu 0xfffd
        v_cndmask_b32 v41, v145, v129, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v42
        s_wait_alu 0xfffd
        v_cndmask_b32 v42, v146, v130, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v147, v131, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v44
        s_wait_alu 0xfffd
        v_cndmask_b32 v44, v148, v132, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v45
        s_wait_alu 0xfffd
        v_cndmask_b32 v45, v149, v133, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v46
        s_wait_alu 0xfffd
        v_cndmask_b32 v46, v150, v134, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, v151, v135, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v72
        s_wait_alu 0xfffd
        v_cndmask_b32 v72, v152, v136, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v73
        s_wait_alu 0xfffd
        v_cndmask_b32 v73, v153, v137, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v74
        s_wait_alu 0xfffd
        v_cndmask_b32 v74, v154, v138, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, v155, v139, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v76
        s_wait_alu 0xfffd
        v_cndmask_b32 v76, v156, v140, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v77
        s_wait_alu 0xfffd
        v_cndmask_b32 v77, v157, v141, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v78
        s_wait_alu 0xfffd
        v_cndmask_b32 v78, v158, v142, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x3e800000, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, v159, v143, vcc_lo
        v_dual_mul_f32 v40, 0x41800000, v40 :: v_dual_mul_f32 v41, 0x41800000, v41
        v_dual_mul_f32 v42, 0x41800000, v42 :: v_dual_mul_f32 v43, 0x41800000, v43
        v_dual_mul_f32 v44, 0x41800000, v44 :: v_dual_mul_f32 v45, 0x41800000, v45
        v_dual_mul_f32 v46, 0x41800000, v46 :: v_dual_mul_f32 v47, 0x41800000, v47
        v_dual_mul_f32 v72, 0x41800000, v72 :: v_dual_mul_f32 v73, 0x41800000, v73
        v_dual_mul_f32 v74, 0x41800000, v74 :: v_dual_mul_f32 v75, 0x41800000, v75
        v_dual_mul_f32 v76, 0x41800000, v76 :: v_dual_mul_f32 v77, 0x41800000, v77
        v_dual_mul_f32 v78, 0x41800000, v78 :: v_dual_mul_f32 v79, 0x41800000, v79
        v_dual_mul_f32 v40, v40, v40 :: v_dual_mul_f32 v41, v41, v41
        v_dual_mul_f32 v42, v42, v42 :: v_dual_mul_f32 v43, v43, v43
        v_dual_mul_f32 v44, v44, v44 :: v_dual_mul_f32 v45, v45, v45
        v_dual_mul_f32 v46, v46, v46 :: v_dual_mul_f32 v47, v47, v47
        v_dual_mul_f32 v72, v72, v72 :: v_dual_mul_f32 v73, v73, v73
        v_dual_mul_f32 v74, v74, v74 :: v_dual_mul_f32 v75, v75, v75
        v_dual_mul_f32 v76, v76, v76 :: v_dual_mul_f32 v77, v77, v77
        v_dual_mul_f32 v78, v78, v78 :: v_dual_mul_f32 v79, v79, v79
        // each token's largest value, over both row tiles and the sixteen lanes of its half
        v_maximum_f32 v96, v40, v72
        v_maximum_f32 v97, v41, v73
        v_maximum_f32 v98, v42, v74
        v_maximum_f32 v99, v43, v75
        v_maximum_f32 v100, v44, v76
        v_maximum_f32 v101, v45, v77
        v_maximum_f32 v102, v46, v78
        v_maximum_f32 v103, v47, v79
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
        v_add_nc_u32 v89, 48, v89
        v_cmp_gt_u32 vcc_lo, s49, v89
        s_wait_alu 0xfffd
        v_cndmask_b32 v88, 0, v88, vcc_lo
        v_lshlrev_b32 v110, 2, v0
        s_lshl_b32 s28, s50, 7
        s_wait_alu 0xfffe
        v_add_nc_u32 v111, s28, v110
        ds_store_b32 v111, v88 offset:5632
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v112, v110 offset:5632
        ds_load_b32 v113, v110 offset:5760
        ds_load_b32 v114, v110 offset:5888
        ds_load_b32 v115, v110 offset:6016
        s_wait_dscnt 0
        v_maximum_f32 v88, v88, v112
        v_maximum_f32 v88, v88, v113
        v_maximum_f32 v88, v88, v114
        v_maximum_f32 v88, v88, v115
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
        v_mul_f32_dpp v40, v91, v40 dpp8:[0,0,0,0,0,0,0,0]
        v_mul_f32_dpp v72, v91, v72 dpp8:[0,0,0,0,0,0,0,0]
        v_add_f32 v40, s60, v40
        global_store_byte v5, v40, s[8:9] offset:64
        v_add_f32 v72, s60, v72
        global_store_byte v5, v72, s[8:9] offset:72
        v_mul_f32_dpp v41, v91, v41 dpp8:[1,1,1,1,1,1,1,1]
        v_mul_f32_dpp v73, v91, v73 dpp8:[1,1,1,1,1,1,1,1]
        v_add_f32 v41, s60, v41
        global_store_byte v5, v41, s[8:9] offset:80
        v_add_f32 v73, s60, v73
        global_store_byte v5, v73, s[8:9] offset:88
        v_mul_f32_dpp v42, v91, v42 dpp8:[2,2,2,2,2,2,2,2]
        v_mul_f32_dpp v74, v91, v74 dpp8:[2,2,2,2,2,2,2,2]
        v_add_f32 v42, s60, v42
        global_store_byte v5, v42, s[8:9] offset:96
        v_add_f32 v74, s60, v74
        global_store_byte v5, v74, s[8:9] offset:104
        v_mul_f32_dpp v43, v91, v43 dpp8:[3,3,3,3,3,3,3,3]
        v_mul_f32_dpp v75, v91, v75 dpp8:[3,3,3,3,3,3,3,3]
        v_add_f32 v43, s60, v43
        global_store_byte v5, v43, s[8:9] offset:112
        v_add_f32 v75, s60, v75
        global_store_byte v5, v75, s[8:9] offset:120
        v_mul_f32_dpp v44, v91, v44 dpp8:[4,4,4,4,4,4,4,4]
        v_mul_f32_dpp v76, v91, v76 dpp8:[4,4,4,4,4,4,4,4]
        v_add_f32 v44, s60, v44
        global_store_byte v5, v44, s[8:9] offset:128
        v_add_f32 v76, s60, v76
        global_store_byte v5, v76, s[8:9] offset:136
        v_mul_f32_dpp v45, v91, v45 dpp8:[5,5,5,5,5,5,5,5]
        v_mul_f32_dpp v77, v91, v77 dpp8:[5,5,5,5,5,5,5,5]
        v_add_f32 v45, s60, v45
        global_store_byte v5, v45, s[8:9] offset:144
        v_add_f32 v77, s60, v77
        global_store_byte v5, v77, s[8:9] offset:152
        v_mul_f32_dpp v46, v91, v46 dpp8:[6,6,6,6,6,6,6,6]
        v_mul_f32_dpp v78, v91, v78 dpp8:[6,6,6,6,6,6,6,6]
        v_add_f32 v46, s60, v46
        global_store_byte v5, v46, s[8:9] offset:160
        v_add_f32 v78, s60, v78
        global_store_byte v5, v78, s[8:9] offset:168
        v_mul_f32_dpp v47, v91, v47 dpp8:[7,7,7,7,7,7,7,7]
        v_mul_f32_dpp v79, v91, v79 dpp8:[7,7,7,7,7,7,7,7]
        v_add_f32 v47, s60, v47
        global_store_byte v5, v47, s[8:9] offset:176
        v_add_f32 v79, s60, v79
        global_store_byte v5, v79, s[8:9] offset:184
.Ldone:
        s_endpgm
