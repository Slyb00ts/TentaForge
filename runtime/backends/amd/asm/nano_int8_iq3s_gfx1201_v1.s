// =============================================================================
// File: nano_int8_iq3s_gfx1201_v1.s
// Description: IQ3_S rows by Q8B32 token tiles on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int8_iq3s_gfx1201_v1.s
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
        s_mov_b32 s61, 0x3fc
        s_mov_b32 s62, 0x400
        s_mov_b32 s63, 0x7f8
        s_mov_b32 s64, 0x01010101
        // the lane's row of a row tile, its half's codes, its token and its half's scales
        v_and_b32 v5, 15, v0
        v_lshrrev_b32 v6, 4, v0
        v_mul_u32_u24 v2, s16, v5
        v_mul_u32_u24 v7, 2, v6
        v_add_nc_u32 v1, v2, v7
        v_lshlrev_b32 v3, 4, v0
        v_lshlrev_b32 v4, 5, v6
        v_add_nc_u32 v6, v2, v6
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
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:18
        global_load_dwordx4 v[104:107], v6, s[4:5] offset:74
        global_load_dword v108, v2, s[4:5] offset:66
        global_load_d16_b16 v109, v2, s[4:5] offset:106
        global_load_d16_hi_b16 v109, v2, s[4:5] offset:0
        global_load_dwordx4 v[110:113], v1, s[28:29] offset:2
        global_load_dwordx4 v[114:117], v1, s[28:29] offset:18
        global_load_dwordx4 v[118:121], v6, s[28:29] offset:74
        global_load_dword v122, v2, s[28:29] offset:66
        global_load_d16_b16 v123, v2, s[28:29] offset:106
        global_load_d16_hi_b16 v123, v2, s[28:29] offset:0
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
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:34
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:50
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:90
        global_load_dword v136, v2, s[4:5] offset:70
        global_load_d16_b16 v137, v2, s[4:5] offset:108
        global_load_dwordx4 v[138:141], v1, s[28:29] offset:34
        global_load_dwordx4 v[142:145], v1, s[28:29] offset:50
        global_load_dwordx4 v[146:149], v6, s[28:29] offset:90
        global_load_dword v150, v2, s[28:29] offset:70
        global_load_d16_b16 v151, v2, s[28:29] offset:108
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 110
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 110, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 110
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        v_add_nc_u32 v6, s42, v6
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
        s_wait_loadcnt 0x22
        s_wait_loadcnt 0x16
        v_cvt_f32_f16 v0, v109.h
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v108, v80, v108
        v_cvt_f32_f16 v7, v123.h
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v122, v80, v122
        v_lshlrev_b32 v80, 2, v96
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 10, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v96
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 9, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v104
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v97
        v_and_b32 v82, s61, v82
        v_lshlrev_b32 v92, 6, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v97
        v_and_b32 v83, s61, v83
        v_lshlrev_b32 v92, 5, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v104
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v110
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 10, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v110
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 9, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v118
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v111
        v_and_b32 v88, s61, v88
        v_lshlrev_b32 v92, 6, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v111
        v_and_b32 v89, s61, v89
        v_lshlrev_b32 v92, 5, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v118
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v123, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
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
        v_lshlrev_b32 v80, 2, v98
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 2, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v98
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 1, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v105
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v99
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 2, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v99
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 3, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v105
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v112
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 2, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v112
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 1, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v119
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v113
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 2, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v113
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 3, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v119
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v123, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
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
        v_lshlrev_b32 v80, 2, v100
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 6, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v100
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 7, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v106
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v101
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 10, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v101
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 11, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v106
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v114
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 6, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v114
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 7, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v120
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v115
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 10, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v115
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 11, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v120
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v123, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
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
        v_lshlrev_b32 v80, 2, v102
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 14, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v102
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 15, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v107
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v103
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 18, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v103
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 19, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v107
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v116
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 14, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v116
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 15, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v121
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v117
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 18, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v117
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 19, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v121
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v123, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:18
        global_load_dwordx4 v[104:107], v6, s[4:5] offset:74
        global_load_dword v108, v2, s[4:5] offset:66
        global_load_d16_b16 v109, v2, s[4:5] offset:106
        global_load_d16_hi_b16 v109, v2, s[4:5] offset:0
        global_load_dwordx4 v[110:113], v1, s[28:29] offset:2
        global_load_dwordx4 v[114:117], v1, s[28:29] offset:18
        global_load_dwordx4 v[118:121], v6, s[28:29] offset:74
        global_load_dword v122, v2, s[28:29] offset:66
        global_load_d16_b16 v123, v2, s[28:29] offset:106
        global_load_d16_hi_b16 v123, v2, s[28:29] offset:0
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
        s_wait_loadcnt 0x18
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v136, v80, v136
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v150, v80, v150
        v_lshlrev_b32 v80, 2, v124
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 10, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v124
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 9, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v132
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v125
        v_and_b32 v82, s61, v82
        v_lshlrev_b32 v92, 6, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v125
        v_and_b32 v83, s61, v83
        v_lshlrev_b32 v92, 5, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v132
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v138
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 10, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v138
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 9, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v146
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v139
        v_and_b32 v88, s61, v88
        v_lshlrev_b32 v92, 6, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v139
        v_and_b32 v89, s61, v89
        v_lshlrev_b32 v92, 5, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v146
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v151, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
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
        v_lshlrev_b32 v80, 2, v126
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 2, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v126
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 1, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v133
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v127
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 2, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v127
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 3, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v133
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v140
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 2, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v140
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 1, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v147
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v141
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 2, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v141
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 3, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v147
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v151, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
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
        v_lshlrev_b32 v80, 2, v128
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 6, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v128
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 7, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v134
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v129
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 10, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v129
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 11, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v134
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v142
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 6, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v142
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 7, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v148
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v143
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 10, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v143
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 11, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v148
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v151, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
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
        v_lshlrev_b32 v80, 2, v130
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 14, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v130
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 15, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v135
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v131
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 18, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v131
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 19, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v135
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v144
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 14, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v144
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 15, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v149
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v145
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 18, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v145
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 19, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v149
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v32, v80, v5 :: v_dual_fmac_f32 v33, v81, v5
        v_dual_fmac_f32 v34, v82, v5 :: v_dual_fmac_f32 v35, v83, v5
        v_dual_fmac_f32 v36, v84, v5 :: v_dual_fmac_f32 v37, v85, v5
        v_dual_fmac_f32 v38, v86, v5 :: v_dual_fmac_f32 v39, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v40, v88, v5 :: v_dual_fmac_f32 v41, v89, v5
        v_dual_fmac_f32 v42, v90, v5 :: v_dual_fmac_f32 v43, v91, v5
        v_dual_fmac_f32 v44, v92, v5 :: v_dual_fmac_f32 v45, v93, v5
        v_dual_fmac_f32 v46, v94, v5 :: v_dual_fmac_f32 v47, v95, v5
        v_bfe_u32 v5, v151, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v64, v80, v5 :: v_dual_fmac_f32 v65, v81, v5
        v_dual_fmac_f32 v66, v82, v5 :: v_dual_fmac_f32 v67, v83, v5
        v_dual_fmac_f32 v68, v84, v5 :: v_dual_fmac_f32 v69, v85, v5
        v_dual_fmac_f32 v70, v86, v5 :: v_dual_fmac_f32 v71, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v72, v88, v5 :: v_dual_fmac_f32 v73, v89, v5
        v_dual_fmac_f32 v74, v90, v5 :: v_dual_fmac_f32 v75, v91, v5
        v_dual_fmac_f32 v76, v92, v5 :: v_dual_fmac_f32 v77, v93, v5
        v_dual_fmac_f32 v78, v94, v5 :: v_dual_fmac_f32 v79, v95, v5
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:34
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:50
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:90
        global_load_dword v136, v2, s[4:5] offset:70
        global_load_d16_b16 v137, v2, s[4:5] offset:108
        global_load_dwordx4 v[138:141], v1, s[28:29] offset:34
        global_load_dwordx4 v[142:145], v1, s[28:29] offset:50
        global_load_dwordx4 v[146:149], v6, s[28:29] offset:90
        global_load_dword v150, v2, s[28:29] offset:70
        global_load_d16_b16 v151, v2, s[28:29] offset:108
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 110, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 110
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        v_add_nc_u32 v6, s42, v6
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn4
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
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:18
        global_load_dwordx4 v[104:107], v6, s[4:5] offset:74
        global_load_dword v108, v2, s[4:5] offset:66
        global_load_d16_b16 v109, v2, s[4:5] offset:106
        global_load_d16_hi_b16 v109, v2, s[4:5] offset:0
        global_load_dwordx4 v[110:113], v1, s[28:29] offset:2
        global_load_dwordx4 v[114:117], v1, s[28:29] offset:18
        global_load_dwordx4 v[118:121], v6, s[28:29] offset:74
        global_load_dword v122, v2, s[28:29] offset:66
        global_load_d16_b16 v123, v2, s[28:29] offset:106
        global_load_d16_hi_b16 v123, v2, s[28:29] offset:0
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:0
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:16
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:64
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:576
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:592
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:640
        global_load_dwordx4 v[196:199], v4, s[34:35] offset:576
        global_load_dwordx4 v[200:203], v4, s[34:35] offset:592
        global_load_dwordx4 v[204:207], v3, s[34:35] offset:640
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:1152
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:1168
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:1216
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:1152
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:1168
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:1216
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:34
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:50
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:90
        global_load_dword v136, v2, s[4:5] offset:70
        global_load_d16_b16 v137, v2, s[4:5] offset:108
        global_load_dwordx4 v[138:141], v1, s[28:29] offset:34
        global_load_dwordx4 v[142:145], v1, s[28:29] offset:50
        global_load_dwordx4 v[146:149], v6, s[28:29] offset:90
        global_load_dword v150, v2, s[28:29] offset:70
        global_load_d16_b16 v151, v2, s[28:29] offset:108
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 110
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 110, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 110
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        v_add_nc_u32 v6, s42, v6
.Lturn2:
        global_load_dwordx4 v[232:235], v4, s[32:33] offset:1728
        global_load_dwordx4 v[236:239], v4, s[32:33] offset:1744
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:1792
        global_load_dwordx4 v[244:247], v4, s[34:35] offset:1728
        global_load_dwordx4 v[248:251], v4, s[34:35] offset:1744
        global_load_dwordx4 v[252:255], v3, s[34:35] offset:1792
        s_wait_loadcnt 0x22
        s_wait_loadcnt 0x1c
        v_cvt_f32_f16 v0, v109.h
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v108, v80, v108
        v_cvt_f32_f16 v7, v123.h
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v122, v80, v122
        v_lshlrev_b32 v80, 2, v96
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 10, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v96
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 9, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v104
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v97
        v_and_b32 v82, s61, v82
        v_lshlrev_b32 v92, 6, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v97
        v_and_b32 v83, s61, v83
        v_lshlrev_b32 v92, 5, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v104
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v110
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 10, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v110
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 9, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v118
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v111
        v_and_b32 v88, s61, v88
        v_lshlrev_b32 v92, 6, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v111
        v_and_b32 v89, s61, v89
        v_lshlrev_b32 v92, 5, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v118
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v123, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:2304
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:2320
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:2368
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:2304
        global_load_dwordx4 v[176:179], v4, s[34:35] offset:2320
        global_load_dwordx4 v[180:183], v3, s[34:35] offset:2368
        s_wait_loadcnt 0x1c
        v_lshlrev_b32 v80, 2, v98
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 2, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v98
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 1, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v105
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v99
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 2, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v99
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 3, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v105
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v112
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 2, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v112
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 1, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v119
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v113
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 2, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v113
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 3, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v119
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v123, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:2880
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:2896
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:2944
        global_load_dwordx4 v[196:199], v4, s[34:35] offset:2880
        global_load_dwordx4 v[200:203], v4, s[34:35] offset:2896
        global_load_dwordx4 v[204:207], v3, s[34:35] offset:2944
        s_wait_loadcnt 0x1c
        v_lshlrev_b32 v80, 2, v100
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 6, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v100
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 7, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v106
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v101
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 10, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v101
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 11, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v106
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v114
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 6, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v114
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 7, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v120
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v115
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 10, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v115
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 11, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v120
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v123, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:3456
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:3472
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:3520
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:3456
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:3472
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:3520
        s_wait_loadcnt 0x12
        v_lshlrev_b32 v80, 2, v102
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 14, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v102
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 15, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v107
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v103
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 18, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v103
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 19, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v107
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v116
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 14, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v116
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 15, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v121
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v117
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 18, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v117
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 19, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v121
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v123, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:18
        global_load_dwordx4 v[104:107], v6, s[4:5] offset:74
        global_load_dword v108, v2, s[4:5] offset:66
        global_load_d16_b16 v109, v2, s[4:5] offset:106
        global_load_d16_hi_b16 v109, v2, s[4:5] offset:0
        global_load_dwordx4 v[110:113], v1, s[28:29] offset:2
        global_load_dwordx4 v[114:117], v1, s[28:29] offset:18
        global_load_dwordx4 v[118:121], v6, s[28:29] offset:74
        global_load_dword v122, v2, s[28:29] offset:66
        global_load_d16_b16 v123, v2, s[28:29] offset:106
        global_load_d16_hi_b16 v123, v2, s[28:29] offset:0
        global_load_dwordx4 v[232:235], v4, s[32:33] offset:4032
        global_load_dwordx4 v[236:239], v4, s[32:33] offset:4048
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:4096
        global_load_dwordx4 v[244:247], v4, s[34:35] offset:4032
        global_load_dwordx4 v[248:251], v4, s[34:35] offset:4048
        global_load_dwordx4 v[252:255], v3, s[34:35] offset:4096
        s_wait_loadcnt 0x1e
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v136, v80, v136
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v150, v80, v150
        v_lshlrev_b32 v80, 2, v124
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 10, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v124
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 9, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v132
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v125
        v_and_b32 v82, s61, v82
        v_lshlrev_b32 v92, 6, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v125
        v_and_b32 v83, s61, v83
        v_lshlrev_b32 v92, 5, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v132
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v138
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 10, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v138
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 9, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v146
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v139
        v_and_b32 v88, s61, v88
        v_lshlrev_b32 v92, 6, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v139
        v_and_b32 v89, s61, v89
        v_lshlrev_b32 v92, 5, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v146
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v151, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[182:183], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v172, v88 :: v_dual_mul_f32 v89, v173, v89
        v_dual_mul_f32 v90, v174, v90 :: v_dual_mul_f32 v91, v175, v91
        v_dual_mul_f32 v92, v176, v92 :: v_dual_mul_f32 v93, v177, v93
        v_dual_mul_f32 v94, v178, v94 :: v_dual_mul_f32 v95, v179, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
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
        s_wait_loadcnt 0x1e
        v_lshlrev_b32 v80, 2, v126
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 2, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v126
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 1, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v133
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v127
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 2, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v127
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 3, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v133
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v140
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 2, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v140
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 1, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v147
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v141
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 2, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v141
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 3, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v147
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v151, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[206:207], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v196, v88 :: v_dual_mul_f32 v89, v197, v89
        v_dual_mul_f32 v90, v198, v90 :: v_dual_mul_f32 v91, v199, v91
        v_dual_mul_f32 v92, v200, v92 :: v_dual_mul_f32 v93, v201, v93
        v_dual_mul_f32 v94, v202, v94 :: v_dual_mul_f32 v95, v203, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:576
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:592
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:640
        global_load_dwordx4 v[196:199], v4, s[34:35] offset:576
        global_load_dwordx4 v[200:203], v4, s[34:35] offset:592
        global_load_dwordx4 v[204:207], v3, s[34:35] offset:640
        s_wait_loadcnt 0x1e
        v_lshlrev_b32 v80, 2, v128
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 6, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v128
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 7, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v134
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v129
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 10, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v129
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 11, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v134
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v142
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 6, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v142
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 7, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v148
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v143
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 10, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v143
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 11, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v148
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v151, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[216:217], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[218:219], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v208, v80 :: v_dual_mul_f32 v81, v209, v81
        v_dual_mul_f32 v82, v210, v82 :: v_dual_mul_f32 v83, v211, v83
        v_dual_mul_f32 v84, v212, v84 :: v_dual_mul_f32 v85, v213, v85
        v_dual_mul_f32 v86, v214, v86 :: v_dual_mul_f32 v87, v215, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[228:229], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[230:231], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v220, v88 :: v_dual_mul_f32 v89, v221, v89
        v_dual_mul_f32 v90, v222, v90 :: v_dual_mul_f32 v91, v223, v91
        v_dual_mul_f32 v92, v224, v92 :: v_dual_mul_f32 v93, v225, v93
        v_dual_mul_f32 v94, v226, v94 :: v_dual_mul_f32 v95, v227, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        global_load_dwordx4 v[208:211], v4, s[32:33] offset:1152
        global_load_dwordx4 v[212:215], v4, s[32:33] offset:1168
        global_load_dwordx4 v[216:219], v3, s[32:33] offset:1216
        global_load_dwordx4 v[220:223], v4, s[34:35] offset:1152
        global_load_dwordx4 v[224:227], v4, s[34:35] offset:1168
        global_load_dwordx4 v[228:231], v3, s[34:35] offset:1216
        s_wait_loadcnt 0x12
        v_lshlrev_b32 v80, 2, v130
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 14, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v130
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 15, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v135
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v131
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 18, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v131
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 19, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v135
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v144
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 14, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v144
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 15, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v149
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v145
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 18, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v145
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 19, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v149
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[154:155], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v24, v88, v5 :: v_dual_fmac_f32 v25, v89, v5
        v_dual_fmac_f32 v26, v90, v5 :: v_dual_fmac_f32 v27, v91, v5
        v_dual_fmac_f32 v28, v92, v5 :: v_dual_fmac_f32 v29, v93, v5
        v_dual_fmac_f32 v30, v94, v5 :: v_dual_fmac_f32 v31, v95, v5
        v_bfe_u32 v5, v151, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[240:241], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[242:243], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v232, v80 :: v_dual_mul_f32 v81, v233, v81
        v_dual_mul_f32 v82, v234, v82 :: v_dual_mul_f32 v83, v235, v83
        v_dual_mul_f32 v84, v236, v84 :: v_dual_mul_f32 v85, v237, v85
        v_dual_mul_f32 v86, v238, v86 :: v_dual_mul_f32 v87, v239, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        v_wmma_i32_16x16x16_iu8 v[88:95], v[252:253], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[254:255], v[158:159], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        v_dual_mul_f32 v88, v244, v88 :: v_dual_mul_f32 v89, v245, v89
        v_dual_mul_f32 v90, v246, v90 :: v_dual_mul_f32 v91, v247, v91
        v_dual_mul_f32 v92, v248, v92 :: v_dual_mul_f32 v93, v249, v93
        v_dual_mul_f32 v94, v250, v94 :: v_dual_mul_f32 v95, v251, v95
        v_dual_fmac_f32 v56, v88, v5 :: v_dual_fmac_f32 v57, v89, v5
        v_dual_fmac_f32 v58, v90, v5 :: v_dual_fmac_f32 v59, v91, v5
        v_dual_fmac_f32 v60, v92, v5 :: v_dual_fmac_f32 v61, v93, v5
        v_dual_fmac_f32 v62, v94, v5 :: v_dual_fmac_f32 v63, v95, v5
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:34
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:50
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:90
        global_load_dword v136, v2, s[4:5] offset:70
        global_load_d16_b16 v137, v2, s[4:5] offset:108
        global_load_dwordx4 v[138:141], v1, s[28:29] offset:34
        global_load_dwordx4 v[142:145], v1, s[28:29] offset:50
        global_load_dwordx4 v[146:149], v6, s[28:29] offset:90
        global_load_dword v150, v2, s[28:29] offset:70
        global_load_d16_b16 v151, v2, s[28:29] offset:108
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 110, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 110
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        v_add_nc_u32 v6, s42, v6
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
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:18
        global_load_dwordx4 v[104:107], v6, s[4:5] offset:74
        global_load_dword v108, v2, s[4:5] offset:66
        global_load_d16_b16 v109, v2, s[4:5] offset:106
        global_load_d16_hi_b16 v109, v2, s[4:5] offset:0
        global_load_dwordx4 v[110:113], v1, s[28:29] offset:2
        global_load_dwordx4 v[114:117], v1, s[28:29] offset:18
        global_load_dwordx4 v[118:121], v6, s[28:29] offset:74
        global_load_dword v122, v2, s[28:29] offset:66
        global_load_d16_b16 v123, v2, s[28:29] offset:106
        global_load_d16_hi_b16 v123, v2, s[28:29] offset:0
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:0
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:16
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:64
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:576
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:592
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:640
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:1152
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:1168
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:1216
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:34
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:50
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:90
        global_load_dword v136, v2, s[4:5] offset:70
        global_load_d16_b16 v137, v2, s[4:5] offset:108
        global_load_dwordx4 v[138:141], v1, s[28:29] offset:34
        global_load_dwordx4 v[142:145], v1, s[28:29] offset:50
        global_load_dwordx4 v[146:149], v6, s[28:29] offset:90
        global_load_dword v150, v2, s[28:29] offset:70
        global_load_d16_b16 v151, v2, s[28:29] offset:108
        s_lshr_b32 s40, s15, 3
        // what is ahead of the last turn is the row's start again, read and not used
        // s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them
        s_lshr_b32 s44, s15, 3
        s_mul_i32 s44, s44, 110
        s_mul_i32 s43, s15, 576
        s_sub_u32 s42, 110, s44
        s_cmp_eq_u32 s40, 1
        s_cselect_b32 s42, s42, 110
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        v_add_nc_u32 v6, s42, v6
.Lturn1:
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:1728
        global_load_dwordx4 v[200:203], v4, s[32:33] offset:1744
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:1792
        s_wait_loadcnt 0x16
        s_wait_loadcnt 0x13
        v_cvt_f32_f16 v0, v109.h
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v108, v80, v108
        v_cvt_f32_f16 v7, v123.h
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v122, v80, v122
        v_lshlrev_b32 v80, 2, v96
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 10, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v96
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 9, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v104
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v97
        v_and_b32 v82, s61, v82
        v_lshlrev_b32 v92, 6, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v97
        v_and_b32 v83, s61, v83
        v_lshlrev_b32 v92, 5, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v104
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v110
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 10, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v110
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 9, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v118
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v111
        v_and_b32 v88, s61, v88
        v_lshlrev_b32 v92, 6, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v111
        v_and_b32 v89, s61, v89
        v_lshlrev_b32 v92, 5, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v118
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v123, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:2304
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:2320
        global_load_dwordx4 v[168:171], v3, s[32:33] offset:2368
        s_wait_loadcnt 0x13
        v_lshlrev_b32 v80, 2, v98
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 2, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v98
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 1, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v105
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v99
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 2, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v99
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 3, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v105
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v112
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 2, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v112
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 1, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v119
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v113
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 2, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v113
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 3, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v119
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v123, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:2880
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:2896
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:2944
        s_wait_loadcnt 0x13
        v_lshlrev_b32 v80, 2, v100
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 6, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v100
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 7, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v106
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v101
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 10, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v101
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 11, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v106
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v114
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 6, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v114
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 7, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v120
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v115
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 10, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v115
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 11, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v120
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v123, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:3456
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:3472
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:3520
        s_wait_loadcnt 0x9
        v_lshlrev_b32 v80, 2, v102
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 14, v108
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v102
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 15, v108
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v107
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v103
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 18, v108
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v103
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 19, v108
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v107
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v116
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 14, v122
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v116
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 15, v122
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v121
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v117
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 18, v122
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v117
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 19, v122
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v121
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v109, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v123, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:2
        global_load_dwordx4 v[100:103], v1, s[4:5] offset:18
        global_load_dwordx4 v[104:107], v6, s[4:5] offset:74
        global_load_dword v108, v2, s[4:5] offset:66
        global_load_d16_b16 v109, v2, s[4:5] offset:106
        global_load_d16_hi_b16 v109, v2, s[4:5] offset:0
        global_load_dwordx4 v[110:113], v1, s[28:29] offset:2
        global_load_dwordx4 v[114:117], v1, s[28:29] offset:18
        global_load_dwordx4 v[118:121], v6, s[28:29] offset:74
        global_load_dword v122, v2, s[28:29] offset:66
        global_load_d16_b16 v123, v2, s[28:29] offset:106
        global_load_d16_hi_b16 v123, v2, s[28:29] offset:0
        global_load_dwordx4 v[196:199], v4, s[32:33] offset:4032
        global_load_dwordx4 v[200:203], v4, s[32:33] offset:4048
        global_load_dwordx4 v[204:207], v3, s[32:33] offset:4096
        s_wait_loadcnt 0x15
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v136, v80, v136
        v_sub_nc_u32 v80, v1, v2
        v_lshrrev_b32 v150, v80, v150
        v_lshlrev_b32 v80, 2, v124
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 10, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v124
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 9, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v132
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v125
        v_and_b32 v82, s61, v82
        v_lshlrev_b32 v92, 6, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v125
        v_and_b32 v83, s61, v83
        v_lshlrev_b32 v92, 5, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v132
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v138
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 10, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v138
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 9, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v146
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v139
        v_and_b32 v88, s61, v88
        v_lshlrev_b32 v92, 6, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v139
        v_and_b32 v89, s61, v89
        v_lshlrev_b32 v92, 5, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v146
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v151, 0, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[168:169], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[170:171], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v160, v80 :: v_dual_mul_f32 v81, v161, v81
        v_dual_mul_f32 v82, v162, v82 :: v_dual_mul_f32 v83, v163, v83
        v_dual_mul_f32 v84, v164, v84 :: v_dual_mul_f32 v85, v165, v85
        v_dual_mul_f32 v86, v166, v86 :: v_dual_mul_f32 v87, v167, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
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
        s_wait_loadcnt 0x15
        v_lshlrev_b32 v80, 2, v126
        v_and_b32 v80, s61, v80
        v_lshlrev_b32 v92, 2, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v126
        v_and_b32 v81, s61, v81
        v_lshlrev_b32 v92, 1, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v133
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v127
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 2, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v127
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 3, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v133
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v140
        v_and_b32 v86, s61, v86
        v_lshlrev_b32 v92, 2, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v140
        v_and_b32 v87, s61, v87
        v_lshlrev_b32 v92, 1, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v147
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v141
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 2, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v141
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 3, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v147
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v151, 4, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[180:181], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[182:183], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v172, v80 :: v_dual_mul_f32 v81, v173, v81
        v_dual_mul_f32 v82, v174, v82 :: v_dual_mul_f32 v83, v175, v83
        v_dual_mul_f32 v84, v176, v84 :: v_dual_mul_f32 v85, v177, v85
        v_dual_mul_f32 v86, v178, v86 :: v_dual_mul_f32 v87, v179, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        global_load_dwordx4 v[172:175], v4, s[32:33] offset:576
        global_load_dwordx4 v[176:179], v4, s[32:33] offset:592
        global_load_dwordx4 v[180:183], v3, s[32:33] offset:640
        s_wait_loadcnt 0x15
        v_lshlrev_b32 v80, 2, v128
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 6, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v128
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 7, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v134
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v129
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 10, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v129
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 11, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v134
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v142
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 6, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v142
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 7, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v148
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v143
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 10, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v143
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 11, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v148
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v151, 8, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[192:193], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[194:195], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v184, v80 :: v_dual_mul_f32 v81, v185, v81
        v_dual_mul_f32 v82, v186, v82 :: v_dual_mul_f32 v83, v187, v83
        v_dual_mul_f32 v84, v188, v84 :: v_dual_mul_f32 v85, v189, v85
        v_dual_mul_f32 v86, v190, v86 :: v_dual_mul_f32 v87, v191, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        global_load_dwordx4 v[184:187], v4, s[32:33] offset:1152
        global_load_dwordx4 v[188:191], v4, s[32:33] offset:1168
        global_load_dwordx4 v[192:195], v3, s[32:33] offset:1216
        s_wait_loadcnt 0x9
        v_lshlrev_b32 v80, 2, v130
        v_and_b32 v80, s61, v80
        v_lshrrev_b32 v92, 14, v136
        v_and_or_b32 v80, v92, s62, v80
        v_lshrrev_b32 v81, 6, v130
        v_and_b32 v81, s61, v81
        v_lshrrev_b32 v92, 15, v136
        v_and_or_b32 v81, v92, s62, v81
        v_lshlrev_b32 v84, 3, v135
        v_and_b32 v84, s63, v84
        v_lshlrev_b32 v82, 2, v131
        v_and_b32 v82, s61, v82
        v_lshrrev_b32 v92, 18, v136
        v_and_or_b32 v82, v92, s62, v82
        v_lshrrev_b32 v83, 6, v131
        v_and_b32 v83, s61, v83
        v_lshrrev_b32 v92, 19, v136
        v_and_or_b32 v83, v92, s62, v83
        v_lshrrev_b32 v85, 13, v135
        v_and_b32 v85, s63, v85
        v_lshlrev_b32 v86, 2, v144
        v_and_b32 v86, s61, v86
        v_lshrrev_b32 v92, 14, v150
        v_and_or_b32 v86, v92, s62, v86
        v_lshrrev_b32 v87, 6, v144
        v_and_b32 v87, s61, v87
        v_lshrrev_b32 v92, 15, v150
        v_and_or_b32 v87, v92, s62, v87
        v_lshlrev_b32 v90, 3, v149
        v_and_b32 v90, s63, v90
        v_lshlrev_b32 v88, 2, v145
        v_and_b32 v88, s61, v88
        v_lshrrev_b32 v92, 18, v150
        v_and_or_b32 v88, v92, s62, v88
        v_lshrrev_b32 v89, 6, v145
        v_and_b32 v89, s61, v89
        v_lshrrev_b32 v92, 19, v150
        v_and_or_b32 v89, v92, s62, v89
        v_lshrrev_b32 v91, 13, v149
        v_and_b32 v91, s63, v91
        ds_load_b32 v152, v80
        ds_load_b32 v153, v81
        ds_load_b32 v154, v82
        ds_load_b32 v155, v83
        ds_load_b32 v156, v86
        ds_load_b32 v157, v87
        ds_load_b32 v158, v88
        ds_load_b32 v159, v89
        ds_load_b64 v[80:81], v84 offset:2048
        ds_load_b64 v[82:83], v85 offset:2048
        ds_load_b64 v[86:87], v90 offset:2048
        ds_load_b64 v[88:89], v91 offset:2048
        s_wait_dscnt 0
        v_and_b32 v92, s64, v80
        v_xad_u32 v152, v152, v80, v92
        v_and_b32 v92, s64, v81
        v_xad_u32 v153, v153, v81, v92
        v_and_b32 v92, s64, v82
        v_xad_u32 v154, v154, v82, v92
        v_and_b32 v92, s64, v83
        v_xad_u32 v155, v155, v83, v92
        v_and_b32 v92, s64, v86
        v_xad_u32 v156, v156, v86, v92
        v_and_b32 v92, s64, v87
        v_xad_u32 v157, v157, v87, v92
        v_and_b32 v92, s64, v88
        v_xad_u32 v158, v158, v88, v92
        v_and_b32 v92, s64, v89
        v_xad_u32 v159, v159, v89, v92
        v_bfe_u32 v5, v137, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v0
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v16, v80, v5 :: v_dual_fmac_f32 v17, v81, v5
        v_dual_fmac_f32 v18, v82, v5 :: v_dual_fmac_f32 v19, v83, v5
        v_dual_fmac_f32 v20, v84, v5 :: v_dual_fmac_f32 v21, v85, v5
        v_dual_fmac_f32 v22, v86, v5 :: v_dual_fmac_f32 v23, v87, v5
        v_bfe_u32 v5, v151, 12, 4
        v_cvt_f32_u32 v5, v5
        v_fma_f32 v5, v5, 2.0, 1.0
        v_mul_f32 v5, v5, v7
        v_wmma_i32_16x16x16_iu8 v[80:87], v[204:205], v[156:157], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[206:207], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_mul_f32 v80, v196, v80 :: v_dual_mul_f32 v81, v197, v81
        v_dual_mul_f32 v82, v198, v82 :: v_dual_mul_f32 v83, v199, v83
        v_dual_mul_f32 v84, v200, v84 :: v_dual_mul_f32 v85, v201, v85
        v_dual_mul_f32 v86, v202, v86 :: v_dual_mul_f32 v87, v203, v87
        v_dual_fmac_f32 v48, v80, v5 :: v_dual_fmac_f32 v49, v81, v5
        v_dual_fmac_f32 v50, v82, v5 :: v_dual_fmac_f32 v51, v83, v5
        v_dual_fmac_f32 v52, v84, v5 :: v_dual_fmac_f32 v53, v85, v5
        v_dual_fmac_f32 v54, v86, v5 :: v_dual_fmac_f32 v55, v87, v5
        global_load_dwordx4 v[124:127], v1, s[4:5] offset:34
        global_load_dwordx4 v[128:131], v1, s[4:5] offset:50
        global_load_dwordx4 v[132:135], v6, s[4:5] offset:90
        global_load_dword v136, v2, s[4:5] offset:70
        global_load_d16_b16 v137, v2, s[4:5] offset:108
        global_load_dwordx4 v[138:141], v1, s[28:29] offset:34
        global_load_dwordx4 v[142:145], v1, s[28:29] offset:50
        global_load_dwordx4 v[146:149], v6, s[28:29] offset:90
        global_load_dword v150, v2, s[28:29] offset:70
        global_load_d16_b16 v151, v2, s[28:29] offset:108
        s_sub_u32 s40, s40, 1
        s_sub_u32 s42, 110, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 110
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        v_add_nc_u32 v2, s42, v2
        v_add_nc_u32 v6, s42, v6
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn1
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
