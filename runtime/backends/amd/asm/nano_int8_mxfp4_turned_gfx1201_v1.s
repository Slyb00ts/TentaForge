// =============================================================================
// File: nano_int8_mxfp4_turned_gfx1201_v1.s
// Description: MXFP4 rows that lie by their columns by token tiles of eight-bit codes on the integer matrix unit, 128 rows a workgroup, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int8_mxfp4_turned_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s46, v1
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s24, ttmp9, s13
        s_cmp_eq_u32 s12, 1
        s_cselect_b32 s24, ttmp9, s24
        s_mul_i32 s25, s24, s12
        s_sub_u32 s25, ttmp9, s25
        // s26 the record, s27 the wave's 32 rows, s50 its number in the group
        s_mov_b32 s60, 0x4b400000
        s_cmp_eq_u32 s14, 0
        s_cselect_b32 s26, s24, s25
        s_cselect_b32 s27, s25, s24
        s_mov_b32 s43, s46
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
        // a byte of a column is two rows sixteen apart, so of a wave's rows it has one a lane and tile
        s_lshr_b32 s30, s27, 1
        s_and_b32 s31, s27, 1
        s_lshl_b32 s33, s30, 6
        s_lshl_b32 s28, s31, 1
        s_add_u32 s28, s28, s33
        s_add_u32 s28, s28, 1572864
        s_add_u32 s28, s4, s28
        s_addc_u32 s29, s5, 0
        s_lshl_b32 s30, s30, 5
        s_add_u32 s30, s30, s31
        s_add_u32 s4, s4, s30
        s_addc_u32 s5, s5, 0
        s_mov_b32 s72, 0x06040200
        // s[32:33] the wave's token tile, the last one where the record has fewer
        s_add_u32 s30, s49, 15
        s_lshr_b32 s30, s30, 4
        s_sub_u32 s30, s30, 1
        s_min_u32 s30, s30, s50
        s_add_u32 s30, s30, s48
        s_mul_i32 s31, s15, 576
        s_mul_hi_u32 s33, s30, s31
        s_mul_i32 s32, s30, s31
        s_add_u32 s32, s32, s6
        s_addc_u32 s33, s33, s7
        // a lane is one of sixteen rows, or tokens, and one half of a block's columns
        v_and_b32 v5, 15, v0
        v_lshrrev_b32 v6, 4, v0
        v_lshlrev_b32 v2, 2, v5
        v_mul_u32_u24 v1, 3072, v6
        v_lshl_add_u32 v1, v5, 1, v1
        v_lshlrev_b32 v3, 4, v0
        v_lshlrev_b32 v4, 2, v5
        s_mul_i32 s30, s50, 2112
        v_add_nc_u32 v7, s30, v4
        v_lshlrev_b32 v5, 4, v5
        v_lshl_add_u32 v5, v6, 8, v5
        v_add_nc_u32 v5, s30, v5
        v_lshlrev_b32 v249, 5, v6
        v_lshlrev_b32 v6, 4, v0
        s_mov_b32 s61, 0x0f0f0f0f
        s_mov_b32 s62, 0x08080808
        s_mov_b32 s64, 0x3020100
        s_mov_b32 s65, 0xff
        s_mov_b32 s66, 0xf3f7fa04
        s_mov_b32 s67, 0xffffff00
        s_mov_b32 s68, 0x301ff00
        s_mov_b32 s69, 0xff000000
        s_mov_b32 s70, 0xc0805fc
        s_mov_b32 s71, 0xfeff0000
        v_mov_b32 v8, s60
        v_mov_b32 v9, s60
        v_mov_b32 v10, s60
        v_mov_b32 v11, s60
        v_mov_b32 v12, s60
        v_mov_b32 v13, s60
        v_mov_b32 v14, s60
        v_mov_b32 v15, s60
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
        global_load_dwordx4 v[232:235], v3, s[32:33] offset:64
        global_load_dwordx4 v[236:239], v3, s[32:33] offset:640
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:1216
        global_load_dwordx4 v[244:247], v3, s[32:33] offset:1792
        global_load_dword v248, v4, s[32:33] offset:0
        global_load_u16 v216, v2, s[28:29] offset:0
        global_load_u16 v217, v2, s[28:29] offset:768
        global_load_u16 v218, v2, s[28:29] offset:1536
        global_load_u16 v219, v2, s[28:29] offset:2304
        global_load_d16_u8 v184, v1, s[4:5] offset:0
        global_load_d16_hi_u8 v184, v1, s[4:5] offset:384
        global_load_d16_u8 v185, v1, s[4:5] offset:768
        global_load_d16_hi_u8 v185, v1, s[4:5] offset:1152
        global_load_d16_u8 v186, v1, s[4:5] offset:1536
        global_load_d16_hi_u8 v186, v1, s[4:5] offset:1920
        global_load_d16_u8 v187, v1, s[4:5] offset:2304
        global_load_d16_hi_u8 v187, v1, s[4:5] offset:2688
        global_load_d16_u8 v188, v1, s[4:5] offset:6144
        global_load_d16_hi_u8 v188, v1, s[4:5] offset:6528
        global_load_d16_u8 v189, v1, s[4:5] offset:6912
        global_load_d16_hi_u8 v189, v1, s[4:5] offset:7296
        global_load_d16_u8 v190, v1, s[4:5] offset:7680
        global_load_d16_hi_u8 v190, v1, s[4:5] offset:8064
        global_load_d16_u8 v191, v1, s[4:5] offset:8448
        global_load_d16_hi_u8 v191, v1, s[4:5] offset:8832
        global_load_d16_u8 v192, v1, s[4:5] offset:12288
        global_load_d16_hi_u8 v192, v1, s[4:5] offset:12672
        global_load_d16_u8 v193, v1, s[4:5] offset:13056
        global_load_d16_hi_u8 v193, v1, s[4:5] offset:13440
        global_load_d16_u8 v194, v1, s[4:5] offset:13824
        global_load_d16_hi_u8 v194, v1, s[4:5] offset:14208
        global_load_d16_u8 v195, v1, s[4:5] offset:14592
        global_load_d16_hi_u8 v195, v1, s[4:5] offset:14976
        global_load_d16_u8 v196, v1, s[4:5] offset:18432
        global_load_d16_hi_u8 v196, v1, s[4:5] offset:18816
        global_load_d16_u8 v197, v1, s[4:5] offset:19200
        global_load_d16_hi_u8 v197, v1, s[4:5] offset:19584
        global_load_d16_u8 v198, v1, s[4:5] offset:19968
        global_load_d16_hi_u8 v198, v1, s[4:5] offset:20352
        global_load_d16_u8 v199, v1, s[4:5] offset:20736
        global_load_d16_hi_u8 v199, v1, s[4:5] offset:21120
        global_load_d16_u8 v200, v1, s[4:5] offset:24576
        global_load_d16_hi_u8 v200, v1, s[4:5] offset:24960
        global_load_d16_u8 v201, v1, s[4:5] offset:25344
        global_load_d16_hi_u8 v201, v1, s[4:5] offset:25728
        global_load_d16_u8 v202, v1, s[4:5] offset:26112
        global_load_d16_hi_u8 v202, v1, s[4:5] offset:26496
        global_load_d16_u8 v203, v1, s[4:5] offset:26880
        global_load_d16_hi_u8 v203, v1, s[4:5] offset:27264
        global_load_d16_u8 v204, v1, s[4:5] offset:30720
        global_load_d16_hi_u8 v204, v1, s[4:5] offset:31104
        global_load_d16_u8 v205, v1, s[4:5] offset:31488
        global_load_d16_hi_u8 v205, v1, s[4:5] offset:31872
        global_load_d16_u8 v206, v1, s[4:5] offset:32256
        global_load_d16_hi_u8 v206, v1, s[4:5] offset:32640
        global_load_d16_u8 v207, v1, s[4:5] offset:33024
        global_load_d16_hi_u8 v207, v1, s[4:5] offset:33408
        global_load_d16_u8 v208, v1, s[4:5] offset:36864
        global_load_d16_hi_u8 v208, v1, s[4:5] offset:37248
        global_load_d16_u8 v209, v1, s[4:5] offset:37632
        global_load_d16_hi_u8 v209, v1, s[4:5] offset:38016
        global_load_d16_u8 v210, v1, s[4:5] offset:38400
        global_load_d16_hi_u8 v210, v1, s[4:5] offset:38784
        global_load_d16_u8 v211, v1, s[4:5] offset:39168
        global_load_d16_hi_u8 v211, v1, s[4:5] offset:39552
        global_load_d16_u8 v212, v1, s[4:5] offset:43008
        global_load_d16_hi_u8 v212, v1, s[4:5] offset:43392
        global_load_d16_u8 v213, v1, s[4:5] offset:43776
        global_load_d16_hi_u8 v213, v1, s[4:5] offset:44160
        global_load_d16_u8 v214, v1, s[4:5] offset:44544
        global_load_d16_hi_u8 v214, v1, s[4:5] offset:44928
        global_load_d16_u8 v215, v1, s[4:5] offset:45312
        global_load_d16_hi_u8 v215, v1, s[4:5] offset:45696
        s_wait_loadcnt 63
        ds_store_b128 v5, v[232:235] offset:0
        ds_store_b128 v5, v[236:239] offset:512
        ds_store_b128 v5, v[240:243] offset:1024
        ds_store_b128 v5, v[244:247] offset:1536
        ds_store_b32 v7, v248 offset:2048
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        // s40 the turns of two spans, s44 the bytes of the columns walked, s43 those of a token tile
        s_lshr_b32 s40, s15, 3
        s_mul_i32 s44, s15, 12288
        s_mov_b32 s43, s31
        s_mul_i32 s46, s15, 768
.Lturn:
        s_wait_loadcnt 0
        v_lshrrev_b32 v220, 8, v216
        v_and_b32 v216, 0xff, v216
        v_lshrrev_b32 v221, 8, v217
        v_and_b32 v217, 0xff, v217
        v_lshrrev_b32 v222, 8, v218
        v_and_b32 v218, 0xff, v218
        v_lshrrev_b32 v223, 8, v219
        v_and_b32 v219, 0xff, v219
        v_perm_b32 v184, v185, v184, s72
        v_perm_b32 v185, v187, v186, s72
        v_perm_b32 v186, v189, v188, s72
        v_perm_b32 v187, v191, v190, s72
        v_and_b32 v152, s61, v184
        v_and_b32 v153, s61, v185
        v_and_b32 v154, s61, v186
        v_and_b32 v155, s61, v187
        v_lshrrev_b32 v184, 4, v184
        v_lshrrev_b32 v185, 4, v185
        v_lshrrev_b32 v186, 4, v186
        v_lshrrev_b32 v187, 4, v187
        v_and_b32 v168, s61, v184
        v_and_b32 v169, s61, v185
        v_and_b32 v170, s61, v186
        v_and_b32 v171, s61, v187
        v_perm_b32 v192, v193, v192, s72
        v_perm_b32 v193, v195, v194, s72
        v_perm_b32 v194, v197, v196, s72
        v_perm_b32 v195, v199, v198, s72
        v_and_b32 v156, s61, v192
        v_and_b32 v157, s61, v193
        v_and_b32 v158, s61, v194
        v_and_b32 v159, s61, v195
        v_lshrrev_b32 v192, 4, v192
        v_lshrrev_b32 v193, 4, v193
        v_lshrrev_b32 v194, 4, v194
        v_lshrrev_b32 v195, 4, v195
        v_and_b32 v172, s61, v192
        v_and_b32 v173, s61, v193
        v_and_b32 v174, s61, v194
        v_and_b32 v175, s61, v195
        v_perm_b32 v200, v201, v200, s72
        v_perm_b32 v201, v203, v202, s72
        v_perm_b32 v202, v205, v204, s72
        v_perm_b32 v203, v207, v206, s72
        v_and_b32 v160, s61, v200
        v_and_b32 v161, s61, v201
        v_and_b32 v162, s61, v202
        v_and_b32 v163, s61, v203
        v_lshrrev_b32 v200, 4, v200
        v_lshrrev_b32 v201, 4, v201
        v_lshrrev_b32 v202, 4, v202
        v_lshrrev_b32 v203, 4, v203
        v_and_b32 v176, s61, v200
        v_and_b32 v177, s61, v201
        v_and_b32 v178, s61, v202
        v_and_b32 v179, s61, v203
        v_perm_b32 v208, v209, v208, s72
        v_perm_b32 v209, v211, v210, s72
        v_perm_b32 v210, v213, v212, s72
        v_perm_b32 v211, v215, v214, s72
        v_and_b32 v164, s61, v208
        v_and_b32 v165, s61, v209
        v_and_b32 v166, s61, v210
        v_and_b32 v167, s61, v211
        v_lshrrev_b32 v208, 4, v208
        v_lshrrev_b32 v209, 4, v209
        v_lshrrev_b32 v210, 4, v210
        v_lshrrev_b32 v211, 4, v211
        v_and_b32 v180, s61, v208
        v_and_b32 v181, s61, v209
        v_and_b32 v182, s61, v210
        v_and_b32 v183, s61, v211
        v_max3_u32 v96, v216, v217, v218
        v_max_u32 v96, v96, v219
        v_subrev_nc_u32 v96, 3, v96
        v_sub_nc_u32 v216, v216, v96
        v_sub_nc_u32 v217, v217, v96
        v_sub_nc_u32 v218, v218, v96
        v_sub_nc_u32 v219, v219, v96
        v_subrev_nc_u32 v96, 128, v96
        v_ldexp_f32 v96, 1.0, v96
        v_max3_u32 v97, v220, v221, v222
        v_max_u32 v97, v97, v223
        v_subrev_nc_u32 v97, 3, v97
        v_sub_nc_u32 v220, v220, v97
        v_sub_nc_u32 v221, v221, v97
        v_sub_nc_u32 v222, v222, v97
        v_sub_nc_u32 v223, v223, v97
        v_subrev_nc_u32 v97, 128, v97
        v_ldexp_f32 v97, 1.0, v97
        v_or3_b32 v102, v216, v217, v218
        v_or3_b32 v102, v102, v219, v220
        v_or3_b32 v102, v102, v221, v222
        v_or_b32 v102, v102, v223
        v_cmp_gt_i32 vcc_lo, 0, v102
        s_cmp_lg_u32 vcc_lo, 0
        v_lshl_add_u32 v98, s64, v216, s65
        v_lshl_add_u32 v99, s66, v216, s67
        v_lshl_add_u32 v100, s68, v216, s69
        v_lshl_add_u32 v101, s70, v216, s71
        s_cbranch_scc1 .Lfine0x0x0
.Lback0x0x0:
        v_perm_b32 v102, v99, v98, v152
        v_perm_b32 v103, v99, v98, v153
        v_perm_b32 v104, v99, v98, v154
        v_perm_b32 v105, v99, v98, v155
        v_xor_b32 v152, s62, v152
        v_xor_b32 v153, s62, v153
        v_xor_b32 v154, s62, v154
        v_xor_b32 v155, s62, v155
        v_perm_b32 v152, v101, v100, v152
        v_perm_b32 v153, v101, v100, v153
        v_perm_b32 v154, v101, v100, v154
        v_perm_b32 v155, v101, v100, v155
        v_xor_b32 v152, v152, v102
        v_xor_b32 v153, v153, v103
        v_xor_b32 v154, v154, v104
        v_xor_b32 v155, v155, v105
        v_lshl_add_u32 v98, s64, v217, s65
        v_lshl_add_u32 v99, s66, v217, s67
        v_lshl_add_u32 v100, s68, v217, s69
        v_lshl_add_u32 v101, s70, v217, s71
        s_cbranch_scc1 .Lfine0x0x1
.Lback0x0x1:
        v_perm_b32 v102, v99, v98, v156
        v_perm_b32 v103, v99, v98, v157
        v_perm_b32 v104, v99, v98, v158
        v_perm_b32 v105, v99, v98, v159
        v_xor_b32 v156, s62, v156
        v_xor_b32 v157, s62, v157
        v_xor_b32 v158, s62, v158
        v_xor_b32 v159, s62, v159
        v_perm_b32 v156, v101, v100, v156
        v_perm_b32 v157, v101, v100, v157
        v_perm_b32 v158, v101, v100, v158
        v_perm_b32 v159, v101, v100, v159
        v_xor_b32 v156, v156, v102
        v_xor_b32 v157, v157, v103
        v_xor_b32 v158, v158, v104
        v_xor_b32 v159, v159, v105
        v_lshl_add_u32 v98, s64, v218, s65
        v_lshl_add_u32 v99, s66, v218, s67
        v_lshl_add_u32 v100, s68, v218, s69
        v_lshl_add_u32 v101, s70, v218, s71
        s_cbranch_scc1 .Lfine0x0x2
.Lback0x0x2:
        v_perm_b32 v102, v99, v98, v160
        v_perm_b32 v103, v99, v98, v161
        v_perm_b32 v104, v99, v98, v162
        v_perm_b32 v105, v99, v98, v163
        v_xor_b32 v160, s62, v160
        v_xor_b32 v161, s62, v161
        v_xor_b32 v162, s62, v162
        v_xor_b32 v163, s62, v163
        v_perm_b32 v160, v101, v100, v160
        v_perm_b32 v161, v101, v100, v161
        v_perm_b32 v162, v101, v100, v162
        v_perm_b32 v163, v101, v100, v163
        v_xor_b32 v160, v160, v102
        v_xor_b32 v161, v161, v103
        v_xor_b32 v162, v162, v104
        v_xor_b32 v163, v163, v105
        v_lshl_add_u32 v98, s64, v219, s65
        v_lshl_add_u32 v99, s66, v219, s67
        v_lshl_add_u32 v100, s68, v219, s69
        v_lshl_add_u32 v101, s70, v219, s71
        s_cbranch_scc1 .Lfine0x0x3
.Lback0x0x3:
        v_perm_b32 v102, v99, v98, v164
        v_perm_b32 v103, v99, v98, v165
        v_perm_b32 v104, v99, v98, v166
        v_perm_b32 v105, v99, v98, v167
        v_xor_b32 v164, s62, v164
        v_xor_b32 v165, s62, v165
        v_xor_b32 v166, s62, v166
        v_xor_b32 v167, s62, v167
        v_perm_b32 v164, v101, v100, v164
        v_perm_b32 v165, v101, v100, v165
        v_perm_b32 v166, v101, v100, v166
        v_perm_b32 v167, v101, v100, v167
        v_xor_b32 v164, v164, v102
        v_xor_b32 v165, v165, v103
        v_xor_b32 v166, v166, v104
        v_xor_b32 v167, v167, v105
        v_lshl_add_u32 v98, s64, v220, s65
        v_lshl_add_u32 v99, s66, v220, s67
        v_lshl_add_u32 v100, s68, v220, s69
        v_lshl_add_u32 v101, s70, v220, s71
        s_cbranch_scc1 .Lfine0x1x0
.Lback0x1x0:
        v_perm_b32 v102, v99, v98, v168
        v_perm_b32 v103, v99, v98, v169
        v_perm_b32 v104, v99, v98, v170
        v_perm_b32 v105, v99, v98, v171
        v_xor_b32 v168, s62, v168
        v_xor_b32 v169, s62, v169
        v_xor_b32 v170, s62, v170
        v_xor_b32 v171, s62, v171
        v_perm_b32 v168, v101, v100, v168
        v_perm_b32 v169, v101, v100, v169
        v_perm_b32 v170, v101, v100, v170
        v_perm_b32 v171, v101, v100, v171
        v_xor_b32 v168, v168, v102
        v_xor_b32 v169, v169, v103
        v_xor_b32 v170, v170, v104
        v_xor_b32 v171, v171, v105
        v_lshl_add_u32 v98, s64, v221, s65
        v_lshl_add_u32 v99, s66, v221, s67
        v_lshl_add_u32 v100, s68, v221, s69
        v_lshl_add_u32 v101, s70, v221, s71
        s_cbranch_scc1 .Lfine0x1x1
.Lback0x1x1:
        v_perm_b32 v102, v99, v98, v172
        v_perm_b32 v103, v99, v98, v173
        v_perm_b32 v104, v99, v98, v174
        v_perm_b32 v105, v99, v98, v175
        v_xor_b32 v172, s62, v172
        v_xor_b32 v173, s62, v173
        v_xor_b32 v174, s62, v174
        v_xor_b32 v175, s62, v175
        v_perm_b32 v172, v101, v100, v172
        v_perm_b32 v173, v101, v100, v173
        v_perm_b32 v174, v101, v100, v174
        v_perm_b32 v175, v101, v100, v175
        v_xor_b32 v172, v172, v102
        v_xor_b32 v173, v173, v103
        v_xor_b32 v174, v174, v104
        v_xor_b32 v175, v175, v105
        v_lshl_add_u32 v98, s64, v222, s65
        v_lshl_add_u32 v99, s66, v222, s67
        v_lshl_add_u32 v100, s68, v222, s69
        v_lshl_add_u32 v101, s70, v222, s71
        s_cbranch_scc1 .Lfine0x1x2
.Lback0x1x2:
        v_perm_b32 v102, v99, v98, v176
        v_perm_b32 v103, v99, v98, v177
        v_perm_b32 v104, v99, v98, v178
        v_perm_b32 v105, v99, v98, v179
        v_xor_b32 v176, s62, v176
        v_xor_b32 v177, s62, v177
        v_xor_b32 v178, s62, v178
        v_xor_b32 v179, s62, v179
        v_perm_b32 v176, v101, v100, v176
        v_perm_b32 v177, v101, v100, v177
        v_perm_b32 v178, v101, v100, v178
        v_perm_b32 v179, v101, v100, v179
        v_xor_b32 v176, v176, v102
        v_xor_b32 v177, v177, v103
        v_xor_b32 v178, v178, v104
        v_xor_b32 v179, v179, v105
        v_lshl_add_u32 v98, s64, v223, s65
        v_lshl_add_u32 v99, s66, v223, s67
        v_lshl_add_u32 v100, s68, v223, s69
        v_lshl_add_u32 v101, s70, v223, s71
        s_cbranch_scc1 .Lfine0x1x3
.Lback0x1x3:
        v_perm_b32 v102, v99, v98, v180
        v_perm_b32 v103, v99, v98, v181
        v_perm_b32 v104, v99, v98, v182
        v_perm_b32 v105, v99, v98, v183
        v_xor_b32 v180, s62, v180
        v_xor_b32 v181, s62, v181
        v_xor_b32 v182, s62, v182
        v_xor_b32 v183, s62, v183
        v_perm_b32 v180, v101, v100, v180
        v_perm_b32 v181, v101, v100, v181
        v_perm_b32 v182, v101, v100, v182
        v_perm_b32 v183, v101, v100, v183
        v_xor_b32 v180, v180, v102
        v_xor_b32 v181, v181, v103
        v_xor_b32 v182, v182, v104
        v_xor_b32 v183, v183, v105
        global_load_dwordx4 v[232:235], v3, s[32:33] offset:2368
        global_load_dwordx4 v[236:239], v3, s[32:33] offset:2944
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:3520
        global_load_dwordx4 v[244:247], v3, s[32:33] offset:4096
        global_load_dword v248, v4, s[32:33] offset:2304
        global_load_u16 v216, v2, s[28:29] offset:3072
        global_load_u16 v217, v2, s[28:29] offset:3840
        global_load_u16 v218, v2, s[28:29] offset:4608
        global_load_u16 v219, v2, s[28:29] offset:5376
        global_load_d16_u8 v184, v1, s[4:5] offset:49152
        global_load_d16_hi_u8 v184, v1, s[4:5] offset:49536
        global_load_d16_u8 v185, v1, s[4:5] offset:49920
        global_load_d16_hi_u8 v185, v1, s[4:5] offset:50304
        global_load_d16_u8 v186, v1, s[4:5] offset:50688
        global_load_d16_hi_u8 v186, v1, s[4:5] offset:51072
        global_load_d16_u8 v187, v1, s[4:5] offset:51456
        global_load_d16_hi_u8 v187, v1, s[4:5] offset:51840
        global_load_d16_u8 v188, v1, s[4:5] offset:55296
        global_load_d16_hi_u8 v188, v1, s[4:5] offset:55680
        global_load_d16_u8 v189, v1, s[4:5] offset:56064
        global_load_d16_hi_u8 v189, v1, s[4:5] offset:56448
        global_load_d16_u8 v190, v1, s[4:5] offset:56832
        global_load_d16_hi_u8 v190, v1, s[4:5] offset:57216
        global_load_d16_u8 v191, v1, s[4:5] offset:57600
        global_load_d16_hi_u8 v191, v1, s[4:5] offset:57984
        global_load_d16_u8 v192, v1, s[4:5] offset:61440
        global_load_d16_hi_u8 v192, v1, s[4:5] offset:61824
        global_load_d16_u8 v193, v1, s[4:5] offset:62208
        global_load_d16_hi_u8 v193, v1, s[4:5] offset:62592
        global_load_d16_u8 v194, v1, s[4:5] offset:62976
        global_load_d16_hi_u8 v194, v1, s[4:5] offset:63360
        global_load_d16_u8 v195, v1, s[4:5] offset:63744
        global_load_d16_hi_u8 v195, v1, s[4:5] offset:64128
        global_load_d16_u8 v196, v1, s[4:5] offset:67584
        global_load_d16_hi_u8 v196, v1, s[4:5] offset:67968
        global_load_d16_u8 v197, v1, s[4:5] offset:68352
        global_load_d16_hi_u8 v197, v1, s[4:5] offset:68736
        global_load_d16_u8 v198, v1, s[4:5] offset:69120
        global_load_d16_hi_u8 v198, v1, s[4:5] offset:69504
        global_load_d16_u8 v199, v1, s[4:5] offset:69888
        global_load_d16_hi_u8 v199, v1, s[4:5] offset:70272
        global_load_d16_u8 v200, v1, s[4:5] offset:73728
        global_load_d16_hi_u8 v200, v1, s[4:5] offset:74112
        global_load_d16_u8 v201, v1, s[4:5] offset:74496
        global_load_d16_hi_u8 v201, v1, s[4:5] offset:74880
        global_load_d16_u8 v202, v1, s[4:5] offset:75264
        global_load_d16_hi_u8 v202, v1, s[4:5] offset:75648
        global_load_d16_u8 v203, v1, s[4:5] offset:76032
        global_load_d16_hi_u8 v203, v1, s[4:5] offset:76416
        global_load_d16_u8 v204, v1, s[4:5] offset:79872
        global_load_d16_hi_u8 v204, v1, s[4:5] offset:80256
        global_load_d16_u8 v205, v1, s[4:5] offset:80640
        global_load_d16_hi_u8 v205, v1, s[4:5] offset:81024
        global_load_d16_u8 v206, v1, s[4:5] offset:81408
        global_load_d16_hi_u8 v206, v1, s[4:5] offset:81792
        global_load_d16_u8 v207, v1, s[4:5] offset:82176
        global_load_d16_hi_u8 v207, v1, s[4:5] offset:82560
        global_load_d16_u8 v208, v1, s[4:5] offset:86016
        global_load_d16_hi_u8 v208, v1, s[4:5] offset:86400
        global_load_d16_u8 v209, v1, s[4:5] offset:86784
        global_load_d16_hi_u8 v209, v1, s[4:5] offset:87168
        global_load_d16_u8 v210, v1, s[4:5] offset:87552
        global_load_d16_hi_u8 v210, v1, s[4:5] offset:87936
        global_load_d16_u8 v211, v1, s[4:5] offset:88320
        global_load_d16_hi_u8 v211, v1, s[4:5] offset:88704
        global_load_d16_u8 v212, v1, s[4:5] offset:92160
        global_load_d16_hi_u8 v212, v1, s[4:5] offset:92544
        global_load_d16_u8 v213, v1, s[4:5] offset:92928
        global_load_d16_hi_u8 v213, v1, s[4:5] offset:93312
        global_load_d16_u8 v214, v1, s[4:5] offset:93696
        global_load_d16_hi_u8 v214, v1, s[4:5] offset:94080
        global_load_d16_u8 v215, v1, s[4:5] offset:94464
        global_load_d16_hi_u8 v215, v1, s[4:5] offset:94848
        ds_load_b128 v[112:115], v6 offset:0
        ds_load_b128 v[116:119], v6 offset:512
        ds_load_b128 v[120:123], v6 offset:1024
        ds_load_b128 v[124:127], v6 offset:1536
        ds_load_b128 v[144:147], v249 offset:2048
        ds_load_b128 v[148:151], v249 offset:2064
        ds_load_b128 v[128:131], v6 offset:2112
        ds_load_b128 v[132:135], v6 offset:2624
        ds_load_b128 v[136:139], v6 offset:3136
        ds_load_b128 v[140:143], v6 offset:3648
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 4
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v16, v80, v96 :: v_dual_fmac_f32 v17, v81, v96
        v_dual_fmac_f32 v18, v82, v96 :: v_dual_fmac_f32 v19, v83, v96
        v_dual_fmac_f32 v20, v84, v96 :: v_dual_fmac_f32 v21, v85, v96
        v_dual_fmac_f32 v22, v86, v96 :: v_dual_fmac_f32 v23, v87, v96
        v_dual_fmac_f32 v48, v88, v97 :: v_dual_fmac_f32 v49, v89, v97
        v_dual_fmac_f32 v50, v90, v97 :: v_dual_fmac_f32 v51, v91, v97
        v_dual_fmac_f32 v52, v92, v97 :: v_dual_fmac_f32 v53, v93, v97
        v_dual_fmac_f32 v54, v94, v97 :: v_dual_fmac_f32 v55, v95, v97
        ds_load_b128 v[144:147], v249 offset:4160
        ds_load_b128 v[148:151], v249 offset:4176
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lspan0
        ds_load_b128 v[112:115], v6 offset:4224
        ds_load_b128 v[116:119], v6 offset:4736
        ds_load_b128 v[120:123], v6 offset:5248
        ds_load_b128 v[124:127], v6 offset:5760
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 4
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v24, v80, v96 :: v_dual_fmac_f32 v25, v81, v96
        v_dual_fmac_f32 v26, v82, v96 :: v_dual_fmac_f32 v27, v83, v96
        v_dual_fmac_f32 v28, v84, v96 :: v_dual_fmac_f32 v29, v85, v96
        v_dual_fmac_f32 v30, v86, v96 :: v_dual_fmac_f32 v31, v87, v96
        v_dual_fmac_f32 v56, v88, v97 :: v_dual_fmac_f32 v57, v89, v97
        v_dual_fmac_f32 v58, v90, v97 :: v_dual_fmac_f32 v59, v91, v97
        v_dual_fmac_f32 v60, v92, v97 :: v_dual_fmac_f32 v61, v93, v97
        v_dual_fmac_f32 v62, v94, v97 :: v_dual_fmac_f32 v63, v95, v97
        ds_load_b128 v[144:147], v249 offset:6272
        ds_load_b128 v[148:151], v249 offset:6288
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Lspan0
        ds_load_b128 v[128:131], v6 offset:6336
        ds_load_b128 v[132:135], v6 offset:6848
        ds_load_b128 v[136:139], v6 offset:7360
        ds_load_b128 v[140:143], v6 offset:7872
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 4
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v32, v80, v96 :: v_dual_fmac_f32 v33, v81, v96
        v_dual_fmac_f32 v34, v82, v96 :: v_dual_fmac_f32 v35, v83, v96
        v_dual_fmac_f32 v36, v84, v96 :: v_dual_fmac_f32 v37, v85, v96
        v_dual_fmac_f32 v38, v86, v96 :: v_dual_fmac_f32 v39, v87, v96
        v_dual_fmac_f32 v64, v88, v97 :: v_dual_fmac_f32 v65, v89, v97
        v_dual_fmac_f32 v66, v90, v97 :: v_dual_fmac_f32 v67, v91, v97
        v_dual_fmac_f32 v68, v92, v97 :: v_dual_fmac_f32 v69, v93, v97
        v_dual_fmac_f32 v70, v94, v97 :: v_dual_fmac_f32 v71, v95, v97
        ds_load_b128 v[144:147], v249 offset:8384
        ds_load_b128 v[148:151], v249 offset:8400
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Lspan0
        s_wait_dscnt 2
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 0
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v40, v80, v96 :: v_dual_fmac_f32 v41, v81, v96
        v_dual_fmac_f32 v42, v82, v96 :: v_dual_fmac_f32 v43, v83, v96
        v_dual_fmac_f32 v44, v84, v96 :: v_dual_fmac_f32 v45, v85, v96
        v_dual_fmac_f32 v46, v86, v96 :: v_dual_fmac_f32 v47, v87, v96
        v_dual_fmac_f32 v72, v88, v97 :: v_dual_fmac_f32 v73, v89, v97
        v_dual_fmac_f32 v74, v90, v97 :: v_dual_fmac_f32 v75, v91, v97
        v_dual_fmac_f32 v76, v92, v97 :: v_dual_fmac_f32 v77, v93, v97
        v_dual_fmac_f32 v78, v94, v97 :: v_dual_fmac_f32 v79, v95, v97
.Lspan0:
        s_wait_dscnt 0
        s_wait_loadcnt 63
        ds_store_b128 v5, v[232:235] offset:8448
        ds_store_b128 v5, v[236:239] offset:8960
        ds_store_b128 v5, v[240:243] offset:9472
        ds_store_b128 v5, v[244:247] offset:9984
        ds_store_b32 v7, v248 offset:10496
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0
        // what is ahead of the last turn is the row's start again, read and not used
        s_sub_u32 s42, 98304, s44
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 98304
        s_wait_alu 0xfffe
        v_add_nc_u32 v1, s42, v1
        s_sub_u32 s42, 6144, s46
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 6144
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s42, v2
        s_sub_u32 s42, 4608, s43
        s_cmp_eq_u32 s40, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s42, s42, 4608
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s42, v3
        v_add_nc_u32 v4, s42, v4
        v_lshrrev_b32 v220, 8, v216
        v_and_b32 v216, 0xff, v216
        v_lshrrev_b32 v221, 8, v217
        v_and_b32 v217, 0xff, v217
        v_lshrrev_b32 v222, 8, v218
        v_and_b32 v218, 0xff, v218
        v_lshrrev_b32 v223, 8, v219
        v_and_b32 v219, 0xff, v219
        v_perm_b32 v184, v185, v184, s72
        v_perm_b32 v185, v187, v186, s72
        v_perm_b32 v186, v189, v188, s72
        v_perm_b32 v187, v191, v190, s72
        v_and_b32 v152, s61, v184
        v_and_b32 v153, s61, v185
        v_and_b32 v154, s61, v186
        v_and_b32 v155, s61, v187
        v_lshrrev_b32 v184, 4, v184
        v_lshrrev_b32 v185, 4, v185
        v_lshrrev_b32 v186, 4, v186
        v_lshrrev_b32 v187, 4, v187
        v_and_b32 v168, s61, v184
        v_and_b32 v169, s61, v185
        v_and_b32 v170, s61, v186
        v_and_b32 v171, s61, v187
        v_perm_b32 v192, v193, v192, s72
        v_perm_b32 v193, v195, v194, s72
        v_perm_b32 v194, v197, v196, s72
        v_perm_b32 v195, v199, v198, s72
        v_and_b32 v156, s61, v192
        v_and_b32 v157, s61, v193
        v_and_b32 v158, s61, v194
        v_and_b32 v159, s61, v195
        v_lshrrev_b32 v192, 4, v192
        v_lshrrev_b32 v193, 4, v193
        v_lshrrev_b32 v194, 4, v194
        v_lshrrev_b32 v195, 4, v195
        v_and_b32 v172, s61, v192
        v_and_b32 v173, s61, v193
        v_and_b32 v174, s61, v194
        v_and_b32 v175, s61, v195
        v_perm_b32 v200, v201, v200, s72
        v_perm_b32 v201, v203, v202, s72
        v_perm_b32 v202, v205, v204, s72
        v_perm_b32 v203, v207, v206, s72
        v_and_b32 v160, s61, v200
        v_and_b32 v161, s61, v201
        v_and_b32 v162, s61, v202
        v_and_b32 v163, s61, v203
        v_lshrrev_b32 v200, 4, v200
        v_lshrrev_b32 v201, 4, v201
        v_lshrrev_b32 v202, 4, v202
        v_lshrrev_b32 v203, 4, v203
        v_and_b32 v176, s61, v200
        v_and_b32 v177, s61, v201
        v_and_b32 v178, s61, v202
        v_and_b32 v179, s61, v203
        v_perm_b32 v208, v209, v208, s72
        v_perm_b32 v209, v211, v210, s72
        v_perm_b32 v210, v213, v212, s72
        v_perm_b32 v211, v215, v214, s72
        v_and_b32 v164, s61, v208
        v_and_b32 v165, s61, v209
        v_and_b32 v166, s61, v210
        v_and_b32 v167, s61, v211
        v_lshrrev_b32 v208, 4, v208
        v_lshrrev_b32 v209, 4, v209
        v_lshrrev_b32 v210, 4, v210
        v_lshrrev_b32 v211, 4, v211
        v_and_b32 v180, s61, v208
        v_and_b32 v181, s61, v209
        v_and_b32 v182, s61, v210
        v_and_b32 v183, s61, v211
        v_max3_u32 v96, v216, v217, v218
        v_max_u32 v96, v96, v219
        v_subrev_nc_u32 v96, 3, v96
        v_sub_nc_u32 v216, v216, v96
        v_sub_nc_u32 v217, v217, v96
        v_sub_nc_u32 v218, v218, v96
        v_sub_nc_u32 v219, v219, v96
        v_subrev_nc_u32 v96, 128, v96
        v_ldexp_f32 v96, 1.0, v96
        v_max3_u32 v97, v220, v221, v222
        v_max_u32 v97, v97, v223
        v_subrev_nc_u32 v97, 3, v97
        v_sub_nc_u32 v220, v220, v97
        v_sub_nc_u32 v221, v221, v97
        v_sub_nc_u32 v222, v222, v97
        v_sub_nc_u32 v223, v223, v97
        v_subrev_nc_u32 v97, 128, v97
        v_ldexp_f32 v97, 1.0, v97
        v_or3_b32 v102, v216, v217, v218
        v_or3_b32 v102, v102, v219, v220
        v_or3_b32 v102, v102, v221, v222
        v_or_b32 v102, v102, v223
        v_cmp_gt_i32 vcc_lo, 0, v102
        s_cmp_lg_u32 vcc_lo, 0
        v_lshl_add_u32 v98, s64, v216, s65
        v_lshl_add_u32 v99, s66, v216, s67
        v_lshl_add_u32 v100, s68, v216, s69
        v_lshl_add_u32 v101, s70, v216, s71
        s_cbranch_scc1 .Lfine1x0x0
.Lback1x0x0:
        v_perm_b32 v102, v99, v98, v152
        v_perm_b32 v103, v99, v98, v153
        v_perm_b32 v104, v99, v98, v154
        v_perm_b32 v105, v99, v98, v155
        v_xor_b32 v152, s62, v152
        v_xor_b32 v153, s62, v153
        v_xor_b32 v154, s62, v154
        v_xor_b32 v155, s62, v155
        v_perm_b32 v152, v101, v100, v152
        v_perm_b32 v153, v101, v100, v153
        v_perm_b32 v154, v101, v100, v154
        v_perm_b32 v155, v101, v100, v155
        v_xor_b32 v152, v152, v102
        v_xor_b32 v153, v153, v103
        v_xor_b32 v154, v154, v104
        v_xor_b32 v155, v155, v105
        v_lshl_add_u32 v98, s64, v217, s65
        v_lshl_add_u32 v99, s66, v217, s67
        v_lshl_add_u32 v100, s68, v217, s69
        v_lshl_add_u32 v101, s70, v217, s71
        s_cbranch_scc1 .Lfine1x0x1
.Lback1x0x1:
        v_perm_b32 v102, v99, v98, v156
        v_perm_b32 v103, v99, v98, v157
        v_perm_b32 v104, v99, v98, v158
        v_perm_b32 v105, v99, v98, v159
        v_xor_b32 v156, s62, v156
        v_xor_b32 v157, s62, v157
        v_xor_b32 v158, s62, v158
        v_xor_b32 v159, s62, v159
        v_perm_b32 v156, v101, v100, v156
        v_perm_b32 v157, v101, v100, v157
        v_perm_b32 v158, v101, v100, v158
        v_perm_b32 v159, v101, v100, v159
        v_xor_b32 v156, v156, v102
        v_xor_b32 v157, v157, v103
        v_xor_b32 v158, v158, v104
        v_xor_b32 v159, v159, v105
        v_lshl_add_u32 v98, s64, v218, s65
        v_lshl_add_u32 v99, s66, v218, s67
        v_lshl_add_u32 v100, s68, v218, s69
        v_lshl_add_u32 v101, s70, v218, s71
        s_cbranch_scc1 .Lfine1x0x2
.Lback1x0x2:
        v_perm_b32 v102, v99, v98, v160
        v_perm_b32 v103, v99, v98, v161
        v_perm_b32 v104, v99, v98, v162
        v_perm_b32 v105, v99, v98, v163
        v_xor_b32 v160, s62, v160
        v_xor_b32 v161, s62, v161
        v_xor_b32 v162, s62, v162
        v_xor_b32 v163, s62, v163
        v_perm_b32 v160, v101, v100, v160
        v_perm_b32 v161, v101, v100, v161
        v_perm_b32 v162, v101, v100, v162
        v_perm_b32 v163, v101, v100, v163
        v_xor_b32 v160, v160, v102
        v_xor_b32 v161, v161, v103
        v_xor_b32 v162, v162, v104
        v_xor_b32 v163, v163, v105
        v_lshl_add_u32 v98, s64, v219, s65
        v_lshl_add_u32 v99, s66, v219, s67
        v_lshl_add_u32 v100, s68, v219, s69
        v_lshl_add_u32 v101, s70, v219, s71
        s_cbranch_scc1 .Lfine1x0x3
.Lback1x0x3:
        v_perm_b32 v102, v99, v98, v164
        v_perm_b32 v103, v99, v98, v165
        v_perm_b32 v104, v99, v98, v166
        v_perm_b32 v105, v99, v98, v167
        v_xor_b32 v164, s62, v164
        v_xor_b32 v165, s62, v165
        v_xor_b32 v166, s62, v166
        v_xor_b32 v167, s62, v167
        v_perm_b32 v164, v101, v100, v164
        v_perm_b32 v165, v101, v100, v165
        v_perm_b32 v166, v101, v100, v166
        v_perm_b32 v167, v101, v100, v167
        v_xor_b32 v164, v164, v102
        v_xor_b32 v165, v165, v103
        v_xor_b32 v166, v166, v104
        v_xor_b32 v167, v167, v105
        v_lshl_add_u32 v98, s64, v220, s65
        v_lshl_add_u32 v99, s66, v220, s67
        v_lshl_add_u32 v100, s68, v220, s69
        v_lshl_add_u32 v101, s70, v220, s71
        s_cbranch_scc1 .Lfine1x1x0
.Lback1x1x0:
        v_perm_b32 v102, v99, v98, v168
        v_perm_b32 v103, v99, v98, v169
        v_perm_b32 v104, v99, v98, v170
        v_perm_b32 v105, v99, v98, v171
        v_xor_b32 v168, s62, v168
        v_xor_b32 v169, s62, v169
        v_xor_b32 v170, s62, v170
        v_xor_b32 v171, s62, v171
        v_perm_b32 v168, v101, v100, v168
        v_perm_b32 v169, v101, v100, v169
        v_perm_b32 v170, v101, v100, v170
        v_perm_b32 v171, v101, v100, v171
        v_xor_b32 v168, v168, v102
        v_xor_b32 v169, v169, v103
        v_xor_b32 v170, v170, v104
        v_xor_b32 v171, v171, v105
        v_lshl_add_u32 v98, s64, v221, s65
        v_lshl_add_u32 v99, s66, v221, s67
        v_lshl_add_u32 v100, s68, v221, s69
        v_lshl_add_u32 v101, s70, v221, s71
        s_cbranch_scc1 .Lfine1x1x1
.Lback1x1x1:
        v_perm_b32 v102, v99, v98, v172
        v_perm_b32 v103, v99, v98, v173
        v_perm_b32 v104, v99, v98, v174
        v_perm_b32 v105, v99, v98, v175
        v_xor_b32 v172, s62, v172
        v_xor_b32 v173, s62, v173
        v_xor_b32 v174, s62, v174
        v_xor_b32 v175, s62, v175
        v_perm_b32 v172, v101, v100, v172
        v_perm_b32 v173, v101, v100, v173
        v_perm_b32 v174, v101, v100, v174
        v_perm_b32 v175, v101, v100, v175
        v_xor_b32 v172, v172, v102
        v_xor_b32 v173, v173, v103
        v_xor_b32 v174, v174, v104
        v_xor_b32 v175, v175, v105
        v_lshl_add_u32 v98, s64, v222, s65
        v_lshl_add_u32 v99, s66, v222, s67
        v_lshl_add_u32 v100, s68, v222, s69
        v_lshl_add_u32 v101, s70, v222, s71
        s_cbranch_scc1 .Lfine1x1x2
.Lback1x1x2:
        v_perm_b32 v102, v99, v98, v176
        v_perm_b32 v103, v99, v98, v177
        v_perm_b32 v104, v99, v98, v178
        v_perm_b32 v105, v99, v98, v179
        v_xor_b32 v176, s62, v176
        v_xor_b32 v177, s62, v177
        v_xor_b32 v178, s62, v178
        v_xor_b32 v179, s62, v179
        v_perm_b32 v176, v101, v100, v176
        v_perm_b32 v177, v101, v100, v177
        v_perm_b32 v178, v101, v100, v178
        v_perm_b32 v179, v101, v100, v179
        v_xor_b32 v176, v176, v102
        v_xor_b32 v177, v177, v103
        v_xor_b32 v178, v178, v104
        v_xor_b32 v179, v179, v105
        v_lshl_add_u32 v98, s64, v223, s65
        v_lshl_add_u32 v99, s66, v223, s67
        v_lshl_add_u32 v100, s68, v223, s69
        v_lshl_add_u32 v101, s70, v223, s71
        s_cbranch_scc1 .Lfine1x1x3
.Lback1x1x3:
        v_perm_b32 v102, v99, v98, v180
        v_perm_b32 v103, v99, v98, v181
        v_perm_b32 v104, v99, v98, v182
        v_perm_b32 v105, v99, v98, v183
        v_xor_b32 v180, s62, v180
        v_xor_b32 v181, s62, v181
        v_xor_b32 v182, s62, v182
        v_xor_b32 v183, s62, v183
        v_perm_b32 v180, v101, v100, v180
        v_perm_b32 v181, v101, v100, v181
        v_perm_b32 v182, v101, v100, v182
        v_perm_b32 v183, v101, v100, v183
        v_xor_b32 v180, v180, v102
        v_xor_b32 v181, v181, v103
        v_xor_b32 v182, v182, v104
        v_xor_b32 v183, v183, v105
        global_load_dwordx4 v[232:235], v3, s[32:33] offset:64
        global_load_dwordx4 v[236:239], v3, s[32:33] offset:640
        global_load_dwordx4 v[240:243], v3, s[32:33] offset:1216
        global_load_dwordx4 v[244:247], v3, s[32:33] offset:1792
        global_load_dword v248, v4, s[32:33] offset:0
        global_load_u16 v216, v2, s[28:29] offset:0
        global_load_u16 v217, v2, s[28:29] offset:768
        global_load_u16 v218, v2, s[28:29] offset:1536
        global_load_u16 v219, v2, s[28:29] offset:2304
        global_load_d16_u8 v184, v1, s[4:5] offset:0
        global_load_d16_hi_u8 v184, v1, s[4:5] offset:384
        global_load_d16_u8 v185, v1, s[4:5] offset:768
        global_load_d16_hi_u8 v185, v1, s[4:5] offset:1152
        global_load_d16_u8 v186, v1, s[4:5] offset:1536
        global_load_d16_hi_u8 v186, v1, s[4:5] offset:1920
        global_load_d16_u8 v187, v1, s[4:5] offset:2304
        global_load_d16_hi_u8 v187, v1, s[4:5] offset:2688
        global_load_d16_u8 v188, v1, s[4:5] offset:6144
        global_load_d16_hi_u8 v188, v1, s[4:5] offset:6528
        global_load_d16_u8 v189, v1, s[4:5] offset:6912
        global_load_d16_hi_u8 v189, v1, s[4:5] offset:7296
        global_load_d16_u8 v190, v1, s[4:5] offset:7680
        global_load_d16_hi_u8 v190, v1, s[4:5] offset:8064
        global_load_d16_u8 v191, v1, s[4:5] offset:8448
        global_load_d16_hi_u8 v191, v1, s[4:5] offset:8832
        global_load_d16_u8 v192, v1, s[4:5] offset:12288
        global_load_d16_hi_u8 v192, v1, s[4:5] offset:12672
        global_load_d16_u8 v193, v1, s[4:5] offset:13056
        global_load_d16_hi_u8 v193, v1, s[4:5] offset:13440
        global_load_d16_u8 v194, v1, s[4:5] offset:13824
        global_load_d16_hi_u8 v194, v1, s[4:5] offset:14208
        global_load_d16_u8 v195, v1, s[4:5] offset:14592
        global_load_d16_hi_u8 v195, v1, s[4:5] offset:14976
        global_load_d16_u8 v196, v1, s[4:5] offset:18432
        global_load_d16_hi_u8 v196, v1, s[4:5] offset:18816
        global_load_d16_u8 v197, v1, s[4:5] offset:19200
        global_load_d16_hi_u8 v197, v1, s[4:5] offset:19584
        global_load_d16_u8 v198, v1, s[4:5] offset:19968
        global_load_d16_hi_u8 v198, v1, s[4:5] offset:20352
        global_load_d16_u8 v199, v1, s[4:5] offset:20736
        global_load_d16_hi_u8 v199, v1, s[4:5] offset:21120
        global_load_d16_u8 v200, v1, s[4:5] offset:24576
        global_load_d16_hi_u8 v200, v1, s[4:5] offset:24960
        global_load_d16_u8 v201, v1, s[4:5] offset:25344
        global_load_d16_hi_u8 v201, v1, s[4:5] offset:25728
        global_load_d16_u8 v202, v1, s[4:5] offset:26112
        global_load_d16_hi_u8 v202, v1, s[4:5] offset:26496
        global_load_d16_u8 v203, v1, s[4:5] offset:26880
        global_load_d16_hi_u8 v203, v1, s[4:5] offset:27264
        global_load_d16_u8 v204, v1, s[4:5] offset:30720
        global_load_d16_hi_u8 v204, v1, s[4:5] offset:31104
        global_load_d16_u8 v205, v1, s[4:5] offset:31488
        global_load_d16_hi_u8 v205, v1, s[4:5] offset:31872
        global_load_d16_u8 v206, v1, s[4:5] offset:32256
        global_load_d16_hi_u8 v206, v1, s[4:5] offset:32640
        global_load_d16_u8 v207, v1, s[4:5] offset:33024
        global_load_d16_hi_u8 v207, v1, s[4:5] offset:33408
        global_load_d16_u8 v208, v1, s[4:5] offset:36864
        global_load_d16_hi_u8 v208, v1, s[4:5] offset:37248
        global_load_d16_u8 v209, v1, s[4:5] offset:37632
        global_load_d16_hi_u8 v209, v1, s[4:5] offset:38016
        global_load_d16_u8 v210, v1, s[4:5] offset:38400
        global_load_d16_hi_u8 v210, v1, s[4:5] offset:38784
        global_load_d16_u8 v211, v1, s[4:5] offset:39168
        global_load_d16_hi_u8 v211, v1, s[4:5] offset:39552
        global_load_d16_u8 v212, v1, s[4:5] offset:43008
        global_load_d16_hi_u8 v212, v1, s[4:5] offset:43392
        global_load_d16_u8 v213, v1, s[4:5] offset:43776
        global_load_d16_hi_u8 v213, v1, s[4:5] offset:44160
        global_load_d16_u8 v214, v1, s[4:5] offset:44544
        global_load_d16_hi_u8 v214, v1, s[4:5] offset:44928
        global_load_d16_u8 v215, v1, s[4:5] offset:45312
        global_load_d16_hi_u8 v215, v1, s[4:5] offset:45696
        ds_load_b128 v[112:115], v6 offset:8448
        ds_load_b128 v[116:119], v6 offset:8960
        ds_load_b128 v[120:123], v6 offset:9472
        ds_load_b128 v[124:127], v6 offset:9984
        ds_load_b128 v[144:147], v249 offset:10496
        ds_load_b128 v[148:151], v249 offset:10512
        ds_load_b128 v[128:131], v6 offset:10560
        ds_load_b128 v[132:135], v6 offset:11072
        ds_load_b128 v[136:139], v6 offset:11584
        ds_load_b128 v[140:143], v6 offset:12096
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 4
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v16, v80, v96 :: v_dual_fmac_f32 v17, v81, v96
        v_dual_fmac_f32 v18, v82, v96 :: v_dual_fmac_f32 v19, v83, v96
        v_dual_fmac_f32 v20, v84, v96 :: v_dual_fmac_f32 v21, v85, v96
        v_dual_fmac_f32 v22, v86, v96 :: v_dual_fmac_f32 v23, v87, v96
        v_dual_fmac_f32 v48, v88, v97 :: v_dual_fmac_f32 v49, v89, v97
        v_dual_fmac_f32 v50, v90, v97 :: v_dual_fmac_f32 v51, v91, v97
        v_dual_fmac_f32 v52, v92, v97 :: v_dual_fmac_f32 v53, v93, v97
        v_dual_fmac_f32 v54, v94, v97 :: v_dual_fmac_f32 v55, v95, v97
        ds_load_b128 v[144:147], v249 offset:12608
        ds_load_b128 v[148:151], v249 offset:12624
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lspan1
        ds_load_b128 v[112:115], v6 offset:12672
        ds_load_b128 v[116:119], v6 offset:13184
        ds_load_b128 v[120:123], v6 offset:13696
        ds_load_b128 v[124:127], v6 offset:14208
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 4
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v24, v80, v96 :: v_dual_fmac_f32 v25, v81, v96
        v_dual_fmac_f32 v26, v82, v96 :: v_dual_fmac_f32 v27, v83, v96
        v_dual_fmac_f32 v28, v84, v96 :: v_dual_fmac_f32 v29, v85, v96
        v_dual_fmac_f32 v30, v86, v96 :: v_dual_fmac_f32 v31, v87, v96
        v_dual_fmac_f32 v56, v88, v97 :: v_dual_fmac_f32 v57, v89, v97
        v_dual_fmac_f32 v58, v90, v97 :: v_dual_fmac_f32 v59, v91, v97
        v_dual_fmac_f32 v60, v92, v97 :: v_dual_fmac_f32 v61, v93, v97
        v_dual_fmac_f32 v62, v94, v97 :: v_dual_fmac_f32 v63, v95, v97
        ds_load_b128 v[144:147], v249 offset:14720
        ds_load_b128 v[148:151], v249 offset:14736
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Lspan1
        ds_load_b128 v[128:131], v6 offset:14784
        ds_load_b128 v[132:135], v6 offset:15296
        ds_load_b128 v[136:139], v6 offset:15808
        ds_load_b128 v[140:143], v6 offset:16320
        s_wait_dscnt 6
        v_wmma_i32_16x16x16_iu8 v[80:87], v[112:113], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[112:113], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[114:115], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[114:115], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[116:117], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[116:117], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[118:119], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[118:119], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[120:121], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[120:121], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[122:123], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[122:123], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[124:125], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[124:125], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[126:127], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[126:127], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 4
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v32, v80, v96 :: v_dual_fmac_f32 v33, v81, v96
        v_dual_fmac_f32 v34, v82, v96 :: v_dual_fmac_f32 v35, v83, v96
        v_dual_fmac_f32 v36, v84, v96 :: v_dual_fmac_f32 v37, v85, v96
        v_dual_fmac_f32 v38, v86, v96 :: v_dual_fmac_f32 v39, v87, v96
        v_dual_fmac_f32 v64, v88, v97 :: v_dual_fmac_f32 v65, v89, v97
        v_dual_fmac_f32 v66, v90, v97 :: v_dual_fmac_f32 v67, v91, v97
        v_dual_fmac_f32 v68, v92, v97 :: v_dual_fmac_f32 v69, v93, v97
        v_dual_fmac_f32 v70, v94, v97 :: v_dual_fmac_f32 v71, v95, v97
        ds_load_b128 v[144:147], v249 offset:16832
        ds_load_b128 v[148:151], v249 offset:16848
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Lspan1
        s_wait_dscnt 2
        v_wmma_i32_16x16x16_iu8 v[80:87], v[128:129], v[152:153], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[128:129], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[130:131], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[130:131], v[170:171], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[132:133], v[156:157], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[132:133], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[134:135], v[158:159], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[134:135], v[174:175], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[160:161], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[176:177], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[138:139], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[138:139], v[178:179], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[164:165], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[142:143], v[166:167], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[142:143], v[182:183], v[88:95] neg_lo:[1,1,0]
        v_dual_subrev_f32 v80, s60, v80 :: v_dual_subrev_f32 v81, s60, v81
        v_dual_subrev_f32 v82, s60, v82 :: v_dual_subrev_f32 v83, s60, v83
        v_dual_subrev_f32 v84, s60, v84 :: v_dual_subrev_f32 v85, s60, v85
        v_dual_subrev_f32 v86, s60, v86 :: v_dual_subrev_f32 v87, s60, v87
        v_dual_subrev_f32 v88, s60, v88 :: v_dual_subrev_f32 v89, s60, v89
        v_dual_subrev_f32 v90, s60, v90 :: v_dual_subrev_f32 v91, s60, v91
        v_dual_subrev_f32 v92, s60, v92 :: v_dual_subrev_f32 v93, s60, v93
        v_dual_subrev_f32 v94, s60, v94 :: v_dual_subrev_f32 v95, s60, v95
        s_wait_dscnt 0
        v_dual_mul_f32 v80, v144, v80 :: v_dual_mul_f32 v81, v145, v81
        v_dual_mul_f32 v82, v146, v82 :: v_dual_mul_f32 v83, v147, v83
        v_dual_mul_f32 v84, v148, v84 :: v_dual_mul_f32 v85, v149, v85
        v_dual_mul_f32 v86, v150, v86 :: v_dual_mul_f32 v87, v151, v87
        v_dual_mul_f32 v88, v144, v88 :: v_dual_mul_f32 v89, v145, v89
        v_dual_mul_f32 v90, v146, v90 :: v_dual_mul_f32 v91, v147, v91
        v_dual_mul_f32 v92, v148, v92 :: v_dual_mul_f32 v93, v149, v93
        v_dual_mul_f32 v94, v150, v94 :: v_dual_mul_f32 v95, v151, v95
        v_dual_fmac_f32 v40, v80, v96 :: v_dual_fmac_f32 v41, v81, v96
        v_dual_fmac_f32 v42, v82, v96 :: v_dual_fmac_f32 v43, v83, v96
        v_dual_fmac_f32 v44, v84, v96 :: v_dual_fmac_f32 v45, v85, v96
        v_dual_fmac_f32 v46, v86, v96 :: v_dual_fmac_f32 v47, v87, v96
        v_dual_fmac_f32 v72, v88, v97 :: v_dual_fmac_f32 v73, v89, v97
        v_dual_fmac_f32 v74, v90, v97 :: v_dual_fmac_f32 v75, v91, v97
        v_dual_fmac_f32 v76, v92, v97 :: v_dual_fmac_f32 v77, v93, v97
        v_dual_fmac_f32 v78, v94, v97 :: v_dual_fmac_f32 v79, v95, v97
.Lspan1:
        s_wait_dscnt 0
        s_wait_loadcnt 63
        ds_store_b128 v5, v[232:235] offset:0
        ds_store_b128 v5, v[236:239] offset:512
        ds_store_b128 v5, v[240:243] offset:1024
        ds_store_b128 v5, v[244:247] offset:1536
        ds_store_b32 v7, v248 offset:2048
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        s_sub_u32 s40, s40, 1
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc0 .Lturn
        // the last turn's loads land in registers the stores use
        s_wait_loadcnt 0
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
.Lfine0x0x0:
        v_cmp_ne_i32 vcc_lo, -1, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x0x0
.Lfine0x0x1:
        v_cmp_ne_i32 vcc_lo, -1, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x0x1
.Lfine0x0x2:
        v_cmp_ne_i32 vcc_lo, -1, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x0x2
.Lfine0x0x3:
        v_cmp_ne_i32 vcc_lo, -1, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x0x3
.Lfine0x1x0:
        v_cmp_ne_i32 vcc_lo, -1, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x1x0
.Lfine0x1x1:
        v_cmp_ne_i32 vcc_lo, -1, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x1x1
.Lfine0x1x2:
        v_cmp_ne_i32 vcc_lo, -1, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x1x2
.Lfine0x1x3:
        v_cmp_ne_i32 vcc_lo, -1, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback0x1x3
.Lfine1x0x0:
        v_cmp_ne_i32 vcc_lo, -1, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v216
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x0x0
.Lfine1x0x1:
        v_cmp_ne_i32 vcc_lo, -1, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v217
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x0x1
.Lfine1x0x2:
        v_cmp_ne_i32 vcc_lo, -1, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v218
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x0x2
.Lfine1x0x3:
        v_cmp_ne_i32 vcc_lo, -1, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v219
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x0x3
.Lfine1x1x0:
        v_cmp_ne_i32 vcc_lo, -1, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x1x0
.Lfine1x1x1:
        v_cmp_ne_i32 vcc_lo, -1, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v221
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x1x1
.Lfine1x1x2:
        v_cmp_ne_i32 vcc_lo, -1, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v222
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x1x2
.Lfine1x1x3:
        v_cmp_ne_i32 vcc_lo, -1, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x20101ff, v98, vcc_lo
        v_cndmask_b32 v99, 0xf9fbfc02, v99, vcc_lo
        v_cndmask_b32 v100, 0x100ff00, v100, vcc_lo
        v_cndmask_b32 v101, 0x50302fe, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -2, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0x1010000, v98, vcc_lo
        v_cndmask_b32 v99, 0xfcfdfd01, v99, vcc_lo
        v_cndmask_b32 v100, 0x0, v100, vcc_lo
        v_cndmask_b32 v101, 0x20101ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -3, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfdfefe01, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0x10000ff, v101, vcc_lo
        v_cmp_ne_i32 vcc_lo, -4, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffff00, v98, vcc_lo
        v_cndmask_b32 v99, 0xfefeff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffff00ff, v100, vcc_lo
        v_cndmask_b32 v101, 0xff00, v101, vcc_lo
        v_cmp_lt_i32 vcc_lo, -5, v223
        s_wait_alu 0xfffd
        v_cndmask_b32 v98, 0xffffffff, v98, vcc_lo
        v_cndmask_b32 v99, 0xffffff00, v99, vcc_lo
        v_cndmask_b32 v100, 0xffffffff, v100, vcc_lo
        v_cndmask_b32 v101, 0xffffff00, v101, vcc_lo
        s_branch .Lback1x1x3
