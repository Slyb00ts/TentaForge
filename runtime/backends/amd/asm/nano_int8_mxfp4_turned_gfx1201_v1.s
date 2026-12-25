// =============================================================================
// File: nano_int8_mxfp4_turned_gfx1201_v1.s
// Description: MXFP4 rows that lie by their columns by up to 64 Q8B32 token rows on the integer matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_int8_mxfp4_turned_gfx1201_v1.s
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
        s_cmp_eq_u32 s14, 0
        s_cselect_b32 s26, s24, s25
        s_cselect_b32 s27, s25, s24
        s_lshl_b32 s28, s26, 5
        s_add_u32 s10, s10, s28
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[44:51], s[10:11], 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s49, 0
        s_cbranch_scc1 .Ldone
        s_lshl_b32 s28, s27, 5
        s_add_u32 s4, s4, s44
        s_addc_u32 s5, s5, s45
        s_add_u32 s4, s4, s28
        s_addc_u32 s5, s5, 0
        s_mul_i32 s30, s15, 576
        s_mul_hi_u32 s31, s48, s30
        s_mul_i32 s41, s48, s30
        s_add_u32 s6, s6, s41
        s_addc_u32 s7, s7, s31
        s_lshl_b32 s28, s27, 8
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, s47
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        s_mov_b32 s61, 0x0f0f0f0f
        s_mov_b32 s62, 0x08080808
        s_mov_b32 s64, 0x030201ff
        s_mov_b32 s63, 0xf3f7f904
        s_mov_b32 s66, 0x0201ff00
        s_mov_b32 s65, 0x0b0705fc
        s_mov_b32 s100, 0x06040200
        s_mov_b32 s101, 0x07050301
        v_mov_b32 v8, s60
        v_mov_b32 v9, s60
        v_mov_b32 v10, s60
        v_mov_b32 v11, s60
        v_mov_b32 v12, s60
        v_mov_b32 v13, s60
        v_mov_b32 v14, s60
        v_mov_b32 v15, s60
        v_and_b32 v7, 15, v0
        v_lshrrev_b32 v5, 4, v0
        v_mul_u32_u24 v1, 0, v5
        v_lshl_add_u32 v1, v7, 1, v1
        v_mul_u32_u24 v2, 0, v5
        s_lshl_b32 s28, s27, 5
        s_add_u32 s28, s28, 1572864
        v_lshl_add_u32 v2, v7, 2, v2
        v_add_nc_u32 v2, s28, v2
        v_and_b32 v7, 7, v0
        v_lshlrev_b32 v4, 3, v5
        v_add_nc_u32 v7, v4, v7
        v_lshlrev_b32 v4, 2, v7
        v_lshlrev_b32 v3, 4, v0
        v_mul_u32_u24 v5, 3072, v5
        v_add_nc_u32 v1, v1, v5
        s_mov_b32 s40, s6
        s_mov_b32 s41, s7
        s_mov_b32 s54, -1
        // the token tiles: their addresses, and which of them the record has
        s_add_u32 s42, s40, s30
        s_addc_u32 s43, s41, 0
        s_cmp_gt_u32 s49, 16
        s_cselect_b32 s55, -1, 0
        s_add_u32 s44, s42, s30
        s_addc_u32 s45, s43, 0
        s_cmp_gt_u32 s49, 32
        s_cselect_b32 s56, -1, 0
        s_add_u32 s46, s44, s30
        s_addc_u32 s47, s45, 0
        s_cmp_gt_u32 s49, 48
        s_cselect_b32 s57, -1, 0
        v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0
        v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0
        v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0
        v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0
        v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0
        v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0
        v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0
        v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0
        v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v33, 0
        v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v35, 0
        v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v37, 0
        v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v39, 0
        v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v41, 0
        v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v43, 0
        v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v45, 0
        v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v47, 0
        v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v49, 0
        v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v51, 0
        v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v53, 0
        v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v55, 0
        v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v57, 0
        v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v59, 0
        v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v61, 0
        v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v63, 0
        v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v65, 0
        v_dual_mov_b32 v66, 0 :: v_dual_mov_b32 v67, 0
        v_dual_mov_b32 v68, 0 :: v_dual_mov_b32 v69, 0
        v_dual_mov_b32 v70, 0 :: v_dual_mov_b32 v71, 0
        v_dual_mov_b32 v72, 0 :: v_dual_mov_b32 v73, 0
        v_dual_mov_b32 v74, 0 :: v_dual_mov_b32 v75, 0
        v_dual_mov_b32 v76, 0 :: v_dual_mov_b32 v77, 0
        v_dual_mov_b32 v78, 0 :: v_dual_mov_b32 v79, 0
        v_dual_mov_b32 v80, 0 :: v_dual_mov_b32 v81, 0
        v_dual_mov_b32 v82, 0 :: v_dual_mov_b32 v83, 0
        v_dual_mov_b32 v84, 0 :: v_dual_mov_b32 v85, 0
        v_dual_mov_b32 v86, 0 :: v_dual_mov_b32 v87, 0
        v_dual_mov_b32 v88, 0 :: v_dual_mov_b32 v89, 0
        v_dual_mov_b32 v90, 0 :: v_dual_mov_b32 v91, 0
        v_dual_mov_b32 v92, 0 :: v_dual_mov_b32 v93, 0
        v_dual_mov_b32 v94, 0 :: v_dual_mov_b32 v95, 0
        v_dual_mov_b32 v96, 0 :: v_dual_mov_b32 v97, 0
        v_dual_mov_b32 v98, 0 :: v_dual_mov_b32 v99, 0
        v_dual_mov_b32 v100, 0 :: v_dual_mov_b32 v101, 0
        v_dual_mov_b32 v102, 0 :: v_dual_mov_b32 v103, 0
        v_dual_mov_b32 v104, 0 :: v_dual_mov_b32 v105, 0
        v_dual_mov_b32 v106, 0 :: v_dual_mov_b32 v107, 0
        v_dual_mov_b32 v108, 0 :: v_dual_mov_b32 v109, 0
        v_dual_mov_b32 v110, 0 :: v_dual_mov_b32 v111, 0
        v_dual_mov_b32 v112, 0 :: v_dual_mov_b32 v113, 0
        v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v115, 0
        v_dual_mov_b32 v116, 0 :: v_dual_mov_b32 v117, 0
        v_dual_mov_b32 v118, 0 :: v_dual_mov_b32 v119, 0
        v_dual_mov_b32 v120, 0 :: v_dual_mov_b32 v121, 0
        v_dual_mov_b32 v122, 0 :: v_dual_mov_b32 v123, 0
        v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v125, 0
        v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v127, 0
        v_dual_mov_b32 v128, 0 :: v_dual_mov_b32 v129, 0
        v_dual_mov_b32 v130, 0 :: v_dual_mov_b32 v131, 0
        v_dual_mov_b32 v132, 0 :: v_dual_mov_b32 v133, 0
        v_dual_mov_b32 v134, 0 :: v_dual_mov_b32 v135, 0
        v_dual_mov_b32 v136, 0 :: v_dual_mov_b32 v137, 0
        v_dual_mov_b32 v138, 0 :: v_dual_mov_b32 v139, 0
        v_dual_mov_b32 v140, 0 :: v_dual_mov_b32 v141, 0
        v_dual_mov_b32 v142, 0 :: v_dual_mov_b32 v143, 0
        // s20 the block that was asked for last
        s_mov_b32 s20, -1
        s_add_u32 s20, s20, 1
        s_cmp_lt_u32 s20, 128
        s_cselect_b32 s37, -1, 0
        s_mul_i32 s36, s20, 768
        v_add_nc_u32 v238, s36, v2
        s_mov_b32 exec_lo, s37
        global_load_dword v188, v238, s[4:5]
        s_mov_b32 exec_lo, -1
        s_mul_i32 s36, s20, 12288
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 576
        s_wait_alu 0xfffe
        v_add_nc_u32 v238, s36, v3
        v_add_nc_u32 v239, s36, v4
        s_mov_b32 exec_lo, s37
        global_load_d16_b16 v180, v1, s[30:31] offset:0
        global_load_d16_hi_b16 v180, v1, s[30:31] offset:384
        global_load_d16_b16 v181, v1, s[30:31] offset:768
        global_load_d16_hi_b16 v181, v1, s[30:31] offset:1152
        global_load_d16_b16 v182, v1, s[30:31] offset:1536
        global_load_d16_hi_b16 v182, v1, s[30:31] offset:1920
        global_load_d16_b16 v183, v1, s[30:31] offset:2304
        global_load_d16_hi_b16 v183, v1, s[30:31] offset:2688
        global_load_d16_b16 v184, v1, s[30:31] offset:6144
        global_load_d16_hi_b16 v184, v1, s[30:31] offset:6528
        global_load_d16_b16 v185, v1, s[30:31] offset:6912
        global_load_d16_hi_b16 v185, v1, s[30:31] offset:7296
        global_load_d16_b16 v186, v1, s[30:31] offset:7680
        global_load_d16_hi_b16 v186, v1, s[30:31] offset:8064
        global_load_d16_b16 v187, v1, s[30:31] offset:8448
        global_load_d16_hi_b16 v187, v1, s[30:31] offset:8832
        s_and_b32 exec_lo, s37, s54
        global_load_dwordx4 v[189:192], v238, s[40:41] offset:64
        global_load_dword v193, v239, s[40:41]
        s_and_b32 exec_lo, s37, s55
        global_load_dwordx4 v[194:197], v238, s[42:43] offset:64
        global_load_dword v198, v239, s[42:43]
        s_and_b32 exec_lo, s37, s56
        global_load_dwordx4 v[199:202], v238, s[44:45] offset:64
        global_load_dword v203, v239, s[44:45]
        s_and_b32 exec_lo, s37, s57
        global_load_dwordx4 v[204:207], v238, s[46:47] offset:64
        global_load_dword v208, v239, s[46:47]
        s_mov_b32 exec_lo, -1
        s_add_u32 s20, s20, 1
        s_cmp_lt_u32 s20, 128
        s_cselect_b32 s37, -1, 0
        s_mul_i32 s36, s20, 768
        s_wait_alu 0xfffe
        v_add_nc_u32 v238, s36, v2
        s_mov_b32 exec_lo, s37
        global_load_dword v217, v238, s[4:5]
        s_mov_b32 exec_lo, -1
        s_mul_i32 s36, s20, 12288
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 576
        s_wait_alu 0xfffe
        v_add_nc_u32 v238, s36, v3
        v_add_nc_u32 v239, s36, v4
        s_mov_b32 exec_lo, s37
        global_load_d16_b16 v209, v1, s[30:31] offset:0
        global_load_d16_hi_b16 v209, v1, s[30:31] offset:384
        global_load_d16_b16 v210, v1, s[30:31] offset:768
        global_load_d16_hi_b16 v210, v1, s[30:31] offset:1152
        global_load_d16_b16 v211, v1, s[30:31] offset:1536
        global_load_d16_hi_b16 v211, v1, s[30:31] offset:1920
        global_load_d16_b16 v212, v1, s[30:31] offset:2304
        global_load_d16_hi_b16 v212, v1, s[30:31] offset:2688
        global_load_d16_b16 v213, v1, s[30:31] offset:6144
        global_load_d16_hi_b16 v213, v1, s[30:31] offset:6528
        global_load_d16_b16 v214, v1, s[30:31] offset:6912
        global_load_d16_hi_b16 v214, v1, s[30:31] offset:7296
        global_load_d16_b16 v215, v1, s[30:31] offset:7680
        global_load_d16_hi_b16 v215, v1, s[30:31] offset:8064
        global_load_d16_b16 v216, v1, s[30:31] offset:8448
        global_load_d16_hi_b16 v216, v1, s[30:31] offset:8832
        s_and_b32 exec_lo, s37, s54
        global_load_dwordx4 v[218:221], v238, s[40:41] offset:64
        global_load_dword v222, v239, s[40:41]
        s_and_b32 exec_lo, s37, s55
        global_load_dwordx4 v[223:226], v238, s[42:43] offset:64
        global_load_dword v227, v239, s[42:43]
        s_and_b32 exec_lo, s37, s56
        global_load_dwordx4 v[228:231], v238, s[44:45] offset:64
        global_load_dword v232, v239, s[44:45]
        s_and_b32 exec_lo, s37, s57
        global_load_dwordx4 v[233:236], v238, s[46:47] offset:64
        global_load_dword v237, v239, s[46:47]
        s_mov_b32 exec_lo, -1
.Lturn:
        s_wait_loadcnt 0x19
        v_and_b32 v144, s61, v180
        v_and_b32 v145, s61, v181
        v_and_b32 v146, s61, v182
        v_and_b32 v147, s61, v183
        v_lshrrev_b32 v180, 4, v180
        v_lshrrev_b32 v181, 4, v181
        v_lshrrev_b32 v182, 4, v182
        v_lshrrev_b32 v183, 4, v183
        v_and_b32 v148, s61, v180
        v_and_b32 v149, s61, v181
        v_and_b32 v150, s61, v182
        v_and_b32 v151, s61, v183
        v_perm_b32 v160, s63, s64, v144
        v_perm_b32 v161, s63, s64, v145
        v_perm_b32 v164, s63, s64, v146
        v_perm_b32 v165, s63, s64, v147
        v_perm_b32 v168, s63, s64, v148
        v_perm_b32 v169, s63, s64, v149
        v_perm_b32 v172, s63, s64, v150
        v_perm_b32 v173, s63, s64, v151
        v_xor_b32 v144, s62, v144
        v_xor_b32 v145, s62, v145
        v_xor_b32 v146, s62, v146
        v_xor_b32 v147, s62, v147
        v_xor_b32 v148, s62, v148
        v_xor_b32 v149, s62, v149
        v_xor_b32 v150, s62, v150
        v_xor_b32 v151, s62, v151
        v_perm_b32 v144, s65, s66, v144
        v_perm_b32 v145, s65, s66, v145
        v_perm_b32 v146, s65, s66, v146
        v_perm_b32 v147, s65, s66, v147
        v_perm_b32 v148, s65, s66, v148
        v_perm_b32 v149, s65, s66, v149
        v_perm_b32 v150, s65, s66, v150
        v_perm_b32 v151, s65, s66, v151
        v_xor_b32 v144, v144, v160
        v_xor_b32 v145, v145, v161
        v_xor_b32 v146, v146, v164
        v_xor_b32 v147, v147, v165
        v_xor_b32 v148, v148, v168
        v_xor_b32 v149, v149, v169
        v_xor_b32 v150, v150, v172
        v_xor_b32 v151, v151, v173
        v_perm_b32 v160, v145, v144, s100
        v_perm_b32 v161, v147, v146, s100
        v_perm_b32 v164, v149, v148, s100
        v_perm_b32 v165, v151, v150, s100
        v_perm_b32 v168, v145, v144, s101
        v_perm_b32 v169, v147, v146, s101
        v_perm_b32 v172, v149, v148, s101
        v_perm_b32 v173, v151, v150, s101
        v_and_b32 v144, s61, v184
        v_and_b32 v145, s61, v185
        v_and_b32 v146, s61, v186
        v_and_b32 v147, s61, v187
        v_lshrrev_b32 v184, 4, v184
        v_lshrrev_b32 v185, 4, v185
        v_lshrrev_b32 v186, 4, v186
        v_lshrrev_b32 v187, 4, v187
        v_and_b32 v148, s61, v184
        v_and_b32 v149, s61, v185
        v_and_b32 v150, s61, v186
        v_and_b32 v151, s61, v187
        v_perm_b32 v162, s63, s64, v144
        v_perm_b32 v163, s63, s64, v145
        v_perm_b32 v166, s63, s64, v146
        v_perm_b32 v167, s63, s64, v147
        v_perm_b32 v170, s63, s64, v148
        v_perm_b32 v171, s63, s64, v149
        v_perm_b32 v174, s63, s64, v150
        v_perm_b32 v175, s63, s64, v151
        v_xor_b32 v144, s62, v144
        v_xor_b32 v145, s62, v145
        v_xor_b32 v146, s62, v146
        v_xor_b32 v147, s62, v147
        v_xor_b32 v148, s62, v148
        v_xor_b32 v149, s62, v149
        v_xor_b32 v150, s62, v150
        v_xor_b32 v151, s62, v151
        v_perm_b32 v144, s65, s66, v144
        v_perm_b32 v145, s65, s66, v145
        v_perm_b32 v146, s65, s66, v146
        v_perm_b32 v147, s65, s66, v147
        v_perm_b32 v148, s65, s66, v148
        v_perm_b32 v149, s65, s66, v149
        v_perm_b32 v150, s65, s66, v150
        v_perm_b32 v151, s65, s66, v151
        v_xor_b32 v144, v144, v162
        v_xor_b32 v145, v145, v163
        v_xor_b32 v146, v146, v166
        v_xor_b32 v147, v147, v167
        v_xor_b32 v148, v148, v170
        v_xor_b32 v149, v149, v171
        v_xor_b32 v150, v150, v174
        v_xor_b32 v151, v151, v175
        v_perm_b32 v162, v145, v144, s100
        v_perm_b32 v163, v147, v146, s100
        v_perm_b32 v166, v149, v148, s100
        v_perm_b32 v167, v151, v150, s100
        v_perm_b32 v170, v145, v144, s101
        v_perm_b32 v171, v147, v146, s101
        v_perm_b32 v174, v149, v148, s101
        v_perm_b32 v175, v151, v150, s101
        v_xor_b32 v188, 0x80808080, v188
        v_bfe_i32 v176, v188, 0, 8
        v_bfe_i32 v177, v188, 8, 8
        v_bfe_i32 v178, v188, 16, 8
        v_bfe_i32 v179, v188, 24, 8
        v_ldexp_f32 v176, 1.0, v176
        v_ldexp_f32 v177, 1.0, v177
        v_ldexp_f32 v178, 1.0, v178
        v_ldexp_f32 v179, 1.0, v179
        v_mov_b32_dpp v152, v193 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v193 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v193 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v193 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v193 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v193 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v193 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v193 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[189:190], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[191:192], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v16, v144, v176 :: v_dual_fmac_f32 v17, v145, v176
        v_dual_fmac_f32 v18, v146, v176 :: v_dual_fmac_f32 v19, v147, v176
        v_dual_fmac_f32 v20, v148, v176 :: v_dual_fmac_f32 v21, v149, v176
        v_dual_fmac_f32 v22, v150, v176 :: v_dual_fmac_f32 v23, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[189:190], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[191:192], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v48, v144, v177 :: v_dual_fmac_f32 v49, v145, v177
        v_dual_fmac_f32 v50, v146, v177 :: v_dual_fmac_f32 v51, v147, v177
        v_dual_fmac_f32 v52, v148, v177 :: v_dual_fmac_f32 v53, v149, v177
        v_dual_fmac_f32 v54, v150, v177 :: v_dual_fmac_f32 v55, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[189:190], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[191:192], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v80, v144, v178 :: v_dual_fmac_f32 v81, v145, v178
        v_dual_fmac_f32 v82, v146, v178 :: v_dual_fmac_f32 v83, v147, v178
        v_dual_fmac_f32 v84, v148, v178 :: v_dual_fmac_f32 v85, v149, v178
        v_dual_fmac_f32 v86, v150, v178 :: v_dual_fmac_f32 v87, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[189:190], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[191:192], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v112, v144, v179 :: v_dual_fmac_f32 v113, v145, v179
        v_dual_fmac_f32 v114, v146, v179 :: v_dual_fmac_f32 v115, v147, v179
        v_dual_fmac_f32 v116, v148, v179 :: v_dual_fmac_f32 v117, v149, v179
        v_dual_fmac_f32 v118, v150, v179 :: v_dual_fmac_f32 v119, v151, v179
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lask0
        v_mov_b32_dpp v152, v198 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v198 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v198 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v198 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v198 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v198 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v198 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v198 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[194:195], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[196:197], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v24, v144, v176 :: v_dual_fmac_f32 v25, v145, v176
        v_dual_fmac_f32 v26, v146, v176 :: v_dual_fmac_f32 v27, v147, v176
        v_dual_fmac_f32 v28, v148, v176 :: v_dual_fmac_f32 v29, v149, v176
        v_dual_fmac_f32 v30, v150, v176 :: v_dual_fmac_f32 v31, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[194:195], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[196:197], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v56, v144, v177 :: v_dual_fmac_f32 v57, v145, v177
        v_dual_fmac_f32 v58, v146, v177 :: v_dual_fmac_f32 v59, v147, v177
        v_dual_fmac_f32 v60, v148, v177 :: v_dual_fmac_f32 v61, v149, v177
        v_dual_fmac_f32 v62, v150, v177 :: v_dual_fmac_f32 v63, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[194:195], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[196:197], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v88, v144, v178 :: v_dual_fmac_f32 v89, v145, v178
        v_dual_fmac_f32 v90, v146, v178 :: v_dual_fmac_f32 v91, v147, v178
        v_dual_fmac_f32 v92, v148, v178 :: v_dual_fmac_f32 v93, v149, v178
        v_dual_fmac_f32 v94, v150, v178 :: v_dual_fmac_f32 v95, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[194:195], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[196:197], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v120, v144, v179 :: v_dual_fmac_f32 v121, v145, v179
        v_dual_fmac_f32 v122, v146, v179 :: v_dual_fmac_f32 v123, v147, v179
        v_dual_fmac_f32 v124, v148, v179 :: v_dual_fmac_f32 v125, v149, v179
        v_dual_fmac_f32 v126, v150, v179 :: v_dual_fmac_f32 v127, v151, v179
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Lask0
        v_mov_b32_dpp v152, v203 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v203 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v203 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v203 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v203 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v203 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v203 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v203 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[199:200], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[201:202], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v32, v144, v176 :: v_dual_fmac_f32 v33, v145, v176
        v_dual_fmac_f32 v34, v146, v176 :: v_dual_fmac_f32 v35, v147, v176
        v_dual_fmac_f32 v36, v148, v176 :: v_dual_fmac_f32 v37, v149, v176
        v_dual_fmac_f32 v38, v150, v176 :: v_dual_fmac_f32 v39, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[199:200], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[201:202], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v64, v144, v177 :: v_dual_fmac_f32 v65, v145, v177
        v_dual_fmac_f32 v66, v146, v177 :: v_dual_fmac_f32 v67, v147, v177
        v_dual_fmac_f32 v68, v148, v177 :: v_dual_fmac_f32 v69, v149, v177
        v_dual_fmac_f32 v70, v150, v177 :: v_dual_fmac_f32 v71, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[199:200], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[201:202], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v96, v144, v178 :: v_dual_fmac_f32 v97, v145, v178
        v_dual_fmac_f32 v98, v146, v178 :: v_dual_fmac_f32 v99, v147, v178
        v_dual_fmac_f32 v100, v148, v178 :: v_dual_fmac_f32 v101, v149, v178
        v_dual_fmac_f32 v102, v150, v178 :: v_dual_fmac_f32 v103, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[199:200], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[201:202], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v128, v144, v179 :: v_dual_fmac_f32 v129, v145, v179
        v_dual_fmac_f32 v130, v146, v179 :: v_dual_fmac_f32 v131, v147, v179
        v_dual_fmac_f32 v132, v148, v179 :: v_dual_fmac_f32 v133, v149, v179
        v_dual_fmac_f32 v134, v150, v179 :: v_dual_fmac_f32 v135, v151, v179
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Lask0
        v_mov_b32_dpp v152, v208 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v208 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v208 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v208 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v208 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v208 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v208 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v208 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[204:205], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[206:207], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v40, v144, v176 :: v_dual_fmac_f32 v41, v145, v176
        v_dual_fmac_f32 v42, v146, v176 :: v_dual_fmac_f32 v43, v147, v176
        v_dual_fmac_f32 v44, v148, v176 :: v_dual_fmac_f32 v45, v149, v176
        v_dual_fmac_f32 v46, v150, v176 :: v_dual_fmac_f32 v47, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[204:205], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[206:207], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v72, v144, v177 :: v_dual_fmac_f32 v73, v145, v177
        v_dual_fmac_f32 v74, v146, v177 :: v_dual_fmac_f32 v75, v147, v177
        v_dual_fmac_f32 v76, v148, v177 :: v_dual_fmac_f32 v77, v149, v177
        v_dual_fmac_f32 v78, v150, v177 :: v_dual_fmac_f32 v79, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[204:205], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[206:207], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v104, v144, v178 :: v_dual_fmac_f32 v105, v145, v178
        v_dual_fmac_f32 v106, v146, v178 :: v_dual_fmac_f32 v107, v147, v178
        v_dual_fmac_f32 v108, v148, v178 :: v_dual_fmac_f32 v109, v149, v178
        v_dual_fmac_f32 v110, v150, v178 :: v_dual_fmac_f32 v111, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[204:205], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[206:207], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v136, v144, v179 :: v_dual_fmac_f32 v137, v145, v179
        v_dual_fmac_f32 v138, v146, v179 :: v_dual_fmac_f32 v139, v147, v179
        v_dual_fmac_f32 v140, v148, v179 :: v_dual_fmac_f32 v141, v149, v179
        v_dual_fmac_f32 v142, v150, v179 :: v_dual_fmac_f32 v143, v151, v179
.Lask0:
        s_add_u32 s20, s20, 1
        s_cmp_lt_u32 s20, 128
        s_cselect_b32 s37, -1, 0
        s_mul_i32 s36, s20, 768
        s_wait_alu 0xfffe
        v_add_nc_u32 v238, s36, v2
        s_mov_b32 exec_lo, s37
        global_load_dword v188, v238, s[4:5]
        s_mov_b32 exec_lo, -1
        s_mul_i32 s36, s20, 12288
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 576
        s_wait_alu 0xfffe
        v_add_nc_u32 v238, s36, v3
        v_add_nc_u32 v239, s36, v4
        s_mov_b32 exec_lo, s37
        global_load_d16_b16 v180, v1, s[30:31] offset:0
        global_load_d16_hi_b16 v180, v1, s[30:31] offset:384
        global_load_d16_b16 v181, v1, s[30:31] offset:768
        global_load_d16_hi_b16 v181, v1, s[30:31] offset:1152
        global_load_d16_b16 v182, v1, s[30:31] offset:1536
        global_load_d16_hi_b16 v182, v1, s[30:31] offset:1920
        global_load_d16_b16 v183, v1, s[30:31] offset:2304
        global_load_d16_hi_b16 v183, v1, s[30:31] offset:2688
        global_load_d16_b16 v184, v1, s[30:31] offset:6144
        global_load_d16_hi_b16 v184, v1, s[30:31] offset:6528
        global_load_d16_b16 v185, v1, s[30:31] offset:6912
        global_load_d16_hi_b16 v185, v1, s[30:31] offset:7296
        global_load_d16_b16 v186, v1, s[30:31] offset:7680
        global_load_d16_hi_b16 v186, v1, s[30:31] offset:8064
        global_load_d16_b16 v187, v1, s[30:31] offset:8448
        global_load_d16_hi_b16 v187, v1, s[30:31] offset:8832
        s_and_b32 exec_lo, s37, s54
        global_load_dwordx4 v[189:192], v238, s[40:41] offset:64
        global_load_dword v193, v239, s[40:41]
        s_and_b32 exec_lo, s37, s55
        global_load_dwordx4 v[194:197], v238, s[42:43] offset:64
        global_load_dword v198, v239, s[42:43]
        s_and_b32 exec_lo, s37, s56
        global_load_dwordx4 v[199:202], v238, s[44:45] offset:64
        global_load_dword v203, v239, s[44:45]
        s_and_b32 exec_lo, s37, s57
        global_load_dwordx4 v[204:207], v238, s[46:47] offset:64
        global_load_dword v208, v239, s[46:47]
        s_mov_b32 exec_lo, -1
        s_wait_loadcnt 0x19
        v_and_b32 v144, s61, v209
        v_and_b32 v145, s61, v210
        v_and_b32 v146, s61, v211
        v_and_b32 v147, s61, v212
        v_lshrrev_b32 v209, 4, v209
        v_lshrrev_b32 v210, 4, v210
        v_lshrrev_b32 v211, 4, v211
        v_lshrrev_b32 v212, 4, v212
        v_and_b32 v148, s61, v209
        v_and_b32 v149, s61, v210
        v_and_b32 v150, s61, v211
        v_and_b32 v151, s61, v212
        v_perm_b32 v160, s63, s64, v144
        v_perm_b32 v161, s63, s64, v145
        v_perm_b32 v164, s63, s64, v146
        v_perm_b32 v165, s63, s64, v147
        v_perm_b32 v168, s63, s64, v148
        v_perm_b32 v169, s63, s64, v149
        v_perm_b32 v172, s63, s64, v150
        v_perm_b32 v173, s63, s64, v151
        v_xor_b32 v144, s62, v144
        v_xor_b32 v145, s62, v145
        v_xor_b32 v146, s62, v146
        v_xor_b32 v147, s62, v147
        v_xor_b32 v148, s62, v148
        v_xor_b32 v149, s62, v149
        v_xor_b32 v150, s62, v150
        v_xor_b32 v151, s62, v151
        v_perm_b32 v144, s65, s66, v144
        v_perm_b32 v145, s65, s66, v145
        v_perm_b32 v146, s65, s66, v146
        v_perm_b32 v147, s65, s66, v147
        v_perm_b32 v148, s65, s66, v148
        v_perm_b32 v149, s65, s66, v149
        v_perm_b32 v150, s65, s66, v150
        v_perm_b32 v151, s65, s66, v151
        v_xor_b32 v144, v144, v160
        v_xor_b32 v145, v145, v161
        v_xor_b32 v146, v146, v164
        v_xor_b32 v147, v147, v165
        v_xor_b32 v148, v148, v168
        v_xor_b32 v149, v149, v169
        v_xor_b32 v150, v150, v172
        v_xor_b32 v151, v151, v173
        v_perm_b32 v160, v145, v144, s100
        v_perm_b32 v161, v147, v146, s100
        v_perm_b32 v164, v149, v148, s100
        v_perm_b32 v165, v151, v150, s100
        v_perm_b32 v168, v145, v144, s101
        v_perm_b32 v169, v147, v146, s101
        v_perm_b32 v172, v149, v148, s101
        v_perm_b32 v173, v151, v150, s101
        v_and_b32 v144, s61, v213
        v_and_b32 v145, s61, v214
        v_and_b32 v146, s61, v215
        v_and_b32 v147, s61, v216
        v_lshrrev_b32 v213, 4, v213
        v_lshrrev_b32 v214, 4, v214
        v_lshrrev_b32 v215, 4, v215
        v_lshrrev_b32 v216, 4, v216
        v_and_b32 v148, s61, v213
        v_and_b32 v149, s61, v214
        v_and_b32 v150, s61, v215
        v_and_b32 v151, s61, v216
        v_perm_b32 v162, s63, s64, v144
        v_perm_b32 v163, s63, s64, v145
        v_perm_b32 v166, s63, s64, v146
        v_perm_b32 v167, s63, s64, v147
        v_perm_b32 v170, s63, s64, v148
        v_perm_b32 v171, s63, s64, v149
        v_perm_b32 v174, s63, s64, v150
        v_perm_b32 v175, s63, s64, v151
        v_xor_b32 v144, s62, v144
        v_xor_b32 v145, s62, v145
        v_xor_b32 v146, s62, v146
        v_xor_b32 v147, s62, v147
        v_xor_b32 v148, s62, v148
        v_xor_b32 v149, s62, v149
        v_xor_b32 v150, s62, v150
        v_xor_b32 v151, s62, v151
        v_perm_b32 v144, s65, s66, v144
        v_perm_b32 v145, s65, s66, v145
        v_perm_b32 v146, s65, s66, v146
        v_perm_b32 v147, s65, s66, v147
        v_perm_b32 v148, s65, s66, v148
        v_perm_b32 v149, s65, s66, v149
        v_perm_b32 v150, s65, s66, v150
        v_perm_b32 v151, s65, s66, v151
        v_xor_b32 v144, v144, v162
        v_xor_b32 v145, v145, v163
        v_xor_b32 v146, v146, v166
        v_xor_b32 v147, v147, v167
        v_xor_b32 v148, v148, v170
        v_xor_b32 v149, v149, v171
        v_xor_b32 v150, v150, v174
        v_xor_b32 v151, v151, v175
        v_perm_b32 v162, v145, v144, s100
        v_perm_b32 v163, v147, v146, s100
        v_perm_b32 v166, v149, v148, s100
        v_perm_b32 v167, v151, v150, s100
        v_perm_b32 v170, v145, v144, s101
        v_perm_b32 v171, v147, v146, s101
        v_perm_b32 v174, v149, v148, s101
        v_perm_b32 v175, v151, v150, s101
        v_xor_b32 v217, 0x80808080, v217
        v_bfe_i32 v176, v217, 0, 8
        v_bfe_i32 v177, v217, 8, 8
        v_bfe_i32 v178, v217, 16, 8
        v_bfe_i32 v179, v217, 24, 8
        v_ldexp_f32 v176, 1.0, v176
        v_ldexp_f32 v177, 1.0, v177
        v_ldexp_f32 v178, 1.0, v178
        v_ldexp_f32 v179, 1.0, v179
        v_mov_b32_dpp v152, v222 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v222 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v222 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v222 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v222 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v222 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v222 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v222 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[218:219], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[220:221], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v16, v144, v176 :: v_dual_fmac_f32 v17, v145, v176
        v_dual_fmac_f32 v18, v146, v176 :: v_dual_fmac_f32 v19, v147, v176
        v_dual_fmac_f32 v20, v148, v176 :: v_dual_fmac_f32 v21, v149, v176
        v_dual_fmac_f32 v22, v150, v176 :: v_dual_fmac_f32 v23, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[218:219], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[220:221], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v48, v144, v177 :: v_dual_fmac_f32 v49, v145, v177
        v_dual_fmac_f32 v50, v146, v177 :: v_dual_fmac_f32 v51, v147, v177
        v_dual_fmac_f32 v52, v148, v177 :: v_dual_fmac_f32 v53, v149, v177
        v_dual_fmac_f32 v54, v150, v177 :: v_dual_fmac_f32 v55, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[218:219], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[220:221], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v80, v144, v178 :: v_dual_fmac_f32 v81, v145, v178
        v_dual_fmac_f32 v82, v146, v178 :: v_dual_fmac_f32 v83, v147, v178
        v_dual_fmac_f32 v84, v148, v178 :: v_dual_fmac_f32 v85, v149, v178
        v_dual_fmac_f32 v86, v150, v178 :: v_dual_fmac_f32 v87, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[218:219], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[220:221], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v112, v144, v179 :: v_dual_fmac_f32 v113, v145, v179
        v_dual_fmac_f32 v114, v146, v179 :: v_dual_fmac_f32 v115, v147, v179
        v_dual_fmac_f32 v116, v148, v179 :: v_dual_fmac_f32 v117, v149, v179
        v_dual_fmac_f32 v118, v150, v179 :: v_dual_fmac_f32 v119, v151, v179
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Lask1
        v_mov_b32_dpp v152, v227 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v227 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v227 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v227 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v227 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v227 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v227 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v227 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[223:224], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[225:226], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v24, v144, v176 :: v_dual_fmac_f32 v25, v145, v176
        v_dual_fmac_f32 v26, v146, v176 :: v_dual_fmac_f32 v27, v147, v176
        v_dual_fmac_f32 v28, v148, v176 :: v_dual_fmac_f32 v29, v149, v176
        v_dual_fmac_f32 v30, v150, v176 :: v_dual_fmac_f32 v31, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[223:224], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[225:226], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v56, v144, v177 :: v_dual_fmac_f32 v57, v145, v177
        v_dual_fmac_f32 v58, v146, v177 :: v_dual_fmac_f32 v59, v147, v177
        v_dual_fmac_f32 v60, v148, v177 :: v_dual_fmac_f32 v61, v149, v177
        v_dual_fmac_f32 v62, v150, v177 :: v_dual_fmac_f32 v63, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[223:224], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[225:226], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v88, v144, v178 :: v_dual_fmac_f32 v89, v145, v178
        v_dual_fmac_f32 v90, v146, v178 :: v_dual_fmac_f32 v91, v147, v178
        v_dual_fmac_f32 v92, v148, v178 :: v_dual_fmac_f32 v93, v149, v178
        v_dual_fmac_f32 v94, v150, v178 :: v_dual_fmac_f32 v95, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[223:224], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[225:226], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v120, v144, v179 :: v_dual_fmac_f32 v121, v145, v179
        v_dual_fmac_f32 v122, v146, v179 :: v_dual_fmac_f32 v123, v147, v179
        v_dual_fmac_f32 v124, v148, v179 :: v_dual_fmac_f32 v125, v149, v179
        v_dual_fmac_f32 v126, v150, v179 :: v_dual_fmac_f32 v127, v151, v179
        s_cmp_le_u32 s49, 32
        s_cbranch_scc1 .Lask1
        v_mov_b32_dpp v152, v232 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v232 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v232 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v232 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v232 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v232 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v232 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v232 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[228:229], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[230:231], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v32, v144, v176 :: v_dual_fmac_f32 v33, v145, v176
        v_dual_fmac_f32 v34, v146, v176 :: v_dual_fmac_f32 v35, v147, v176
        v_dual_fmac_f32 v36, v148, v176 :: v_dual_fmac_f32 v37, v149, v176
        v_dual_fmac_f32 v38, v150, v176 :: v_dual_fmac_f32 v39, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[228:229], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[230:231], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v64, v144, v177 :: v_dual_fmac_f32 v65, v145, v177
        v_dual_fmac_f32 v66, v146, v177 :: v_dual_fmac_f32 v67, v147, v177
        v_dual_fmac_f32 v68, v148, v177 :: v_dual_fmac_f32 v69, v149, v177
        v_dual_fmac_f32 v70, v150, v177 :: v_dual_fmac_f32 v71, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[228:229], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[230:231], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v96, v144, v178 :: v_dual_fmac_f32 v97, v145, v178
        v_dual_fmac_f32 v98, v146, v178 :: v_dual_fmac_f32 v99, v147, v178
        v_dual_fmac_f32 v100, v148, v178 :: v_dual_fmac_f32 v101, v149, v178
        v_dual_fmac_f32 v102, v150, v178 :: v_dual_fmac_f32 v103, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[228:229], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[230:231], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v128, v144, v179 :: v_dual_fmac_f32 v129, v145, v179
        v_dual_fmac_f32 v130, v146, v179 :: v_dual_fmac_f32 v131, v147, v179
        v_dual_fmac_f32 v132, v148, v179 :: v_dual_fmac_f32 v133, v149, v179
        v_dual_fmac_f32 v134, v150, v179 :: v_dual_fmac_f32 v135, v151, v179
        s_cmp_le_u32 s49, 48
        s_cbranch_scc1 .Lask1
        v_mov_b32_dpp v152, v237 dpp8:[0,0,0,0,0,0,0,0]
        v_mov_b32_dpp v153, v237 dpp8:[1,1,1,1,1,1,1,1]
        v_mov_b32_dpp v154, v237 dpp8:[2,2,2,2,2,2,2,2]
        v_mov_b32_dpp v155, v237 dpp8:[3,3,3,3,3,3,3,3]
        v_mov_b32_dpp v156, v237 dpp8:[4,4,4,4,4,4,4,4]
        v_mov_b32_dpp v157, v237 dpp8:[5,5,5,5,5,5,5,5]
        v_mov_b32_dpp v158, v237 dpp8:[6,6,6,6,6,6,6,6]
        v_mov_b32_dpp v159, v237 dpp8:[7,7,7,7,7,7,7,7]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[233:234], v[160:161], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[235:236], v[162:163], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v40, v144, v176 :: v_dual_fmac_f32 v41, v145, v176
        v_dual_fmac_f32 v42, v146, v176 :: v_dual_fmac_f32 v43, v147, v176
        v_dual_fmac_f32 v44, v148, v176 :: v_dual_fmac_f32 v45, v149, v176
        v_dual_fmac_f32 v46, v150, v176 :: v_dual_fmac_f32 v47, v151, v176
        v_wmma_i32_16x16x16_iu8 v[144:151], v[233:234], v[164:165], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[235:236], v[166:167], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v72, v144, v177 :: v_dual_fmac_f32 v73, v145, v177
        v_dual_fmac_f32 v74, v146, v177 :: v_dual_fmac_f32 v75, v147, v177
        v_dual_fmac_f32 v76, v148, v177 :: v_dual_fmac_f32 v77, v149, v177
        v_dual_fmac_f32 v78, v150, v177 :: v_dual_fmac_f32 v79, v151, v177
        v_wmma_i32_16x16x16_iu8 v[144:151], v[233:234], v[168:169], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[235:236], v[170:171], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v104, v144, v178 :: v_dual_fmac_f32 v105, v145, v178
        v_dual_fmac_f32 v106, v146, v178 :: v_dual_fmac_f32 v107, v147, v178
        v_dual_fmac_f32 v108, v148, v178 :: v_dual_fmac_f32 v109, v149, v178
        v_dual_fmac_f32 v110, v150, v178 :: v_dual_fmac_f32 v111, v151, v178
        v_wmma_i32_16x16x16_iu8 v[144:151], v[233:234], v[172:173], v[8:15] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[144:151], v[235:236], v[174:175], v[144:151] neg_lo:[1,1,0]
        v_dual_subrev_f32 v144, s60, v144 :: v_dual_subrev_f32 v145, s60, v145
        v_dual_subrev_f32 v146, s60, v146 :: v_dual_subrev_f32 v147, s60, v147
        v_dual_subrev_f32 v148, s60, v148 :: v_dual_subrev_f32 v149, s60, v149
        v_dual_subrev_f32 v150, s60, v150 :: v_dual_subrev_f32 v151, s60, v151
        v_dual_mul_f32 v144, v152, v144 :: v_dual_mul_f32 v145, v153, v145
        v_dual_mul_f32 v146, v154, v146 :: v_dual_mul_f32 v147, v155, v147
        v_dual_mul_f32 v148, v156, v148 :: v_dual_mul_f32 v149, v157, v149
        v_dual_mul_f32 v150, v158, v150 :: v_dual_mul_f32 v151, v159, v151
        v_dual_fmac_f32 v136, v144, v179 :: v_dual_fmac_f32 v137, v145, v179
        v_dual_fmac_f32 v138, v146, v179 :: v_dual_fmac_f32 v139, v147, v179
        v_dual_fmac_f32 v140, v148, v179 :: v_dual_fmac_f32 v141, v149, v179
        v_dual_fmac_f32 v142, v150, v179 :: v_dual_fmac_f32 v143, v151, v179
.Lask1:
        s_add_u32 s20, s20, 1
        s_cmp_lt_u32 s20, 128
        s_cselect_b32 s37, -1, 0
        s_mul_i32 s36, s20, 768
        s_wait_alu 0xfffe
        v_add_nc_u32 v238, s36, v2
        s_mov_b32 exec_lo, s37
        global_load_dword v217, v238, s[4:5]
        s_mov_b32 exec_lo, -1
        s_mul_i32 s36, s20, 12288
        s_wait_alu 0xfffe
        s_add_u32 s30, s4, s36
        s_addc_u32 s31, s5, 0
        s_mul_i32 s36, s20, 576
        s_wait_alu 0xfffe
        v_add_nc_u32 v238, s36, v3
        v_add_nc_u32 v239, s36, v4
        s_mov_b32 exec_lo, s37
        global_load_d16_b16 v209, v1, s[30:31] offset:0
        global_load_d16_hi_b16 v209, v1, s[30:31] offset:384
        global_load_d16_b16 v210, v1, s[30:31] offset:768
        global_load_d16_hi_b16 v210, v1, s[30:31] offset:1152
        global_load_d16_b16 v211, v1, s[30:31] offset:1536
        global_load_d16_hi_b16 v211, v1, s[30:31] offset:1920
        global_load_d16_b16 v212, v1, s[30:31] offset:2304
        global_load_d16_hi_b16 v212, v1, s[30:31] offset:2688
        global_load_d16_b16 v213, v1, s[30:31] offset:6144
        global_load_d16_hi_b16 v213, v1, s[30:31] offset:6528
        global_load_d16_b16 v214, v1, s[30:31] offset:6912
        global_load_d16_hi_b16 v214, v1, s[30:31] offset:7296
        global_load_d16_b16 v215, v1, s[30:31] offset:7680
        global_load_d16_hi_b16 v215, v1, s[30:31] offset:8064
        global_load_d16_b16 v216, v1, s[30:31] offset:8448
        global_load_d16_hi_b16 v216, v1, s[30:31] offset:8832
        s_and_b32 exec_lo, s37, s54
        global_load_dwordx4 v[218:221], v238, s[40:41] offset:64
        global_load_dword v222, v239, s[40:41]
        s_and_b32 exec_lo, s37, s55
        global_load_dwordx4 v[223:226], v238, s[42:43] offset:64
        global_load_dword v227, v239, s[42:43]
        s_and_b32 exec_lo, s37, s56
        global_load_dwordx4 v[228:231], v238, s[44:45] offset:64
        global_load_dword v232, v239, s[44:45]
        s_and_b32 exec_lo, s37, s57
        global_load_dwordx4 v[233:236], v238, s[46:47] offset:64
        global_load_dword v237, v239, s[46:47]
        s_mov_b32 exec_lo, -1
        s_cmp_lt_u32 s20, 129
        s_cbranch_scc1 .Lturn
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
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
        global_store_dword v5, v80, s[8:9] offset:128
        global_store_dword v5, v112, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v17, s[8:9] offset:0
        global_store_dword v5, v49, s[8:9] offset:64
        global_store_dword v5, v81, s[8:9] offset:128
        global_store_dword v5, v113, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v18, s[8:9] offset:0
        global_store_dword v5, v50, s[8:9] offset:64
        global_store_dword v5, v82, s[8:9] offset:128
        global_store_dword v5, v114, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v19, s[8:9] offset:0
        global_store_dword v5, v51, s[8:9] offset:64
        global_store_dword v5, v83, s[8:9] offset:128
        global_store_dword v5, v115, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v20, s[8:9] offset:0
        global_store_dword v5, v52, s[8:9] offset:64
        global_store_dword v5, v84, s[8:9] offset:128
        global_store_dword v5, v116, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v21, s[8:9] offset:0
        global_store_dword v5, v53, s[8:9] offset:64
        global_store_dword v5, v85, s[8:9] offset:128
        global_store_dword v5, v117, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v22, s[8:9] offset:0
        global_store_dword v5, v54, s[8:9] offset:64
        global_store_dword v5, v86, s[8:9] offset:128
        global_store_dword v5, v118, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v23, s[8:9] offset:0
        global_store_dword v5, v55, s[8:9] offset:64
        global_store_dword v5, v87, s[8:9] offset:128
        global_store_dword v5, v119, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        s_cmp_le_u32 s49, 16
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v6, 9, v6
        s_mul_i32 s28, s17, 9
        s_wait_alu 0xfffe
        v_add_nc_u32 v5, s28, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v24, s[8:9] offset:0
        global_store_dword v5, v56, s[8:9] offset:64
        global_store_dword v5, v88, s[8:9] offset:128
        global_store_dword v5, v120, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v25, s[8:9] offset:0
        global_store_dword v5, v57, s[8:9] offset:64
        global_store_dword v5, v89, s[8:9] offset:128
        global_store_dword v5, v121, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v26, s[8:9] offset:0
        global_store_dword v5, v58, s[8:9] offset:64
        global_store_dword v5, v90, s[8:9] offset:128
        global_store_dword v5, v122, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v27, s[8:9] offset:0
        global_store_dword v5, v59, s[8:9] offset:64
        global_store_dword v5, v91, s[8:9] offset:128
        global_store_dword v5, v123, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v28, s[8:9] offset:0
        global_store_dword v5, v60, s[8:9] offset:64
        global_store_dword v5, v92, s[8:9] offset:128
        global_store_dword v5, v124, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v29, s[8:9] offset:0
        global_store_dword v5, v61, s[8:9] offset:64
        global_store_dword v5, v93, s[8:9] offset:128
        global_store_dword v5, v125, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v30, s[8:9] offset:0
        global_store_dword v5, v62, s[8:9] offset:64
        global_store_dword v5, v94, s[8:9] offset:128
        global_store_dword v5, v126, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v31, s[8:9] offset:0
        global_store_dword v5, v63, s[8:9] offset:64
        global_store_dword v5, v95, s[8:9] offset:128
        global_store_dword v5, v127, s[8:9] offset:192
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
        global_store_dword v5, v96, s[8:9] offset:128
        global_store_dword v5, v128, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v33, s[8:9] offset:0
        global_store_dword v5, v65, s[8:9] offset:64
        global_store_dword v5, v97, s[8:9] offset:128
        global_store_dword v5, v129, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v34, s[8:9] offset:0
        global_store_dword v5, v66, s[8:9] offset:64
        global_store_dword v5, v98, s[8:9] offset:128
        global_store_dword v5, v130, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v35, s[8:9] offset:0
        global_store_dword v5, v67, s[8:9] offset:64
        global_store_dword v5, v99, s[8:9] offset:128
        global_store_dword v5, v131, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v36, s[8:9] offset:0
        global_store_dword v5, v68, s[8:9] offset:64
        global_store_dword v5, v100, s[8:9] offset:128
        global_store_dword v5, v132, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v37, s[8:9] offset:0
        global_store_dword v5, v69, s[8:9] offset:64
        global_store_dword v5, v101, s[8:9] offset:128
        global_store_dword v5, v133, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v38, s[8:9] offset:0
        global_store_dword v5, v70, s[8:9] offset:64
        global_store_dword v5, v102, s[8:9] offset:128
        global_store_dword v5, v134, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v39, s[8:9] offset:0
        global_store_dword v5, v71, s[8:9] offset:64
        global_store_dword v5, v103, s[8:9] offset:128
        global_store_dword v5, v135, s[8:9] offset:192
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
        global_store_dword v5, v104, s[8:9] offset:128
        global_store_dword v5, v136, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v41, s[8:9] offset:0
        global_store_dword v5, v73, s[8:9] offset:64
        global_store_dword v5, v105, s[8:9] offset:128
        global_store_dword v5, v137, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v42, s[8:9] offset:0
        global_store_dword v5, v74, s[8:9] offset:64
        global_store_dword v5, v106, s[8:9] offset:128
        global_store_dword v5, v138, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v43, s[8:9] offset:0
        global_store_dword v5, v75, s[8:9] offset:64
        global_store_dword v5, v107, s[8:9] offset:128
        global_store_dword v5, v139, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v44, s[8:9] offset:0
        global_store_dword v5, v76, s[8:9] offset:64
        global_store_dword v5, v108, s[8:9] offset:128
        global_store_dword v5, v140, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v45, s[8:9] offset:0
        global_store_dword v5, v77, s[8:9] offset:64
        global_store_dword v5, v109, s[8:9] offset:128
        global_store_dword v5, v141, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v46, s[8:9] offset:0
        global_store_dword v5, v78, s[8:9] offset:64
        global_store_dword v5, v110, s[8:9] offset:128
        global_store_dword v5, v142, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s17, v5
        v_cmpx_gt_u32 s49, v6
        global_store_dword v5, v47, s[8:9] offset:0
        global_store_dword v5, v79, s[8:9] offset:64
        global_store_dword v5, v111, s[8:9] offset:128
        global_store_dword v5, v143, s[8:9] offset:192
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
