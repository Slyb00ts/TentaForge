// =============================================================================
// File: nano_delta_gfx1201_v1.s
// Description: Nano GDP. One wave for eight values of a local head, eight lanes a value. The state rows stay in registers across the entire pass, and the rows ahead load while one is stepped.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_delta_gfx1201_v1.s
// =============================================================================

        .text
        // mixed, rates, the seat's entry, output, local heads, tokens, where the state begins in the record
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        v_and_b32 v1, 31, v0
        s_wait_kmcnt 0x0
        s_load_dwordx2 s[30:31], s[8:9], 0x0
        s_mov_b32 s32, s14
        s_lshl_b32 s14, ttmp9, 3
        s_lshr_b32 s15, s14, 6
        s_wait_kmcnt 0x0
        s_add_u32 s8, s30, s32
        s_addc_u32 s9, s31, 0
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Ldone
        s_cmp_ge_u32 s15, s12
        s_cbranch_scc1 .Ldone
        s_cmp_gt_u32 s12, 24
        s_cbranch_scc1 .Ldone
        // the wave's first value s14, its head s15; the lane's first value of its two v2
        // the lane's first words in a row of 128: v1
        v_lshrrev_b32 v2, 3, v1
        v_lshl_add_u32 v2, v2, 1, s14
        v_bfe_u32 v3, v1, 2, 1
        v_and_b32 v1, 3, v1
        v_lshlrev_b32 v1, 4, v1
        v_lshl_add_u32 v1, v3, 8, v1
        // offsets in a row: the state's, the query's and the keys', the values', the strengths', the answers'
        v_lshlrev_b32 v4, 9, v2
        v_add_u32 v4, v4, v1
        s_lshl_b32 s17, s15, 9
        v_add_u32 v5, s17, v1
        s_lshl_b32 s18, s12, 9
        v_lshlrev_b32 v16, 2, v2
        s_lshl_b32 s21, s12, 11
        v_add_u32 v9, s21, v16
        s_lshl_b32 s19, s12, 8
        s_lshl_b32 s16, s15, 2
        s_wait_alu 0xfffe
        v_mov_b32 v12, s16
        s_lshl_b32 s20, s12, 2
        v_add_u32 v6, s18, v5
        v_add_u32 v7, s18, v6
        v_add_u32 v8, s18, v7
        v_add_u32 v10, s19, v9
        v_add_u32 v11, s19, v10
        s_wait_alu 0xfffe
        v_add_u32 v13, s20, v12
        v_add_u32 v14, s20, v13
        v_add_u32 v15, s20, v14
        s_mul_i32 s22, s12, 2816
        s_lshl_b32 s23, s12, 4
        s_sub_u32 s26, s13, 1
        global_load_dwordx4 v[139:142], v4, s[8:9] offset:0
        global_load_dwordx4 v[20:23], v4, s[8:9] offset:64
        global_load_dwordx4 v[61:64], v4, s[8:9] offset:128
        global_load_dwordx4 v[24:27], v4, s[8:9] offset:192
        global_load_dwordx4 v[143:146], v4, s[8:9] offset:512
        global_load_dwordx4 v[98:101], v4, s[8:9] offset:576
        global_load_dwordx4 v[147:150], v4, s[8:9] offset:640
        global_load_dwordx4 v[102:105], v4, s[8:9] offset:704
        global_load_dword v194, v12, s[6:7]
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s28, 0, s23
        s_add_u32 s24, s6, s28
        s_addc_u32 s25, s7, 0
        global_load_dwordx4 v[106:109], v6, s[4:5] offset:0
        global_load_dwordx4 v[151:154], v6, s[4:5] offset:64
        global_load_dwordx4 v[28:31], v6, s[4:5] offset:128
        global_load_dwordx4 v[65:68], v6, s[4:5] offset:192
        global_load_dwordx2 v[202:203], v9, s[4:5]
        global_load_dword v198, v13, s[6:7]
        global_load_dwordx4 v[110:113], v7, s[4:5] offset:0
        global_load_dwordx4 v[155:158], v7, s[4:5] offset:64
        global_load_dwordx4 v[32:35], v7, s[4:5] offset:128
        global_load_dwordx4 v[69:72], v7, s[4:5] offset:192
        global_load_dwordx2 v[204:205], v10, s[4:5]
        global_load_dword v218, v14, s[6:7]
        global_load_dwordx4 v[114:117], v8, s[4:5] offset:0
        global_load_dwordx4 v[159:162], v8, s[4:5] offset:64
        global_load_dwordx4 v[36:39], v8, s[4:5] offset:128
        global_load_dwordx4 v[73:76], v8, s[4:5] offset:192
        global_load_dwordx2 v[206:207], v11, s[4:5]
        global_load_dword v219, v15, s[6:7]
        global_load_dwordx4 v[118:121], v5, s[4:5] offset:0
        global_load_dwordx4 v[163:166], v5, s[4:5] offset:64
        global_load_dwordx4 v[40:43], v5, s[4:5] offset:128
        global_load_dwordx4 v[77:80], v5, s[4:5] offset:192
        global_load_dword v222, v12, s[24:25]
        s_mov_b32 s6, s24
        s_mov_b32 s7, s25
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_sub_u32 s26, s26, s29
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s28, 0, s23
        s_add_u32 s24, s6, s28
        s_addc_u32 s25, s7, 0
        global_load_dwordx4 v[122:125], v6, s[4:5] offset:0
        global_load_dwordx4 v[167:170], v6, s[4:5] offset:64
        global_load_dwordx4 v[44:47], v6, s[4:5] offset:128
        global_load_dwordx4 v[81:84], v6, s[4:5] offset:192
        global_load_dwordx2 v[210:211], v9, s[4:5]
        global_load_dword v223, v13, s[6:7]
        global_load_dwordx4 v[126:129], v7, s[4:5] offset:0
        global_load_dwordx4 v[171:174], v7, s[4:5] offset:64
        global_load_dwordx4 v[48:51], v7, s[4:5] offset:128
        global_load_dwordx4 v[85:88], v7, s[4:5] offset:192
        global_load_dwordx2 v[212:213], v10, s[4:5]
        global_load_dword v226, v14, s[6:7]
        global_load_dwordx4 v[130:133], v8, s[4:5] offset:0
        global_load_dwordx4 v[175:178], v8, s[4:5] offset:64
        global_load_dwordx4 v[52:55], v8, s[4:5] offset:128
        global_load_dwordx4 v[89:92], v8, s[4:5] offset:192
        global_load_dwordx2 v[214:215], v11, s[4:5]
        global_load_dword v227, v15, s[6:7]
        global_load_dwordx4 v[134:137], v5, s[4:5] offset:0
        global_load_dwordx4 v[179:182], v5, s[4:5] offset:64
        global_load_dwordx4 v[56:59], v5, s[4:5] offset:128
        global_load_dwordx4 v[93:96], v5, s[4:5] offset:192
        global_load_dword v230, v12, s[24:25]
        s_mov_b32 s6, s24
        s_mov_b32 s7, s25
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_sub_u32 s26, s26, s29
        s_wait_loadcnt 0x2e
        v_mul_f32 v193, 0x3fb8aa3b, v194
        v_exp_f32 v193, v193
        v_mov_b32 v194, v193
        v_dual_mul_f32 v139, v193, v139 :: v_dual_mul_f32 v140, v194, v140
        v_dual_mul_f32 v141, v193, v141 :: v_dual_mul_f32 v142, v194, v142
        v_dual_mul_f32 v20, v193, v20 :: v_dual_mul_f32 v21, v194, v21
        v_dual_mul_f32 v22, v193, v22 :: v_dual_mul_f32 v23, v194, v23
        v_dual_mul_f32 v61, v193, v61 :: v_dual_mul_f32 v62, v194, v62
        v_dual_mul_f32 v63, v193, v63 :: v_dual_mul_f32 v64, v194, v64
        v_dual_mul_f32 v24, v193, v24 :: v_dual_mul_f32 v25, v194, v25
        v_dual_mul_f32 v26, v193, v26 :: v_dual_mul_f32 v27, v194, v27
        v_dual_mul_f32 v143, v193, v143 :: v_dual_mul_f32 v144, v194, v144
        v_dual_mul_f32 v145, v193, v145 :: v_dual_mul_f32 v146, v194, v146
        v_dual_mul_f32 v98, v193, v98 :: v_dual_mul_f32 v99, v194, v99
        v_dual_mul_f32 v100, v193, v100 :: v_dual_mul_f32 v101, v194, v101
        v_dual_mul_f32 v147, v193, v147 :: v_dual_mul_f32 v148, v194, v148
        v_dual_mul_f32 v149, v193, v149 :: v_dual_mul_f32 v150, v194, v150
        v_dual_mul_f32 v102, v193, v102 :: v_dual_mul_f32 v103, v194, v103
        v_dual_mul_f32 v104, v193, v104 :: v_dual_mul_f32 v105, v194, v105
        s_wait_loadcnt 0x28
        v_dual_mul_f32 v19, v139, v106 :: v_dual_mul_f32 v18, v20, v151
        v_dual_mul_f32 v17, v143, v106 :: v_dual_mul_f32 v60, v98, v151
        v_dual_mul_f32 v138, v61, v28 :: v_dual_mul_f32 v183, v24, v65
        v_dual_mul_f32 v187, v147, v28 :: v_dual_mul_f32 v184, v102, v65
        v_dual_fmac_f32 v19, v140, v107 :: v_dual_fmac_f32 v18, v21, v152
        v_dual_fmac_f32 v17, v144, v107 :: v_dual_fmac_f32 v60, v99, v152
        v_dual_fmac_f32 v138, v62, v29 :: v_dual_fmac_f32 v183, v25, v66
        v_dual_fmac_f32 v187, v148, v29 :: v_dual_fmac_f32 v184, v103, v66
        v_dual_fmac_f32 v19, v141, v108 :: v_dual_fmac_f32 v18, v22, v153
        v_dual_fmac_f32 v17, v145, v108 :: v_dual_fmac_f32 v60, v100, v153
        v_dual_fmac_f32 v138, v63, v30 :: v_dual_fmac_f32 v183, v26, v67
        v_dual_fmac_f32 v187, v149, v30 :: v_dual_fmac_f32 v184, v104, v67
        v_dual_fmac_f32 v19, v142, v109 :: v_dual_fmac_f32 v18, v23, v154
        v_dual_fmac_f32 v17, v146, v109 :: v_dual_fmac_f32 v60, v101, v154
        v_dual_fmac_f32 v138, v64, v31 :: v_dual_fmac_f32 v183, v27, v68
        v_dual_fmac_f32 v187, v150, v31 :: v_dual_fmac_f32 v184, v105, v68
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_dual_sub_f32 v196, v202, v19 :: v_dual_sub_f32 v197, v203, v60
        v_dual_mul_f32 v196, v198, v196 :: v_dual_mul_f32 v197, v197, v198
        v_dual_fmac_f32 v139, v196, v106 :: v_dual_fmac_f32 v144, v197, v107
        v_dual_fmac_f32 v140, v196, v107 :: v_dual_fmac_f32 v143, v197, v106
        v_dual_fmac_f32 v141, v196, v108 :: v_dual_fmac_f32 v146, v197, v109
        v_dual_fmac_f32 v142, v196, v109 :: v_dual_fmac_f32 v145, v197, v108
        v_dual_fmac_f32 v20, v196, v151 :: v_dual_fmac_f32 v99, v197, v152
        v_dual_fmac_f32 v21, v196, v152 :: v_dual_fmac_f32 v98, v197, v151
        v_dual_fmac_f32 v22, v196, v153 :: v_dual_fmac_f32 v101, v197, v154
        v_dual_fmac_f32 v23, v196, v154 :: v_dual_fmac_f32 v100, v197, v153
        v_dual_fmac_f32 v61, v196, v28 :: v_dual_fmac_f32 v148, v197, v29
        v_dual_fmac_f32 v62, v196, v29 :: v_dual_fmac_f32 v147, v197, v28
        v_dual_fmac_f32 v63, v196, v30 :: v_dual_fmac_f32 v150, v197, v31
        v_dual_fmac_f32 v64, v196, v31 :: v_dual_fmac_f32 v149, v197, v30
        v_dual_fmac_f32 v24, v196, v65 :: v_dual_fmac_f32 v103, v197, v66
        v_dual_fmac_f32 v25, v196, v66 :: v_dual_fmac_f32 v102, v197, v65
        v_dual_fmac_f32 v26, v196, v67 :: v_dual_fmac_f32 v105, v197, v68
        v_dual_fmac_f32 v27, v196, v68 :: v_dual_fmac_f32 v104, v197, v67
        s_wait_loadcnt 0x22
        v_dual_mul_f32 v19, v139, v110 :: v_dual_mul_f32 v18, v20, v155
        v_dual_mul_f32 v17, v143, v110 :: v_dual_mul_f32 v60, v98, v155
        v_dual_mul_f32 v138, v61, v32 :: v_dual_mul_f32 v183, v24, v69
        v_dual_mul_f32 v187, v147, v32 :: v_dual_mul_f32 v184, v102, v69
        v_dual_fmac_f32 v19, v140, v111 :: v_dual_fmac_f32 v18, v21, v156
        v_dual_fmac_f32 v17, v144, v111 :: v_dual_fmac_f32 v60, v99, v156
        v_dual_fmac_f32 v138, v62, v33 :: v_dual_fmac_f32 v183, v25, v70
        v_dual_fmac_f32 v187, v148, v33 :: v_dual_fmac_f32 v184, v103, v70
        v_dual_fmac_f32 v19, v141, v112 :: v_dual_fmac_f32 v18, v22, v157
        v_dual_fmac_f32 v17, v145, v112 :: v_dual_fmac_f32 v60, v100, v157
        v_dual_fmac_f32 v138, v63, v34 :: v_dual_fmac_f32 v183, v26, v71
        v_dual_fmac_f32 v187, v149, v34 :: v_dual_fmac_f32 v184, v104, v71
        v_dual_fmac_f32 v19, v142, v113 :: v_dual_fmac_f32 v18, v23, v158
        v_dual_fmac_f32 v17, v146, v113 :: v_dual_fmac_f32 v60, v101, v158
        v_dual_fmac_f32 v138, v64, v35 :: v_dual_fmac_f32 v183, v27, v72
        v_dual_fmac_f32 v187, v150, v35 :: v_dual_fmac_f32 v184, v105, v72
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_dual_sub_f32 v196, v204, v19 :: v_dual_sub_f32 v197, v205, v60
        v_dual_mul_f32 v196, v218, v196 :: v_dual_mul_f32 v197, v197, v218
        v_dual_fmac_f32 v139, v196, v110 :: v_dual_fmac_f32 v144, v197, v111
        v_dual_fmac_f32 v140, v196, v111 :: v_dual_fmac_f32 v143, v197, v110
        v_dual_fmac_f32 v141, v196, v112 :: v_dual_fmac_f32 v146, v197, v113
        v_dual_fmac_f32 v142, v196, v113 :: v_dual_fmac_f32 v145, v197, v112
        v_dual_fmac_f32 v20, v196, v155 :: v_dual_fmac_f32 v99, v197, v156
        v_dual_fmac_f32 v21, v196, v156 :: v_dual_fmac_f32 v98, v197, v155
        v_dual_fmac_f32 v22, v196, v157 :: v_dual_fmac_f32 v101, v197, v158
        v_dual_fmac_f32 v23, v196, v158 :: v_dual_fmac_f32 v100, v197, v157
        v_dual_fmac_f32 v61, v196, v32 :: v_dual_fmac_f32 v148, v197, v33
        v_dual_fmac_f32 v62, v196, v33 :: v_dual_fmac_f32 v147, v197, v32
        v_dual_fmac_f32 v63, v196, v34 :: v_dual_fmac_f32 v150, v197, v35
        v_dual_fmac_f32 v64, v196, v35 :: v_dual_fmac_f32 v149, v197, v34
        v_dual_fmac_f32 v24, v196, v69 :: v_dual_fmac_f32 v103, v197, v70
        v_dual_fmac_f32 v25, v196, v70 :: v_dual_fmac_f32 v102, v197, v69
        v_dual_fmac_f32 v26, v196, v71 :: v_dual_fmac_f32 v105, v197, v72
        v_dual_fmac_f32 v27, v196, v72 :: v_dual_fmac_f32 v104, v197, v71
        s_wait_loadcnt 0x17
        v_dual_mul_f32 v19, v139, v114 :: v_dual_mul_f32 v18, v20, v159
        v_dual_mul_f32 v17, v143, v114 :: v_dual_mul_f32 v60, v98, v159
        v_dual_mul_f32 v138, v61, v36 :: v_dual_mul_f32 v183, v24, v73
        v_dual_mul_f32 v187, v147, v36 :: v_dual_mul_f32 v184, v102, v73
        v_dual_fmac_f32 v19, v140, v115 :: v_dual_fmac_f32 v18, v21, v160
        v_dual_fmac_f32 v17, v144, v115 :: v_dual_fmac_f32 v60, v99, v160
        v_dual_fmac_f32 v138, v62, v37 :: v_dual_fmac_f32 v183, v25, v74
        v_dual_fmac_f32 v187, v148, v37 :: v_dual_fmac_f32 v184, v103, v74
        v_dual_fmac_f32 v19, v141, v116 :: v_dual_fmac_f32 v18, v22, v161
        v_dual_fmac_f32 v17, v145, v116 :: v_dual_fmac_f32 v60, v100, v161
        v_dual_fmac_f32 v138, v63, v38 :: v_dual_fmac_f32 v183, v26, v75
        v_dual_fmac_f32 v187, v149, v38 :: v_dual_fmac_f32 v184, v104, v75
        v_dual_fmac_f32 v19, v142, v117 :: v_dual_fmac_f32 v18, v23, v162
        v_dual_fmac_f32 v17, v146, v117 :: v_dual_fmac_f32 v60, v101, v162
        v_dual_fmac_f32 v138, v64, v39 :: v_dual_fmac_f32 v183, v27, v76
        v_dual_fmac_f32 v187, v150, v39 :: v_dual_fmac_f32 v184, v105, v76
        v_mul_f32 v193, 0x3fb8aa3b, v222
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_exp_f32 v193, v193
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32 v194, v193
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[106:109], v6, s[4:5] offset:0
        global_load_dwordx4 v[151:154], v6, s[4:5] offset:64
        global_load_dwordx4 v[28:31], v6, s[4:5] offset:128
        global_load_dwordx4 v[65:68], v6, s[4:5] offset:192
        global_load_dwordx2 v[202:203], v9, s[4:5]
        global_load_dword v198, v13, s[6:7]
        global_load_dwordx4 v[110:113], v7, s[4:5] offset:0
        global_load_dwordx4 v[155:158], v7, s[4:5] offset:64
        global_load_dwordx4 v[32:35], v7, s[4:5] offset:128
        global_load_dwordx4 v[69:72], v7, s[4:5] offset:192
        global_load_dwordx2 v[204:205], v10, s[4:5]
        global_load_dword v218, v14, s[6:7]
        v_dual_sub_f32 v196, v206, v19 :: v_dual_sub_f32 v197, v207, v60
        v_dual_mul_f32 v196, v219, v196 :: v_dual_mul_f32 v197, v197, v219
        v_dual_fmac_f32 v139, v196, v114 :: v_dual_fmac_f32 v144, v197, v115
        v_dual_fmac_f32 v140, v196, v115 :: v_dual_fmac_f32 v143, v197, v114
        v_dual_fmac_f32 v141, v196, v116 :: v_dual_fmac_f32 v146, v197, v117
        v_dual_fmac_f32 v142, v196, v117 :: v_dual_fmac_f32 v145, v197, v116
        v_dual_fmac_f32 v20, v196, v159 :: v_dual_fmac_f32 v99, v197, v160
        v_dual_fmac_f32 v21, v196, v160 :: v_dual_fmac_f32 v98, v197, v159
        v_dual_fmac_f32 v22, v196, v161 :: v_dual_fmac_f32 v101, v197, v162
        v_dual_fmac_f32 v23, v196, v162 :: v_dual_fmac_f32 v100, v197, v161
        v_dual_fmac_f32 v61, v196, v36 :: v_dual_fmac_f32 v148, v197, v37
        v_dual_fmac_f32 v62, v196, v37 :: v_dual_fmac_f32 v147, v197, v36
        v_dual_fmac_f32 v63, v196, v38 :: v_dual_fmac_f32 v150, v197, v39
        v_dual_fmac_f32 v64, v196, v39 :: v_dual_fmac_f32 v149, v197, v38
        v_dual_fmac_f32 v24, v196, v73 :: v_dual_fmac_f32 v103, v197, v74
        v_dual_fmac_f32 v25, v196, v74 :: v_dual_fmac_f32 v102, v197, v73
        v_dual_fmac_f32 v26, v196, v75 :: v_dual_fmac_f32 v105, v197, v76
        v_dual_fmac_f32 v27, v196, v76 :: v_dual_fmac_f32 v104, v197, v75
        v_dual_mul_f32 v191, v139, v118 :: v_dual_mul_f32 v186, v20, v163
        v_dual_mul_f32 v97, v143, v118 :: v_dual_mul_f32 v188, v98, v163
        v_dual_mul_f32 v190, v61, v40 :: v_dual_mul_f32 v195, v24, v77
        v_dual_mul_f32 v199, v147, v40 :: v_dual_mul_f32 v192, v102, v77
        v_dual_fmac_f32 v191, v140, v119 :: v_dual_fmac_f32 v186, v21, v164
        v_dual_fmac_f32 v97, v144, v119 :: v_dual_fmac_f32 v188, v99, v164
        v_dual_fmac_f32 v190, v62, v41 :: v_dual_fmac_f32 v195, v25, v78
        v_dual_fmac_f32 v199, v148, v41 :: v_dual_fmac_f32 v192, v103, v78
        v_dual_fmac_f32 v191, v141, v120 :: v_dual_fmac_f32 v186, v22, v165
        v_dual_fmac_f32 v97, v145, v120 :: v_dual_fmac_f32 v188, v100, v165
        v_dual_fmac_f32 v190, v63, v42 :: v_dual_fmac_f32 v195, v26, v79
        v_dual_fmac_f32 v199, v149, v42 :: v_dual_fmac_f32 v192, v104, v79
        v_dual_fmac_f32 v191, v142, v121 :: v_dual_fmac_f32 v186, v23, v166
        v_dual_fmac_f32 v97, v146, v121 :: v_dual_fmac_f32 v188, v101, v166
        v_dual_fmac_f32 v190, v64, v43 :: v_dual_fmac_f32 v195, v27, v80
        v_dual_fmac_f32 v199, v150, v43 :: v_dual_fmac_f32 v192, v105, v80
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
.Ltoken:
        v_dual_mul_f32 v139, v193, v139 :: v_dual_mul_f32 v140, v194, v140
        v_dual_mul_f32 v141, v193, v141 :: v_dual_mul_f32 v142, v194, v142
        v_dual_mul_f32 v20, v193, v20 :: v_dual_mul_f32 v21, v194, v21
        v_dual_mul_f32 v22, v193, v22 :: v_dual_mul_f32 v23, v194, v23
        v_dual_mul_f32 v61, v193, v61 :: v_dual_mul_f32 v62, v194, v62
        v_dual_mul_f32 v63, v193, v63 :: v_dual_mul_f32 v64, v194, v64
        v_dual_mul_f32 v24, v193, v24 :: v_dual_mul_f32 v25, v194, v25
        v_dual_mul_f32 v26, v193, v26 :: v_dual_mul_f32 v27, v194, v27
        v_dual_mul_f32 v143, v193, v143 :: v_dual_mul_f32 v144, v194, v144
        v_dual_mul_f32 v145, v193, v145 :: v_dual_mul_f32 v146, v194, v146
        v_dual_mul_f32 v98, v193, v98 :: v_dual_mul_f32 v99, v194, v99
        v_dual_mul_f32 v100, v193, v100 :: v_dual_mul_f32 v101, v194, v101
        v_dual_mul_f32 v147, v193, v147 :: v_dual_mul_f32 v148, v194, v148
        v_dual_mul_f32 v149, v193, v149 :: v_dual_mul_f32 v150, v194, v150
        v_dual_mul_f32 v102, v193, v102 :: v_dual_mul_f32 v103, v194, v103
        v_dual_mul_f32 v104, v193, v104 :: v_dual_mul_f32 v105, v194, v105
        s_wait_loadcnt 0x1d
        v_dual_mul_f32 v19, v139, v122 :: v_dual_mul_f32 v18, v20, v167
        v_dual_mul_f32 v17, v143, v122 :: v_dual_mul_f32 v60, v98, v167
        v_dual_mul_f32 v138, v61, v44 :: v_dual_mul_f32 v183, v24, v81
        v_dual_mul_f32 v187, v147, v44 :: v_dual_mul_f32 v184, v102, v81
        v_dual_fmac_f32 v19, v140, v123 :: v_dual_fmac_f32 v18, v21, v168
        v_dual_fmac_f32 v17, v144, v123 :: v_dual_fmac_f32 v60, v99, v168
        v_dual_fmac_f32 v138, v62, v45 :: v_dual_fmac_f32 v183, v25, v82
        v_dual_fmac_f32 v187, v148, v45 :: v_dual_fmac_f32 v184, v103, v82
        v_dual_fmac_f32 v19, v141, v124 :: v_dual_fmac_f32 v18, v22, v169
        v_dual_fmac_f32 v17, v145, v124 :: v_dual_fmac_f32 v60, v100, v169
        v_dual_fmac_f32 v138, v63, v46 :: v_dual_fmac_f32 v183, v26, v83
        v_dual_fmac_f32 v187, v149, v46 :: v_dual_fmac_f32 v184, v104, v83
        v_dual_fmac_f32 v19, v142, v125 :: v_dual_fmac_f32 v18, v23, v170
        v_dual_fmac_f32 v17, v146, v125 :: v_dual_fmac_f32 v60, v101, v170
        v_dual_fmac_f32 v138, v64, v47 :: v_dual_fmac_f32 v183, v27, v84
        v_dual_fmac_f32 v187, v150, v47 :: v_dual_fmac_f32 v184, v105, v84
        v_dual_add_f32 v191, v191, v190 :: v_dual_add_f32 v186, v186, v195
        v_dual_add_f32 v97, v97, v199 :: v_dual_add_f32 v188, v188, v192
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_dual_add_f32 v191, v191, v186 :: v_dual_add_f32 v188, v97, v188
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v191, v191, v191 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v191, v191, v191 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s28, 0, s23
        s_add_u32 s24, s6, s28
        s_addc_u32 s25, s7, 0
        global_load_dwordx4 v[114:117], v8, s[4:5] offset:0
        global_load_dwordx4 v[159:162], v8, s[4:5] offset:64
        global_load_dwordx4 v[36:39], v8, s[4:5] offset:128
        global_load_dwordx4 v[73:76], v8, s[4:5] offset:192
        global_load_dwordx2 v[206:207], v11, s[4:5]
        global_load_dword v219, v15, s[6:7]
        global_load_dwordx4 v[118:121], v5, s[4:5] offset:0
        global_load_dwordx4 v[163:166], v5, s[4:5] offset:64
        global_load_dwordx4 v[40:43], v5, s[4:5] offset:128
        global_load_dwordx4 v[77:80], v5, s[4:5] offset:192
        global_load_dword v222, v12, s[24:25]
        s_mov_b32 s6, s24
        s_mov_b32 s7, s25
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_sub_u32 s26, s26, s29
        v_dual_sub_f32 v196, v210, v19 :: v_dual_sub_f32 v197, v211, v60
        v_add_f32_dpp v191, v191, v191 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_dual_mul_f32 v196, v223, v196 :: v_dual_mul_f32 v197, v197, v223
        v_dual_mul_f32 v200, 0x3db504f3, v191 :: v_dual_mul_f32 v201, 0x3db504f3, v188
        v_dual_fmac_f32 v139, v196, v122 :: v_dual_fmac_f32 v144, v197, v123
        v_dual_fmac_f32 v140, v196, v123 :: v_dual_fmac_f32 v143, v197, v122
        v_dual_fmac_f32 v141, v196, v124 :: v_dual_fmac_f32 v146, v197, v125
        v_dual_fmac_f32 v142, v196, v125 :: v_dual_fmac_f32 v145, v197, v124
        v_dual_fmac_f32 v20, v196, v167 :: v_dual_fmac_f32 v99, v197, v168
        v_dual_fmac_f32 v21, v196, v168 :: v_dual_fmac_f32 v98, v197, v167
        v_dual_fmac_f32 v22, v196, v169 :: v_dual_fmac_f32 v101, v197, v170
        v_dual_fmac_f32 v23, v196, v170 :: v_dual_fmac_f32 v100, v197, v169
        v_dual_fmac_f32 v61, v196, v44 :: v_dual_fmac_f32 v148, v197, v45
        v_dual_fmac_f32 v62, v196, v45 :: v_dual_fmac_f32 v147, v197, v44
        v_dual_fmac_f32 v63, v196, v46 :: v_dual_fmac_f32 v150, v197, v47
        v_dual_fmac_f32 v64, v196, v47 :: v_dual_fmac_f32 v149, v197, v46
        v_dual_fmac_f32 v24, v196, v81 :: v_dual_fmac_f32 v103, v197, v82
        v_dual_fmac_f32 v25, v196, v82 :: v_dual_fmac_f32 v102, v197, v81
        v_dual_fmac_f32 v26, v196, v83 :: v_dual_fmac_f32 v105, v197, v84
        v_dual_fmac_f32 v27, v196, v84 :: v_dual_fmac_f32 v104, v197, v83
        s_wait_loadcnt 0x22
        v_dual_mul_f32 v19, v139, v126 :: v_dual_mul_f32 v18, v20, v171
        v_dual_mul_f32 v17, v143, v126 :: v_dual_mul_f32 v60, v98, v171
        v_dual_mul_f32 v138, v61, v48 :: v_dual_mul_f32 v183, v24, v85
        v_dual_mul_f32 v187, v147, v48 :: v_dual_mul_f32 v184, v102, v85
        v_dual_fmac_f32 v19, v140, v127 :: v_dual_fmac_f32 v18, v21, v172
        v_dual_fmac_f32 v17, v144, v127 :: v_dual_fmac_f32 v60, v99, v172
        v_dual_fmac_f32 v138, v62, v49 :: v_dual_fmac_f32 v183, v25, v86
        v_dual_fmac_f32 v187, v148, v49 :: v_dual_fmac_f32 v184, v103, v86
        v_dual_fmac_f32 v19, v141, v128 :: v_dual_fmac_f32 v18, v22, v173
        v_dual_fmac_f32 v17, v145, v128 :: v_dual_fmac_f32 v60, v100, v173
        v_dual_fmac_f32 v138, v63, v50 :: v_dual_fmac_f32 v183, v26, v87
        v_dual_fmac_f32 v187, v149, v50 :: v_dual_fmac_f32 v184, v104, v87
        v_dual_fmac_f32 v19, v142, v129 :: v_dual_fmac_f32 v18, v23, v174
        v_dual_fmac_f32 v17, v146, v129 :: v_dual_fmac_f32 v60, v101, v174
        v_dual_fmac_f32 v138, v64, v51 :: v_dual_fmac_f32 v183, v27, v88
        v_dual_fmac_f32 v187, v150, v51 :: v_dual_fmac_f32 v184, v105, v88
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_dual_sub_f32 v196, v212, v19 :: v_dual_sub_f32 v197, v213, v60
        v_dual_mul_f32 v196, v226, v196 :: v_dual_mul_f32 v197, v197, v226
        v_dual_fmac_f32 v139, v196, v126 :: v_dual_fmac_f32 v144, v197, v127
        v_dual_fmac_f32 v140, v196, v127 :: v_dual_fmac_f32 v143, v197, v126
        v_dual_fmac_f32 v141, v196, v128 :: v_dual_fmac_f32 v146, v197, v129
        v_dual_fmac_f32 v142, v196, v129 :: v_dual_fmac_f32 v145, v197, v128
        v_dual_fmac_f32 v20, v196, v171 :: v_dual_fmac_f32 v99, v197, v172
        v_dual_fmac_f32 v21, v196, v172 :: v_dual_fmac_f32 v98, v197, v171
        v_dual_fmac_f32 v22, v196, v173 :: v_dual_fmac_f32 v101, v197, v174
        v_dual_fmac_f32 v23, v196, v174 :: v_dual_fmac_f32 v100, v197, v173
        v_dual_fmac_f32 v61, v196, v48 :: v_dual_fmac_f32 v148, v197, v49
        v_dual_fmac_f32 v62, v196, v49 :: v_dual_fmac_f32 v147, v197, v48
        v_dual_fmac_f32 v63, v196, v50 :: v_dual_fmac_f32 v150, v197, v51
        v_dual_fmac_f32 v64, v196, v51 :: v_dual_fmac_f32 v149, v197, v50
        v_dual_fmac_f32 v24, v196, v85 :: v_dual_fmac_f32 v103, v197, v86
        v_dual_fmac_f32 v25, v196, v86 :: v_dual_fmac_f32 v102, v197, v85
        v_dual_fmac_f32 v26, v196, v87 :: v_dual_fmac_f32 v105, v197, v88
        v_dual_fmac_f32 v27, v196, v88 :: v_dual_fmac_f32 v104, v197, v87
        s_wait_loadcnt 0x17
        v_dual_mul_f32 v19, v139, v130 :: v_dual_mul_f32 v18, v20, v175
        v_dual_mul_f32 v17, v143, v130 :: v_dual_mul_f32 v60, v98, v175
        v_dual_mul_f32 v138, v61, v52 :: v_dual_mul_f32 v183, v24, v89
        v_dual_mul_f32 v187, v147, v52 :: v_dual_mul_f32 v184, v102, v89
        v_dual_fmac_f32 v19, v140, v131 :: v_dual_fmac_f32 v18, v21, v176
        v_dual_fmac_f32 v17, v144, v131 :: v_dual_fmac_f32 v60, v99, v176
        v_dual_fmac_f32 v138, v62, v53 :: v_dual_fmac_f32 v183, v25, v90
        v_dual_fmac_f32 v187, v148, v53 :: v_dual_fmac_f32 v184, v103, v90
        v_dual_fmac_f32 v19, v141, v132 :: v_dual_fmac_f32 v18, v22, v177
        v_dual_fmac_f32 v17, v145, v132 :: v_dual_fmac_f32 v60, v100, v177
        v_dual_fmac_f32 v138, v63, v54 :: v_dual_fmac_f32 v183, v26, v91
        v_dual_fmac_f32 v187, v149, v54 :: v_dual_fmac_f32 v184, v104, v91
        v_dual_fmac_f32 v19, v142, v133 :: v_dual_fmac_f32 v18, v23, v178
        v_dual_fmac_f32 v17, v146, v133 :: v_dual_fmac_f32 v60, v101, v178
        v_dual_fmac_f32 v138, v64, v55 :: v_dual_fmac_f32 v183, v27, v92
        v_dual_fmac_f32 v187, v150, v55 :: v_dual_fmac_f32 v184, v105, v92
        v_mul_f32 v193, 0x3fb8aa3b, v230
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_exp_f32 v193, v193
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32 v194, v193
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        global_store_dwordx2 v16, v[200:201], s[10:11]
        global_load_dwordx4 v[122:125], v6, s[4:5] offset:0
        global_load_dwordx4 v[167:170], v6, s[4:5] offset:64
        global_load_dwordx4 v[44:47], v6, s[4:5] offset:128
        global_load_dwordx4 v[81:84], v6, s[4:5] offset:192
        global_load_dwordx2 v[210:211], v9, s[4:5]
        global_load_dword v223, v13, s[6:7]
        global_load_dwordx4 v[126:129], v7, s[4:5] offset:0
        global_load_dwordx4 v[171:174], v7, s[4:5] offset:64
        global_load_dwordx4 v[48:51], v7, s[4:5] offset:128
        global_load_dwordx4 v[85:88], v7, s[4:5] offset:192
        global_load_dwordx2 v[212:213], v10, s[4:5]
        global_load_dword v226, v14, s[6:7]
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        v_dual_sub_f32 v196, v214, v19 :: v_dual_sub_f32 v197, v215, v60
        v_dual_mul_f32 v196, v227, v196 :: v_dual_mul_f32 v197, v197, v227
        v_dual_fmac_f32 v139, v196, v130 :: v_dual_fmac_f32 v144, v197, v131
        v_dual_fmac_f32 v140, v196, v131 :: v_dual_fmac_f32 v143, v197, v130
        v_dual_fmac_f32 v141, v196, v132 :: v_dual_fmac_f32 v146, v197, v133
        v_dual_fmac_f32 v142, v196, v133 :: v_dual_fmac_f32 v145, v197, v132
        v_dual_fmac_f32 v20, v196, v175 :: v_dual_fmac_f32 v99, v197, v176
        v_dual_fmac_f32 v21, v196, v176 :: v_dual_fmac_f32 v98, v197, v175
        v_dual_fmac_f32 v22, v196, v177 :: v_dual_fmac_f32 v101, v197, v178
        v_dual_fmac_f32 v23, v196, v178 :: v_dual_fmac_f32 v100, v197, v177
        v_dual_fmac_f32 v61, v196, v52 :: v_dual_fmac_f32 v148, v197, v53
        v_dual_fmac_f32 v62, v196, v53 :: v_dual_fmac_f32 v147, v197, v52
        v_dual_fmac_f32 v63, v196, v54 :: v_dual_fmac_f32 v150, v197, v55
        v_dual_fmac_f32 v64, v196, v55 :: v_dual_fmac_f32 v149, v197, v54
        v_dual_fmac_f32 v24, v196, v89 :: v_dual_fmac_f32 v103, v197, v90
        v_dual_fmac_f32 v25, v196, v90 :: v_dual_fmac_f32 v102, v197, v89
        v_dual_fmac_f32 v26, v196, v91 :: v_dual_fmac_f32 v105, v197, v92
        v_dual_fmac_f32 v27, v196, v92 :: v_dual_fmac_f32 v104, v197, v91
        v_dual_mul_f32 v191, v139, v134 :: v_dual_mul_f32 v186, v20, v179
        v_dual_mul_f32 v97, v143, v134 :: v_dual_mul_f32 v188, v98, v179
        v_dual_mul_f32 v190, v61, v56 :: v_dual_mul_f32 v195, v24, v93
        v_dual_mul_f32 v199, v147, v56 :: v_dual_mul_f32 v192, v102, v93
        v_dual_fmac_f32 v191, v140, v135 :: v_dual_fmac_f32 v186, v21, v180
        v_dual_fmac_f32 v97, v144, v135 :: v_dual_fmac_f32 v188, v99, v180
        v_dual_fmac_f32 v190, v62, v57 :: v_dual_fmac_f32 v195, v25, v94
        v_dual_fmac_f32 v199, v148, v57 :: v_dual_fmac_f32 v192, v103, v94
        v_dual_fmac_f32 v191, v141, v136 :: v_dual_fmac_f32 v186, v22, v181
        v_dual_fmac_f32 v97, v145, v136 :: v_dual_fmac_f32 v188, v100, v181
        v_dual_fmac_f32 v190, v63, v58 :: v_dual_fmac_f32 v195, v26, v95
        v_dual_fmac_f32 v199, v149, v58 :: v_dual_fmac_f32 v192, v104, v95
        v_dual_fmac_f32 v191, v142, v137 :: v_dual_fmac_f32 v186, v23, v182
        v_dual_fmac_f32 v97, v146, v137 :: v_dual_fmac_f32 v188, v101, v182
        v_dual_fmac_f32 v190, v64, v59 :: v_dual_fmac_f32 v195, v27, v96
        v_dual_fmac_f32 v199, v150, v59 :: v_dual_fmac_f32 v192, v105, v96
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        v_dual_mul_f32 v139, v193, v139 :: v_dual_mul_f32 v140, v194, v140
        v_dual_mul_f32 v141, v193, v141 :: v_dual_mul_f32 v142, v194, v142
        v_dual_mul_f32 v20, v193, v20 :: v_dual_mul_f32 v21, v194, v21
        v_dual_mul_f32 v22, v193, v22 :: v_dual_mul_f32 v23, v194, v23
        v_dual_mul_f32 v61, v193, v61 :: v_dual_mul_f32 v62, v194, v62
        v_dual_mul_f32 v63, v193, v63 :: v_dual_mul_f32 v64, v194, v64
        v_dual_mul_f32 v24, v193, v24 :: v_dual_mul_f32 v25, v194, v25
        v_dual_mul_f32 v26, v193, v26 :: v_dual_mul_f32 v27, v194, v27
        v_dual_mul_f32 v143, v193, v143 :: v_dual_mul_f32 v144, v194, v144
        v_dual_mul_f32 v145, v193, v145 :: v_dual_mul_f32 v146, v194, v146
        v_dual_mul_f32 v98, v193, v98 :: v_dual_mul_f32 v99, v194, v99
        v_dual_mul_f32 v100, v193, v100 :: v_dual_mul_f32 v101, v194, v101
        v_dual_mul_f32 v147, v193, v147 :: v_dual_mul_f32 v148, v194, v148
        v_dual_mul_f32 v149, v193, v149 :: v_dual_mul_f32 v150, v194, v150
        v_dual_mul_f32 v102, v193, v102 :: v_dual_mul_f32 v103, v194, v103
        v_dual_mul_f32 v104, v193, v104 :: v_dual_mul_f32 v105, v194, v105
        s_wait_loadcnt 0x1d
        v_dual_mul_f32 v19, v139, v106 :: v_dual_mul_f32 v18, v20, v151
        v_dual_mul_f32 v17, v143, v106 :: v_dual_mul_f32 v60, v98, v151
        v_dual_mul_f32 v138, v61, v28 :: v_dual_mul_f32 v183, v24, v65
        v_dual_mul_f32 v187, v147, v28 :: v_dual_mul_f32 v184, v102, v65
        v_dual_fmac_f32 v19, v140, v107 :: v_dual_fmac_f32 v18, v21, v152
        v_dual_fmac_f32 v17, v144, v107 :: v_dual_fmac_f32 v60, v99, v152
        v_dual_fmac_f32 v138, v62, v29 :: v_dual_fmac_f32 v183, v25, v66
        v_dual_fmac_f32 v187, v148, v29 :: v_dual_fmac_f32 v184, v103, v66
        v_dual_fmac_f32 v19, v141, v108 :: v_dual_fmac_f32 v18, v22, v153
        v_dual_fmac_f32 v17, v145, v108 :: v_dual_fmac_f32 v60, v100, v153
        v_dual_fmac_f32 v138, v63, v30 :: v_dual_fmac_f32 v183, v26, v67
        v_dual_fmac_f32 v187, v149, v30 :: v_dual_fmac_f32 v184, v104, v67
        v_dual_fmac_f32 v19, v142, v109 :: v_dual_fmac_f32 v18, v23, v154
        v_dual_fmac_f32 v17, v146, v109 :: v_dual_fmac_f32 v60, v101, v154
        v_dual_fmac_f32 v138, v64, v31 :: v_dual_fmac_f32 v183, v27, v68
        v_dual_fmac_f32 v187, v150, v31 :: v_dual_fmac_f32 v184, v105, v68
        v_dual_add_f32 v191, v191, v190 :: v_dual_add_f32 v186, v186, v195
        v_dual_add_f32 v97, v97, v199 :: v_dual_add_f32 v188, v188, v192
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_dual_add_f32 v191, v191, v186 :: v_dual_add_f32 v188, v97, v188
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v191, v191, v191 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v191, v191, v191 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s28, 0, s23
        s_add_u32 s24, s6, s28
        s_addc_u32 s25, s7, 0
        global_load_dwordx4 v[130:133], v8, s[4:5] offset:0
        global_load_dwordx4 v[175:178], v8, s[4:5] offset:64
        global_load_dwordx4 v[52:55], v8, s[4:5] offset:128
        global_load_dwordx4 v[89:92], v8, s[4:5] offset:192
        global_load_dwordx2 v[214:215], v11, s[4:5]
        global_load_dword v227, v15, s[6:7]
        global_load_dwordx4 v[134:137], v5, s[4:5] offset:0
        global_load_dwordx4 v[179:182], v5, s[4:5] offset:64
        global_load_dwordx4 v[56:59], v5, s[4:5] offset:128
        global_load_dwordx4 v[93:96], v5, s[4:5] offset:192
        global_load_dword v230, v12, s[24:25]
        s_mov_b32 s6, s24
        s_mov_b32 s7, s25
        s_cmp_eq_u32 s26, 0
        s_cselect_b32 s27, 0, s22
        s_cselect_b32 s29, 0, 1
        s_add_u32 s4, s4, s27
        s_addc_u32 s5, s5, 0
        s_sub_u32 s26, s26, s29
        v_dual_sub_f32 v196, v202, v19 :: v_dual_sub_f32 v197, v203, v60
        v_add_f32_dpp v191, v191, v191 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_dual_mul_f32 v196, v198, v196 :: v_dual_mul_f32 v197, v197, v198
        v_dual_mul_f32 v200, 0x3db504f3, v191 :: v_dual_mul_f32 v201, 0x3db504f3, v188
        v_dual_fmac_f32 v139, v196, v106 :: v_dual_fmac_f32 v144, v197, v107
        v_dual_fmac_f32 v140, v196, v107 :: v_dual_fmac_f32 v143, v197, v106
        v_dual_fmac_f32 v141, v196, v108 :: v_dual_fmac_f32 v146, v197, v109
        v_dual_fmac_f32 v142, v196, v109 :: v_dual_fmac_f32 v145, v197, v108
        v_dual_fmac_f32 v20, v196, v151 :: v_dual_fmac_f32 v99, v197, v152
        v_dual_fmac_f32 v21, v196, v152 :: v_dual_fmac_f32 v98, v197, v151
        v_dual_fmac_f32 v22, v196, v153 :: v_dual_fmac_f32 v101, v197, v154
        v_dual_fmac_f32 v23, v196, v154 :: v_dual_fmac_f32 v100, v197, v153
        v_dual_fmac_f32 v61, v196, v28 :: v_dual_fmac_f32 v148, v197, v29
        v_dual_fmac_f32 v62, v196, v29 :: v_dual_fmac_f32 v147, v197, v28
        v_dual_fmac_f32 v63, v196, v30 :: v_dual_fmac_f32 v150, v197, v31
        v_dual_fmac_f32 v64, v196, v31 :: v_dual_fmac_f32 v149, v197, v30
        v_dual_fmac_f32 v24, v196, v65 :: v_dual_fmac_f32 v103, v197, v66
        v_dual_fmac_f32 v25, v196, v66 :: v_dual_fmac_f32 v102, v197, v65
        v_dual_fmac_f32 v26, v196, v67 :: v_dual_fmac_f32 v105, v197, v68
        v_dual_fmac_f32 v27, v196, v68 :: v_dual_fmac_f32 v104, v197, v67
        s_wait_loadcnt 0x22
        v_dual_mul_f32 v19, v139, v110 :: v_dual_mul_f32 v18, v20, v155
        v_dual_mul_f32 v17, v143, v110 :: v_dual_mul_f32 v60, v98, v155
        v_dual_mul_f32 v138, v61, v32 :: v_dual_mul_f32 v183, v24, v69
        v_dual_mul_f32 v187, v147, v32 :: v_dual_mul_f32 v184, v102, v69
        v_dual_fmac_f32 v19, v140, v111 :: v_dual_fmac_f32 v18, v21, v156
        v_dual_fmac_f32 v17, v144, v111 :: v_dual_fmac_f32 v60, v99, v156
        v_dual_fmac_f32 v138, v62, v33 :: v_dual_fmac_f32 v183, v25, v70
        v_dual_fmac_f32 v187, v148, v33 :: v_dual_fmac_f32 v184, v103, v70
        v_dual_fmac_f32 v19, v141, v112 :: v_dual_fmac_f32 v18, v22, v157
        v_dual_fmac_f32 v17, v145, v112 :: v_dual_fmac_f32 v60, v100, v157
        v_dual_fmac_f32 v138, v63, v34 :: v_dual_fmac_f32 v183, v26, v71
        v_dual_fmac_f32 v187, v149, v34 :: v_dual_fmac_f32 v184, v104, v71
        v_dual_fmac_f32 v19, v142, v113 :: v_dual_fmac_f32 v18, v23, v158
        v_dual_fmac_f32 v17, v146, v113 :: v_dual_fmac_f32 v60, v101, v158
        v_dual_fmac_f32 v138, v64, v35 :: v_dual_fmac_f32 v183, v27, v72
        v_dual_fmac_f32 v187, v150, v35 :: v_dual_fmac_f32 v184, v105, v72
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_dual_sub_f32 v196, v204, v19 :: v_dual_sub_f32 v197, v205, v60
        v_dual_mul_f32 v196, v218, v196 :: v_dual_mul_f32 v197, v197, v218
        v_dual_fmac_f32 v139, v196, v110 :: v_dual_fmac_f32 v144, v197, v111
        v_dual_fmac_f32 v140, v196, v111 :: v_dual_fmac_f32 v143, v197, v110
        v_dual_fmac_f32 v141, v196, v112 :: v_dual_fmac_f32 v146, v197, v113
        v_dual_fmac_f32 v142, v196, v113 :: v_dual_fmac_f32 v145, v197, v112
        v_dual_fmac_f32 v20, v196, v155 :: v_dual_fmac_f32 v99, v197, v156
        v_dual_fmac_f32 v21, v196, v156 :: v_dual_fmac_f32 v98, v197, v155
        v_dual_fmac_f32 v22, v196, v157 :: v_dual_fmac_f32 v101, v197, v158
        v_dual_fmac_f32 v23, v196, v158 :: v_dual_fmac_f32 v100, v197, v157
        v_dual_fmac_f32 v61, v196, v32 :: v_dual_fmac_f32 v148, v197, v33
        v_dual_fmac_f32 v62, v196, v33 :: v_dual_fmac_f32 v147, v197, v32
        v_dual_fmac_f32 v63, v196, v34 :: v_dual_fmac_f32 v150, v197, v35
        v_dual_fmac_f32 v64, v196, v35 :: v_dual_fmac_f32 v149, v197, v34
        v_dual_fmac_f32 v24, v196, v69 :: v_dual_fmac_f32 v103, v197, v70
        v_dual_fmac_f32 v25, v196, v70 :: v_dual_fmac_f32 v102, v197, v69
        v_dual_fmac_f32 v26, v196, v71 :: v_dual_fmac_f32 v105, v197, v72
        v_dual_fmac_f32 v27, v196, v72 :: v_dual_fmac_f32 v104, v197, v71
        s_wait_loadcnt 0x17
        v_dual_mul_f32 v19, v139, v114 :: v_dual_mul_f32 v18, v20, v159
        v_dual_mul_f32 v17, v143, v114 :: v_dual_mul_f32 v60, v98, v159
        v_dual_mul_f32 v138, v61, v36 :: v_dual_mul_f32 v183, v24, v73
        v_dual_mul_f32 v187, v147, v36 :: v_dual_mul_f32 v184, v102, v73
        v_dual_fmac_f32 v19, v140, v115 :: v_dual_fmac_f32 v18, v21, v160
        v_dual_fmac_f32 v17, v144, v115 :: v_dual_fmac_f32 v60, v99, v160
        v_dual_fmac_f32 v138, v62, v37 :: v_dual_fmac_f32 v183, v25, v74
        v_dual_fmac_f32 v187, v148, v37 :: v_dual_fmac_f32 v184, v103, v74
        v_dual_fmac_f32 v19, v141, v116 :: v_dual_fmac_f32 v18, v22, v161
        v_dual_fmac_f32 v17, v145, v116 :: v_dual_fmac_f32 v60, v100, v161
        v_dual_fmac_f32 v138, v63, v38 :: v_dual_fmac_f32 v183, v26, v75
        v_dual_fmac_f32 v187, v149, v38 :: v_dual_fmac_f32 v184, v104, v75
        v_dual_fmac_f32 v19, v142, v117 :: v_dual_fmac_f32 v18, v23, v162
        v_dual_fmac_f32 v17, v146, v117 :: v_dual_fmac_f32 v60, v101, v162
        v_dual_fmac_f32 v138, v64, v39 :: v_dual_fmac_f32 v183, v27, v76
        v_dual_fmac_f32 v187, v150, v39 :: v_dual_fmac_f32 v184, v105, v76
        v_mul_f32 v193, 0x3fb8aa3b, v222
        v_dual_add_f32 v19, v19, v138 :: v_dual_add_f32 v18, v18, v183
        v_dual_add_f32 v17, v17, v187 :: v_dual_add_f32 v60, v60, v184
        v_exp_f32 v193, v193
        v_dual_add_f32 v19, v19, v18 :: v_dual_add_f32 v60, v17, v60
        v_add_f32_dpp v19, v19, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_mov_b32 v194, v193
        v_add_f32_dpp v19, v19, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v19, v19, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v60, v60, v60 row_xmask:4 row_mask:0xf bank_mask:0xf
        global_store_dwordx2 v16, v[200:201], s[10:11]
        global_load_dwordx4 v[106:109], v6, s[4:5] offset:0
        global_load_dwordx4 v[151:154], v6, s[4:5] offset:64
        global_load_dwordx4 v[28:31], v6, s[4:5] offset:128
        global_load_dwordx4 v[65:68], v6, s[4:5] offset:192
        global_load_dwordx2 v[202:203], v9, s[4:5]
        global_load_dword v198, v13, s[6:7]
        global_load_dwordx4 v[110:113], v7, s[4:5] offset:0
        global_load_dwordx4 v[155:158], v7, s[4:5] offset:64
        global_load_dwordx4 v[32:35], v7, s[4:5] offset:128
        global_load_dwordx4 v[69:72], v7, s[4:5] offset:192
        global_load_dwordx2 v[204:205], v10, s[4:5]
        global_load_dword v218, v14, s[6:7]
        s_add_u32 s10, s10, s19
        s_addc_u32 s11, s11, 0
        v_dual_sub_f32 v196, v206, v19 :: v_dual_sub_f32 v197, v207, v60
        v_dual_mul_f32 v196, v219, v196 :: v_dual_mul_f32 v197, v197, v219
        v_dual_fmac_f32 v139, v196, v114 :: v_dual_fmac_f32 v144, v197, v115
        v_dual_fmac_f32 v140, v196, v115 :: v_dual_fmac_f32 v143, v197, v114
        v_dual_fmac_f32 v141, v196, v116 :: v_dual_fmac_f32 v146, v197, v117
        v_dual_fmac_f32 v142, v196, v117 :: v_dual_fmac_f32 v145, v197, v116
        v_dual_fmac_f32 v20, v196, v159 :: v_dual_fmac_f32 v99, v197, v160
        v_dual_fmac_f32 v21, v196, v160 :: v_dual_fmac_f32 v98, v197, v159
        v_dual_fmac_f32 v22, v196, v161 :: v_dual_fmac_f32 v101, v197, v162
        v_dual_fmac_f32 v23, v196, v162 :: v_dual_fmac_f32 v100, v197, v161
        v_dual_fmac_f32 v61, v196, v36 :: v_dual_fmac_f32 v148, v197, v37
        v_dual_fmac_f32 v62, v196, v37 :: v_dual_fmac_f32 v147, v197, v36
        v_dual_fmac_f32 v63, v196, v38 :: v_dual_fmac_f32 v150, v197, v39
        v_dual_fmac_f32 v64, v196, v39 :: v_dual_fmac_f32 v149, v197, v38
        v_dual_fmac_f32 v24, v196, v73 :: v_dual_fmac_f32 v103, v197, v74
        v_dual_fmac_f32 v25, v196, v74 :: v_dual_fmac_f32 v102, v197, v73
        v_dual_fmac_f32 v26, v196, v75 :: v_dual_fmac_f32 v105, v197, v76
        v_dual_fmac_f32 v27, v196, v76 :: v_dual_fmac_f32 v104, v197, v75
        v_dual_mul_f32 v191, v139, v118 :: v_dual_mul_f32 v186, v20, v163
        v_dual_mul_f32 v97, v143, v118 :: v_dual_mul_f32 v188, v98, v163
        v_dual_mul_f32 v190, v61, v40 :: v_dual_mul_f32 v195, v24, v77
        v_dual_mul_f32 v199, v147, v40 :: v_dual_mul_f32 v192, v102, v77
        v_dual_fmac_f32 v191, v140, v119 :: v_dual_fmac_f32 v186, v21, v164
        v_dual_fmac_f32 v97, v144, v119 :: v_dual_fmac_f32 v188, v99, v164
        v_dual_fmac_f32 v190, v62, v41 :: v_dual_fmac_f32 v195, v25, v78
        v_dual_fmac_f32 v199, v148, v41 :: v_dual_fmac_f32 v192, v103, v78
        v_dual_fmac_f32 v191, v141, v120 :: v_dual_fmac_f32 v186, v22, v165
        v_dual_fmac_f32 v97, v145, v120 :: v_dual_fmac_f32 v188, v100, v165
        v_dual_fmac_f32 v190, v63, v42 :: v_dual_fmac_f32 v195, v26, v79
        v_dual_fmac_f32 v199, v149, v42 :: v_dual_fmac_f32 v192, v104, v79
        v_dual_fmac_f32 v191, v142, v121 :: v_dual_fmac_f32 v186, v23, v166
        v_dual_fmac_f32 v97, v146, v121 :: v_dual_fmac_f32 v188, v101, v166
        v_dual_fmac_f32 v190, v64, v43 :: v_dual_fmac_f32 v195, v27, v80
        v_dual_fmac_f32 v199, v150, v43 :: v_dual_fmac_f32 v192, v105, v80
        s_sub_u32 s13, s13, 1
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lstepped
        s_branch .Ltoken
.Lstepped:
        v_dual_add_f32 v191, v191, v190 :: v_dual_add_f32 v186, v186, v195
        v_dual_add_f32 v97, v97, v199 :: v_dual_add_f32 v188, v188, v192
        v_dual_add_f32 v191, v191, v186 :: v_dual_add_f32 v188, v97, v188
        v_add_f32_dpp v191, v191, v191 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v191, v191, v191 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v191, v191, v191 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v188, v188, v188 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_dual_mul_f32 v200, 0x3db504f3, v191 :: v_dual_mul_f32 v201, 0x3db504f3, v188
        global_store_dwordx2 v16, v[200:201], s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_store_dwordx4 v4, v[139:142], s[8:9] offset:0
        global_store_dwordx4 v4, v[20:23], s[8:9] offset:64
        global_store_dwordx4 v4, v[61:64], s[8:9] offset:128
        global_store_dwordx4 v4, v[24:27], s[8:9] offset:192
        global_store_dwordx4 v4, v[143:146], s[8:9] offset:512
        global_store_dwordx4 v4, v[98:101], s[8:9] offset:576
        global_store_dwordx4 v4, v[147:150], s[8:9] offset:640
        global_store_dwordx4 v4, v[102:105], s[8:9] offset:704
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
