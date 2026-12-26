// =============================================================================
// File: nano_bf16_product_gfx1201_v1.s
// Description: F32 or BF16 matrix rows by FP32 token rows on the BF16 matrix unit, stored as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_bf16_product_gfx1201_v1.s
// =============================================================================

        .text
        // weights, token rows, output, columns (whole thirty-twos), GGUF type
        // token rows, matrix rows, bytes between token rows, bytes between output rows
        // workgroups of one tile of sixteen token rows, 2^32 over them rounded up
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_mov_b32 s60, 0x07060302
        s_mov_b32 s61, 0x8000
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s18, ttmp9, s17
        s_cmp_eq_u32 s16, 1
        s_cselect_b32 s18, ttmp9, s18
        s_mul_i32 s19, s18, s16
        s_sub_u32 s19, ttmp9, s19
        s_lshl_b32 s18, s18, 4
        s_sub_u32 s20, s12, s18
        s_lshl_b32 s19, s19, 7
        s_sub_u32 s21, s13, s19
        // s18 the first token row and s20 how many follow, s19 the first matrix row and s21 how many follow
        s_lshl_b32 s25, s10, 2
        s_lshl_b32 s26, s10, 1
        s_cmp_eq_u32 s11, 0
        s_cselect_b32 s26, s25, s26
        s_cselect_b32 s28, 5, 4
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        s_sub_u32 s22, s20, 1
        v_min_u32 v3, s22, v1
        v_mul_u32_u24 v3, s14, v3
        v_lshl_add_u32 v3, v2, 5, v3
        s_mul_i32 s22, s18, s14
        s_mul_hi_u32 s23, s18, s14
        s_wait_alu 0xfffe
        s_add_u32 s6, s6, s22
        s_addc_u32 s7, s7, s23
        s_mul_i32 s22, s18, s15
        s_mul_hi_u32 s23, s18, s15
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, s22
        s_addc_u32 s9, s9, s23
        s_lshl_b32 s22, s19, 2
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, s22
        s_addc_u32 s9, s9, 0
        v_mul_u32_u24 v4, s26, v1
        v_lshlrev_b32 v5, s28, v2
        v_add_nc_u32 v4, v4, v5
        s_mul_i32 s22, s19, s26
        s_mul_hi_u32 s23, s19, s26
        s_wait_alu 0xfffe
        s_add_u32 s32, s4, s22
        s_addc_u32 s33, s5, s23
        s_lshl_b32 s22, s26, 4
        s_lshr_b32 s24, s10, 5
        s_wait_alu 0xfffe
        s_add_u32 s34, s32, s22
        s_addc_u32 s35, s33, 0
        s_add_u32 s36, s34, s22
        s_addc_u32 s37, s35, 0
        s_add_u32 s38, s36, s22
        s_addc_u32 s39, s37, 0
        s_add_u32 s40, s38, s22
        s_addc_u32 s41, s39, 0
        s_add_u32 s42, s40, s22
        s_addc_u32 s43, s41, 0
        s_add_u32 s44, s42, s22
        s_addc_u32 s45, s43, 0
        s_add_u32 s46, s44, s22
        s_addc_u32 s47, s45, 0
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
        s_cmp_eq_u32 s11, 0
        s_cbranch_scc0 .Lhalf
        global_load_dwordx4 v[80:83], v3, s[6:7] offset:0
        global_load_dwordx4 v[84:87], v3, s[6:7] offset:16
        global_load_dwordx4 v[96:99], v4, s[32:33] offset:0
        global_load_dwordx4 v[100:103], v4, s[32:33] offset:16
        global_load_dwordx4 v[104:107], v4, s[34:35] offset:0
        global_load_dwordx4 v[108:111], v4, s[34:35] offset:16
        global_load_dwordx4 v[112:115], v4, s[36:37] offset:0
        global_load_dwordx4 v[116:119], v4, s[36:37] offset:16
        global_load_dwordx4 v[120:123], v4, s[38:39] offset:0
        global_load_dwordx4 v[124:127], v4, s[38:39] offset:16
        global_load_dwordx4 v[128:131], v4, s[40:41] offset:0
        global_load_dwordx4 v[132:135], v4, s[40:41] offset:16
        global_load_dwordx4 v[136:139], v4, s[42:43] offset:0
        global_load_dwordx4 v[140:143], v4, s[42:43] offset:16
        global_load_dwordx4 v[144:147], v4, s[44:45] offset:0
        global_load_dwordx4 v[148:151], v4, s[44:45] offset:16
        global_load_dwordx4 v[152:155], v4, s[46:47] offset:0
        global_load_dwordx4 v[156:159], v4, s[46:47] offset:16
        global_load_dwordx4 v[88:91], v3, s[6:7] offset:64
        global_load_dwordx4 v[92:95], v3, s[6:7] offset:80
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:64
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:80
        global_load_dwordx4 v[168:171], v4, s[34:35] offset:64
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:80
        global_load_dwordx4 v[176:179], v4, s[36:37] offset:64
        global_load_dwordx4 v[180:183], v4, s[36:37] offset:80
        global_load_dwordx4 v[184:187], v4, s[38:39] offset:64
        global_load_dwordx4 v[188:191], v4, s[38:39] offset:80
        global_load_dwordx4 v[192:195], v4, s[40:41] offset:64
        global_load_dwordx4 v[196:199], v4, s[40:41] offset:80
        global_load_dwordx4 v[200:203], v4, s[42:43] offset:64
        global_load_dwordx4 v[204:207], v4, s[42:43] offset:80
        global_load_dwordx4 v[208:211], v4, s[44:45] offset:64
        global_load_dwordx4 v[212:215], v4, s[44:45] offset:80
        global_load_dwordx4 v[216:219], v4, s[46:47] offset:64
        global_load_dwordx4 v[220:223], v4, s[46:47] offset:80
        s_sub_u32 s27, 128, s25
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 128
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s27, v3
        s_sub_u32 s27, 128, s26
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 128
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s27, v4
.Lturn_wide:
        s_wait_loadcnt 0x12
        v_add_nc_u32 v80, s61, v80
        v_add_nc_u32 v81, s61, v81
        v_add_nc_u32 v82, s61, v82
        v_add_nc_u32 v83, s61, v83
        v_add_nc_u32 v84, s61, v84
        v_add_nc_u32 v85, s61, v85
        v_add_nc_u32 v86, s61, v86
        v_add_nc_u32 v87, s61, v87
        v_perm_b32 v80, v81, v80, s60
        v_perm_b32 v81, v83, v82, s60
        v_perm_b32 v82, v85, v84, s60
        v_perm_b32 v83, v87, v86, s60
        v_add_nc_u32 v96, s61, v96
        v_add_nc_u32 v97, s61, v97
        v_add_nc_u32 v98, s61, v98
        v_add_nc_u32 v99, s61, v99
        v_add_nc_u32 v100, s61, v100
        v_add_nc_u32 v101, s61, v101
        v_add_nc_u32 v102, s61, v102
        v_add_nc_u32 v103, s61, v103
        v_perm_b32 v96, v97, v96, s60
        v_perm_b32 v97, v99, v98, s60
        v_perm_b32 v98, v101, v100, s60
        v_perm_b32 v99, v103, v102, s60
        v_add_nc_u32 v104, s61, v104
        v_add_nc_u32 v105, s61, v105
        v_add_nc_u32 v106, s61, v106
        v_add_nc_u32 v107, s61, v107
        v_add_nc_u32 v108, s61, v108
        v_add_nc_u32 v109, s61, v109
        v_add_nc_u32 v110, s61, v110
        v_add_nc_u32 v111, s61, v111
        v_perm_b32 v104, v105, v104, s60
        v_perm_b32 v105, v107, v106, s60
        v_perm_b32 v106, v109, v108, s60
        v_perm_b32 v107, v111, v110, s60
        v_add_nc_u32 v112, s61, v112
        v_add_nc_u32 v113, s61, v113
        v_add_nc_u32 v114, s61, v114
        v_add_nc_u32 v115, s61, v115
        v_add_nc_u32 v116, s61, v116
        v_add_nc_u32 v117, s61, v117
        v_add_nc_u32 v118, s61, v118
        v_add_nc_u32 v119, s61, v119
        v_perm_b32 v112, v113, v112, s60
        v_perm_b32 v113, v115, v114, s60
        v_perm_b32 v114, v117, v116, s60
        v_perm_b32 v115, v119, v118, s60
        v_add_nc_u32 v120, s61, v120
        v_add_nc_u32 v121, s61, v121
        v_add_nc_u32 v122, s61, v122
        v_add_nc_u32 v123, s61, v123
        v_add_nc_u32 v124, s61, v124
        v_add_nc_u32 v125, s61, v125
        v_add_nc_u32 v126, s61, v126
        v_add_nc_u32 v127, s61, v127
        v_perm_b32 v120, v121, v120, s60
        v_perm_b32 v121, v123, v122, s60
        v_perm_b32 v122, v125, v124, s60
        v_perm_b32 v123, v127, v126, s60
        v_add_nc_u32 v128, s61, v128
        v_add_nc_u32 v129, s61, v129
        v_add_nc_u32 v130, s61, v130
        v_add_nc_u32 v131, s61, v131
        v_add_nc_u32 v132, s61, v132
        v_add_nc_u32 v133, s61, v133
        v_add_nc_u32 v134, s61, v134
        v_add_nc_u32 v135, s61, v135
        v_perm_b32 v128, v129, v128, s60
        v_perm_b32 v129, v131, v130, s60
        v_perm_b32 v130, v133, v132, s60
        v_perm_b32 v131, v135, v134, s60
        v_add_nc_u32 v136, s61, v136
        v_add_nc_u32 v137, s61, v137
        v_add_nc_u32 v138, s61, v138
        v_add_nc_u32 v139, s61, v139
        v_add_nc_u32 v140, s61, v140
        v_add_nc_u32 v141, s61, v141
        v_add_nc_u32 v142, s61, v142
        v_add_nc_u32 v143, s61, v143
        v_perm_b32 v136, v137, v136, s60
        v_perm_b32 v137, v139, v138, s60
        v_perm_b32 v138, v141, v140, s60
        v_perm_b32 v139, v143, v142, s60
        v_add_nc_u32 v144, s61, v144
        v_add_nc_u32 v145, s61, v145
        v_add_nc_u32 v146, s61, v146
        v_add_nc_u32 v147, s61, v147
        v_add_nc_u32 v148, s61, v148
        v_add_nc_u32 v149, s61, v149
        v_add_nc_u32 v150, s61, v150
        v_add_nc_u32 v151, s61, v151
        v_perm_b32 v144, v145, v144, s60
        v_perm_b32 v145, v147, v146, s60
        v_perm_b32 v146, v149, v148, s60
        v_perm_b32 v147, v151, v150, s60
        v_add_nc_u32 v152, s61, v152
        v_add_nc_u32 v153, s61, v153
        v_add_nc_u32 v154, s61, v154
        v_add_nc_u32 v155, s61, v155
        v_add_nc_u32 v156, s61, v156
        v_add_nc_u32 v157, s61, v157
        v_add_nc_u32 v158, s61, v158
        v_add_nc_u32 v159, s61, v159
        v_perm_b32 v152, v153, v152, s60
        v_perm_b32 v153, v155, v154, s60
        v_perm_b32 v154, v157, v156, s60
        v_perm_b32 v155, v159, v158, s60
        v_wmma_f32_16x16x16_bf16 v[16:23], v[80:83], v[96:99], v[16:23]
        v_wmma_f32_16x16x16_bf16 v[24:31], v[80:83], v[104:107], v[24:31]
        v_wmma_f32_16x16x16_bf16 v[32:39], v[80:83], v[112:115], v[32:39]
        v_wmma_f32_16x16x16_bf16 v[40:47], v[80:83], v[120:123], v[40:47]
        v_wmma_f32_16x16x16_bf16 v[48:55], v[80:83], v[128:131], v[48:55]
        v_wmma_f32_16x16x16_bf16 v[56:63], v[80:83], v[136:139], v[56:63]
        v_wmma_f32_16x16x16_bf16 v[64:71], v[80:83], v[144:147], v[64:71]
        v_wmma_f32_16x16x16_bf16 v[72:79], v[80:83], v[152:155], v[72:79]
        global_load_dwordx4 v[80:83], v3, s[6:7] offset:0
        global_load_dwordx4 v[84:87], v3, s[6:7] offset:16
        global_load_dwordx4 v[96:99], v4, s[32:33] offset:0
        global_load_dwordx4 v[100:103], v4, s[32:33] offset:16
        global_load_dwordx4 v[104:107], v4, s[34:35] offset:0
        global_load_dwordx4 v[108:111], v4, s[34:35] offset:16
        global_load_dwordx4 v[112:115], v4, s[36:37] offset:0
        global_load_dwordx4 v[116:119], v4, s[36:37] offset:16
        global_load_dwordx4 v[120:123], v4, s[38:39] offset:0
        global_load_dwordx4 v[124:127], v4, s[38:39] offset:16
        global_load_dwordx4 v[128:131], v4, s[40:41] offset:0
        global_load_dwordx4 v[132:135], v4, s[40:41] offset:16
        global_load_dwordx4 v[136:139], v4, s[42:43] offset:0
        global_load_dwordx4 v[140:143], v4, s[42:43] offset:16
        global_load_dwordx4 v[144:147], v4, s[44:45] offset:0
        global_load_dwordx4 v[148:151], v4, s[44:45] offset:16
        global_load_dwordx4 v[152:155], v4, s[46:47] offset:0
        global_load_dwordx4 v[156:159], v4, s[46:47] offset:16
        s_wait_loadcnt 0x12
        v_add_nc_u32 v88, s61, v88
        v_add_nc_u32 v89, s61, v89
        v_add_nc_u32 v90, s61, v90
        v_add_nc_u32 v91, s61, v91
        v_add_nc_u32 v92, s61, v92
        v_add_nc_u32 v93, s61, v93
        v_add_nc_u32 v94, s61, v94
        v_add_nc_u32 v95, s61, v95
        v_perm_b32 v88, v89, v88, s60
        v_perm_b32 v89, v91, v90, s60
        v_perm_b32 v90, v93, v92, s60
        v_perm_b32 v91, v95, v94, s60
        v_add_nc_u32 v160, s61, v160
        v_add_nc_u32 v161, s61, v161
        v_add_nc_u32 v162, s61, v162
        v_add_nc_u32 v163, s61, v163
        v_add_nc_u32 v164, s61, v164
        v_add_nc_u32 v165, s61, v165
        v_add_nc_u32 v166, s61, v166
        v_add_nc_u32 v167, s61, v167
        v_perm_b32 v160, v161, v160, s60
        v_perm_b32 v161, v163, v162, s60
        v_perm_b32 v162, v165, v164, s60
        v_perm_b32 v163, v167, v166, s60
        v_add_nc_u32 v168, s61, v168
        v_add_nc_u32 v169, s61, v169
        v_add_nc_u32 v170, s61, v170
        v_add_nc_u32 v171, s61, v171
        v_add_nc_u32 v172, s61, v172
        v_add_nc_u32 v173, s61, v173
        v_add_nc_u32 v174, s61, v174
        v_add_nc_u32 v175, s61, v175
        v_perm_b32 v168, v169, v168, s60
        v_perm_b32 v169, v171, v170, s60
        v_perm_b32 v170, v173, v172, s60
        v_perm_b32 v171, v175, v174, s60
        v_add_nc_u32 v176, s61, v176
        v_add_nc_u32 v177, s61, v177
        v_add_nc_u32 v178, s61, v178
        v_add_nc_u32 v179, s61, v179
        v_add_nc_u32 v180, s61, v180
        v_add_nc_u32 v181, s61, v181
        v_add_nc_u32 v182, s61, v182
        v_add_nc_u32 v183, s61, v183
        v_perm_b32 v176, v177, v176, s60
        v_perm_b32 v177, v179, v178, s60
        v_perm_b32 v178, v181, v180, s60
        v_perm_b32 v179, v183, v182, s60
        v_add_nc_u32 v184, s61, v184
        v_add_nc_u32 v185, s61, v185
        v_add_nc_u32 v186, s61, v186
        v_add_nc_u32 v187, s61, v187
        v_add_nc_u32 v188, s61, v188
        v_add_nc_u32 v189, s61, v189
        v_add_nc_u32 v190, s61, v190
        v_add_nc_u32 v191, s61, v191
        v_perm_b32 v184, v185, v184, s60
        v_perm_b32 v185, v187, v186, s60
        v_perm_b32 v186, v189, v188, s60
        v_perm_b32 v187, v191, v190, s60
        v_add_nc_u32 v192, s61, v192
        v_add_nc_u32 v193, s61, v193
        v_add_nc_u32 v194, s61, v194
        v_add_nc_u32 v195, s61, v195
        v_add_nc_u32 v196, s61, v196
        v_add_nc_u32 v197, s61, v197
        v_add_nc_u32 v198, s61, v198
        v_add_nc_u32 v199, s61, v199
        v_perm_b32 v192, v193, v192, s60
        v_perm_b32 v193, v195, v194, s60
        v_perm_b32 v194, v197, v196, s60
        v_perm_b32 v195, v199, v198, s60
        v_add_nc_u32 v200, s61, v200
        v_add_nc_u32 v201, s61, v201
        v_add_nc_u32 v202, s61, v202
        v_add_nc_u32 v203, s61, v203
        v_add_nc_u32 v204, s61, v204
        v_add_nc_u32 v205, s61, v205
        v_add_nc_u32 v206, s61, v206
        v_add_nc_u32 v207, s61, v207
        v_perm_b32 v200, v201, v200, s60
        v_perm_b32 v201, v203, v202, s60
        v_perm_b32 v202, v205, v204, s60
        v_perm_b32 v203, v207, v206, s60
        v_add_nc_u32 v208, s61, v208
        v_add_nc_u32 v209, s61, v209
        v_add_nc_u32 v210, s61, v210
        v_add_nc_u32 v211, s61, v211
        v_add_nc_u32 v212, s61, v212
        v_add_nc_u32 v213, s61, v213
        v_add_nc_u32 v214, s61, v214
        v_add_nc_u32 v215, s61, v215
        v_perm_b32 v208, v209, v208, s60
        v_perm_b32 v209, v211, v210, s60
        v_perm_b32 v210, v213, v212, s60
        v_perm_b32 v211, v215, v214, s60
        v_add_nc_u32 v216, s61, v216
        v_add_nc_u32 v217, s61, v217
        v_add_nc_u32 v218, s61, v218
        v_add_nc_u32 v219, s61, v219
        v_add_nc_u32 v220, s61, v220
        v_add_nc_u32 v221, s61, v221
        v_add_nc_u32 v222, s61, v222
        v_add_nc_u32 v223, s61, v223
        v_perm_b32 v216, v217, v216, s60
        v_perm_b32 v217, v219, v218, s60
        v_perm_b32 v218, v221, v220, s60
        v_perm_b32 v219, v223, v222, s60
        v_wmma_f32_16x16x16_bf16 v[16:23], v[88:91], v[160:163], v[16:23]
        v_wmma_f32_16x16x16_bf16 v[24:31], v[88:91], v[168:171], v[24:31]
        v_wmma_f32_16x16x16_bf16 v[32:39], v[88:91], v[176:179], v[32:39]
        v_wmma_f32_16x16x16_bf16 v[40:47], v[88:91], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_bf16 v[48:55], v[88:91], v[192:195], v[48:55]
        v_wmma_f32_16x16x16_bf16 v[56:63], v[88:91], v[200:203], v[56:63]
        v_wmma_f32_16x16x16_bf16 v[64:71], v[88:91], v[208:211], v[64:71]
        v_wmma_f32_16x16x16_bf16 v[72:79], v[88:91], v[216:219], v[72:79]
        global_load_dwordx4 v[88:91], v3, s[6:7] offset:64
        global_load_dwordx4 v[92:95], v3, s[6:7] offset:80
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:64
        global_load_dwordx4 v[164:167], v4, s[32:33] offset:80
        global_load_dwordx4 v[168:171], v4, s[34:35] offset:64
        global_load_dwordx4 v[172:175], v4, s[34:35] offset:80
        global_load_dwordx4 v[176:179], v4, s[36:37] offset:64
        global_load_dwordx4 v[180:183], v4, s[36:37] offset:80
        global_load_dwordx4 v[184:187], v4, s[38:39] offset:64
        global_load_dwordx4 v[188:191], v4, s[38:39] offset:80
        global_load_dwordx4 v[192:195], v4, s[40:41] offset:64
        global_load_dwordx4 v[196:199], v4, s[40:41] offset:80
        global_load_dwordx4 v[200:203], v4, s[42:43] offset:64
        global_load_dwordx4 v[204:207], v4, s[42:43] offset:80
        global_load_dwordx4 v[208:211], v4, s[44:45] offset:64
        global_load_dwordx4 v[212:215], v4, s[44:45] offset:80
        global_load_dwordx4 v[216:219], v4, s[46:47] offset:64
        global_load_dwordx4 v[220:223], v4, s[46:47] offset:80
        s_sub_u32 s24, s24, 1
        s_sub_u32 s27, 128, s25
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 128
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s27, v3
        s_sub_u32 s27, 128, s26
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 128
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s27, v4
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc0 .Lturn_wide
        s_branch .Lstore
.Lhalf:
        global_load_dwordx4 v[80:83], v3, s[6:7] offset:0
        global_load_dwordx4 v[84:87], v3, s[6:7] offset:16
        global_load_dwordx4 v[96:99], v4, s[32:33] offset:0
        global_load_dwordx4 v[104:107], v4, s[34:35] offset:0
        global_load_dwordx4 v[112:115], v4, s[36:37] offset:0
        global_load_dwordx4 v[120:123], v4, s[38:39] offset:0
        global_load_dwordx4 v[128:131], v4, s[40:41] offset:0
        global_load_dwordx4 v[136:139], v4, s[42:43] offset:0
        global_load_dwordx4 v[144:147], v4, s[44:45] offset:0
        global_load_dwordx4 v[152:155], v4, s[46:47] offset:0
        global_load_dwordx4 v[88:91], v3, s[6:7] offset:64
        global_load_dwordx4 v[92:95], v3, s[6:7] offset:80
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:32
        global_load_dwordx4 v[168:171], v4, s[34:35] offset:32
        global_load_dwordx4 v[176:179], v4, s[36:37] offset:32
        global_load_dwordx4 v[184:187], v4, s[38:39] offset:32
        global_load_dwordx4 v[192:195], v4, s[40:41] offset:32
        global_load_dwordx4 v[200:203], v4, s[42:43] offset:32
        global_load_dwordx4 v[208:211], v4, s[44:45] offset:32
        global_load_dwordx4 v[216:219], v4, s[46:47] offset:32
        s_sub_u32 s27, 128, s25
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 128
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s27, v3
        s_sub_u32 s27, 64, s26
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 64
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s27, v4
.Lturn_half:
        s_wait_loadcnt 0xa
        v_add_nc_u32 v80, s61, v80
        v_add_nc_u32 v81, s61, v81
        v_add_nc_u32 v82, s61, v82
        v_add_nc_u32 v83, s61, v83
        v_add_nc_u32 v84, s61, v84
        v_add_nc_u32 v85, s61, v85
        v_add_nc_u32 v86, s61, v86
        v_add_nc_u32 v87, s61, v87
        v_perm_b32 v80, v81, v80, s60
        v_perm_b32 v81, v83, v82, s60
        v_perm_b32 v82, v85, v84, s60
        v_perm_b32 v83, v87, v86, s60
        v_wmma_f32_16x16x16_bf16 v[16:23], v[80:83], v[96:99], v[16:23]
        v_wmma_f32_16x16x16_bf16 v[24:31], v[80:83], v[104:107], v[24:31]
        v_wmma_f32_16x16x16_bf16 v[32:39], v[80:83], v[112:115], v[32:39]
        v_wmma_f32_16x16x16_bf16 v[40:47], v[80:83], v[120:123], v[40:47]
        v_wmma_f32_16x16x16_bf16 v[48:55], v[80:83], v[128:131], v[48:55]
        v_wmma_f32_16x16x16_bf16 v[56:63], v[80:83], v[136:139], v[56:63]
        v_wmma_f32_16x16x16_bf16 v[64:71], v[80:83], v[144:147], v[64:71]
        v_wmma_f32_16x16x16_bf16 v[72:79], v[80:83], v[152:155], v[72:79]
        global_load_dwordx4 v[80:83], v3, s[6:7] offset:0
        global_load_dwordx4 v[84:87], v3, s[6:7] offset:16
        global_load_dwordx4 v[96:99], v4, s[32:33] offset:0
        global_load_dwordx4 v[104:107], v4, s[34:35] offset:0
        global_load_dwordx4 v[112:115], v4, s[36:37] offset:0
        global_load_dwordx4 v[120:123], v4, s[38:39] offset:0
        global_load_dwordx4 v[128:131], v4, s[40:41] offset:0
        global_load_dwordx4 v[136:139], v4, s[42:43] offset:0
        global_load_dwordx4 v[144:147], v4, s[44:45] offset:0
        global_load_dwordx4 v[152:155], v4, s[46:47] offset:0
        s_wait_loadcnt 0xa
        v_add_nc_u32 v88, s61, v88
        v_add_nc_u32 v89, s61, v89
        v_add_nc_u32 v90, s61, v90
        v_add_nc_u32 v91, s61, v91
        v_add_nc_u32 v92, s61, v92
        v_add_nc_u32 v93, s61, v93
        v_add_nc_u32 v94, s61, v94
        v_add_nc_u32 v95, s61, v95
        v_perm_b32 v88, v89, v88, s60
        v_perm_b32 v89, v91, v90, s60
        v_perm_b32 v90, v93, v92, s60
        v_perm_b32 v91, v95, v94, s60
        v_wmma_f32_16x16x16_bf16 v[16:23], v[88:91], v[160:163], v[16:23]
        v_wmma_f32_16x16x16_bf16 v[24:31], v[88:91], v[168:171], v[24:31]
        v_wmma_f32_16x16x16_bf16 v[32:39], v[88:91], v[176:179], v[32:39]
        v_wmma_f32_16x16x16_bf16 v[40:47], v[88:91], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_bf16 v[48:55], v[88:91], v[192:195], v[48:55]
        v_wmma_f32_16x16x16_bf16 v[56:63], v[88:91], v[200:203], v[56:63]
        v_wmma_f32_16x16x16_bf16 v[64:71], v[88:91], v[208:211], v[64:71]
        v_wmma_f32_16x16x16_bf16 v[72:79], v[88:91], v[216:219], v[72:79]
        global_load_dwordx4 v[88:91], v3, s[6:7] offset:64
        global_load_dwordx4 v[92:95], v3, s[6:7] offset:80
        global_load_dwordx4 v[160:163], v4, s[32:33] offset:32
        global_load_dwordx4 v[168:171], v4, s[34:35] offset:32
        global_load_dwordx4 v[176:179], v4, s[36:37] offset:32
        global_load_dwordx4 v[184:187], v4, s[38:39] offset:32
        global_load_dwordx4 v[192:195], v4, s[40:41] offset:32
        global_load_dwordx4 v[200:203], v4, s[42:43] offset:32
        global_load_dwordx4 v[208:211], v4, s[44:45] offset:32
        global_load_dwordx4 v[216:219], v4, s[46:47] offset:32
        s_sub_u32 s24, s24, 1
        s_sub_u32 s27, 128, s25
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 128
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s27, v3
        s_sub_u32 s27, 64, s26
        s_cmp_eq_u32 s24, 1
        s_wait_alu 0xfffe
        s_cselect_b32 s27, s27, 64
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s27, v4
        s_cmp_eq_u32 s24, 0
        s_cbranch_scc0 .Lturn_half
.Lstore:
        // v5 the lane's place in its token's row, v6 the token
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v6, 3, v2
        v_mul_u32_u24 v5, s15, v6
        v_lshl_add_u32 v5, v1, 2, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v16, s[8:9] offset:0
        global_store_dword v5, v24, s[8:9] offset:64
        global_store_dword v5, v32, s[8:9] offset:128
        global_store_dword v5, v40, s[8:9] offset:192
        global_store_dword v5, v48, s[8:9] offset:256
        global_store_dword v5, v56, s[8:9] offset:320
        global_store_dword v5, v64, s[8:9] offset:384
        global_store_dword v5, v72, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v17, s[8:9] offset:0
        global_store_dword v5, v25, s[8:9] offset:64
        global_store_dword v5, v33, s[8:9] offset:128
        global_store_dword v5, v41, s[8:9] offset:192
        global_store_dword v5, v49, s[8:9] offset:256
        global_store_dword v5, v57, s[8:9] offset:320
        global_store_dword v5, v65, s[8:9] offset:384
        global_store_dword v5, v73, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v18, s[8:9] offset:0
        global_store_dword v5, v26, s[8:9] offset:64
        global_store_dword v5, v34, s[8:9] offset:128
        global_store_dword v5, v42, s[8:9] offset:192
        global_store_dword v5, v50, s[8:9] offset:256
        global_store_dword v5, v58, s[8:9] offset:320
        global_store_dword v5, v66, s[8:9] offset:384
        global_store_dword v5, v74, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v19, s[8:9] offset:0
        global_store_dword v5, v27, s[8:9] offset:64
        global_store_dword v5, v35, s[8:9] offset:128
        global_store_dword v5, v43, s[8:9] offset:192
        global_store_dword v5, v51, s[8:9] offset:256
        global_store_dword v5, v59, s[8:9] offset:320
        global_store_dword v5, v67, s[8:9] offset:384
        global_store_dword v5, v75, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v20, s[8:9] offset:0
        global_store_dword v5, v28, s[8:9] offset:64
        global_store_dword v5, v36, s[8:9] offset:128
        global_store_dword v5, v44, s[8:9] offset:192
        global_store_dword v5, v52, s[8:9] offset:256
        global_store_dword v5, v60, s[8:9] offset:320
        global_store_dword v5, v68, s[8:9] offset:384
        global_store_dword v5, v76, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v21, s[8:9] offset:0
        global_store_dword v5, v29, s[8:9] offset:64
        global_store_dword v5, v37, s[8:9] offset:128
        global_store_dword v5, v45, s[8:9] offset:192
        global_store_dword v5, v53, s[8:9] offset:256
        global_store_dword v5, v61, s[8:9] offset:320
        global_store_dword v5, v69, s[8:9] offset:384
        global_store_dword v5, v77, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v22, s[8:9] offset:0
        global_store_dword v5, v30, s[8:9] offset:64
        global_store_dword v5, v38, s[8:9] offset:128
        global_store_dword v5, v46, s[8:9] offset:192
        global_store_dword v5, v54, s[8:9] offset:256
        global_store_dword v5, v62, s[8:9] offset:320
        global_store_dword v5, v70, s[8:9] offset:384
        global_store_dword v5, v78, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v6, 1, v6
        v_add_nc_u32 v5, s15, v5
        v_cmpx_gt_u32 s20, v6
        global_store_dword v5, v23, s[8:9] offset:0
        global_store_dword v5, v31, s[8:9] offset:64
        global_store_dword v5, v39, s[8:9] offset:128
        global_store_dword v5, v47, s[8:9] offset:192
        global_store_dword v5, v55, s[8:9] offset:256
        global_store_dword v5, v63, s[8:9] offset:320
        global_store_dword v5, v71, s[8:9] offset:384
        global_store_dword v5, v79, s[8:9] offset:448
        s_mov_b32 exec_lo, -1
        s_endpgm
