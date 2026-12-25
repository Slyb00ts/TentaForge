// =============================================================================
// File: nano_tower_gelu_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: the tanh GELU of the merged rows, from FP32 sums to Q16B32 token tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_gelu_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // s8 rows, s9 runs, s10 bytes of a row, s11 bytes to the gate; s16 the tile, s17 the run
        s_mov_b32 s28, ttmp9
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v2, s9
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v4
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s9, v2
        v_sub_u32 v3, v4, v3
        v_cmp_ge_u32 vcc_lo, v3, s9
        v_mov_b32 v4, s9
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v3, v3, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v2, v2, v4
        v_readfirstlane_b32 s16, v2
        v_readfirstlane_b32 s17, v3
        s_mov_b32 s76, 0x76543210
        s_mov_b32 s77, 0xfedcba98
        s_mov_b32 s60, 0x4b400080
        v_mov_b32 v60, 0x46fefe00
        v_mov_b32 v61, 0
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        s_lshl_b32 s18, s16, 4
        v_or_b32 v1, s18, v1
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_mov_b32 s20, vcc_lo
        s_wait_alu 0xfffd
        v_cndmask_b32 v1, 0, v1, vcc_lo
        v_mul_lo_u32 v4, v1, s10
        s_lshl_b32 s18, s17, 9
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s18, v4
        v_lshl_add_u32 v4, v2, 5, v4
        s_mul_i32 s18, s16, s9
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s17
        s_wait_alu 0xfffe
        s_mul_hi_u32 s19, s18, 4352
        s_mul_i32 s18, s18, 4352
        s_wait_alu 0xfffe
        s_add_u32 s6, s6, s18
        s_addc_u32 s7, s7, s19
        v_lshlrev_b32 v6, 4, v0
        v_lshlrev_b32 v7, 2, v0
        global_load_dwordx4 v[64:67], v4, s[4:5] offset:0
        global_load_dwordx4 v[68:71], v4, s[4:5] offset:16
        global_load_dwordx4 v[72:75], v4, s[4:5] offset:64
        global_load_dwordx4 v[76:79], v4, s[4:5] offset:80
        global_load_dwordx4 v[80:83], v4, s[4:5] offset:128
        global_load_dwordx4 v[84:87], v4, s[4:5] offset:144
        global_load_dwordx4 v[88:91], v4, s[4:5] offset:192
        global_load_dwordx4 v[92:95], v4, s[4:5] offset:208
        global_load_dwordx4 v[96:99], v4, s[4:5] offset:256
        global_load_dwordx4 v[100:103], v4, s[4:5] offset:272
        global_load_dwordx4 v[104:107], v4, s[4:5] offset:320
        global_load_dwordx4 v[108:111], v4, s[4:5] offset:336
        global_load_dwordx4 v[112:115], v4, s[4:5] offset:384
        global_load_dwordx4 v[116:119], v4, s[4:5] offset:400
        global_load_dwordx4 v[120:123], v4, s[4:5] offset:448
        global_load_dwordx4 v[124:127], v4, s[4:5] offset:464
        s_wait_loadcnt 0x0
        v_mul_f32 v128, v64, v64
        v_fma_f32 v128, v128, 0x3d372713, 1.0
        v_mul_f32 v128, v128, v64
        v_mul_f32 v128, 0xc0135761, v128
        v_exp_f32 v128, v128
        v_add_f32 v128, 1.0, v128
        v_rcp_f32 v128, v128
        v_mul_f32 v64, v64, v128
        v_mul_f32 v129, v65, v65
        v_fma_f32 v129, v129, 0x3d372713, 1.0
        v_mul_f32 v129, v129, v65
        v_mul_f32 v129, 0xc0135761, v129
        v_exp_f32 v129, v129
        v_add_f32 v129, 1.0, v129
        v_rcp_f32 v129, v129
        v_mul_f32 v65, v65, v129
        v_mul_f32 v130, v66, v66
        v_fma_f32 v130, v130, 0x3d372713, 1.0
        v_mul_f32 v130, v130, v66
        v_mul_f32 v130, 0xc0135761, v130
        v_exp_f32 v130, v130
        v_add_f32 v130, 1.0, v130
        v_rcp_f32 v130, v130
        v_mul_f32 v66, v66, v130
        v_mul_f32 v131, v67, v67
        v_fma_f32 v131, v131, 0x3d372713, 1.0
        v_mul_f32 v131, v131, v67
        v_mul_f32 v131, 0xc0135761, v131
        v_exp_f32 v131, v131
        v_add_f32 v131, 1.0, v131
        v_rcp_f32 v131, v131
        v_mul_f32 v67, v67, v131
        v_mul_f32 v132, v68, v68
        v_fma_f32 v132, v132, 0x3d372713, 1.0
        v_mul_f32 v132, v132, v68
        v_mul_f32 v132, 0xc0135761, v132
        v_exp_f32 v132, v132
        v_add_f32 v132, 1.0, v132
        v_rcp_f32 v132, v132
        v_mul_f32 v68, v68, v132
        v_mul_f32 v133, v69, v69
        v_fma_f32 v133, v133, 0x3d372713, 1.0
        v_mul_f32 v133, v133, v69
        v_mul_f32 v133, 0xc0135761, v133
        v_exp_f32 v133, v133
        v_add_f32 v133, 1.0, v133
        v_rcp_f32 v133, v133
        v_mul_f32 v69, v69, v133
        v_mul_f32 v134, v70, v70
        v_fma_f32 v134, v134, 0x3d372713, 1.0
        v_mul_f32 v134, v134, v70
        v_mul_f32 v134, 0xc0135761, v134
        v_exp_f32 v134, v134
        v_add_f32 v134, 1.0, v134
        v_rcp_f32 v134, v134
        v_mul_f32 v70, v70, v134
        v_mul_f32 v135, v71, v71
        v_fma_f32 v135, v135, 0x3d372713, 1.0
        v_mul_f32 v135, v135, v71
        v_mul_f32 v135, 0xc0135761, v135
        v_exp_f32 v135, v135
        v_add_f32 v135, 1.0, v135
        v_rcp_f32 v135, v135
        v_mul_f32 v71, v71, v135
        v_mul_f32 v136, v72, v72
        v_fma_f32 v136, v136, 0x3d372713, 1.0
        v_mul_f32 v136, v136, v72
        v_mul_f32 v136, 0xc0135761, v136
        v_exp_f32 v136, v136
        v_add_f32 v136, 1.0, v136
        v_rcp_f32 v136, v136
        v_mul_f32 v72, v72, v136
        v_mul_f32 v137, v73, v73
        v_fma_f32 v137, v137, 0x3d372713, 1.0
        v_mul_f32 v137, v137, v73
        v_mul_f32 v137, 0xc0135761, v137
        v_exp_f32 v137, v137
        v_add_f32 v137, 1.0, v137
        v_rcp_f32 v137, v137
        v_mul_f32 v73, v73, v137
        v_mul_f32 v138, v74, v74
        v_fma_f32 v138, v138, 0x3d372713, 1.0
        v_mul_f32 v138, v138, v74
        v_mul_f32 v138, 0xc0135761, v138
        v_exp_f32 v138, v138
        v_add_f32 v138, 1.0, v138
        v_rcp_f32 v138, v138
        v_mul_f32 v74, v74, v138
        v_mul_f32 v139, v75, v75
        v_fma_f32 v139, v139, 0x3d372713, 1.0
        v_mul_f32 v139, v139, v75
        v_mul_f32 v139, 0xc0135761, v139
        v_exp_f32 v139, v139
        v_add_f32 v139, 1.0, v139
        v_rcp_f32 v139, v139
        v_mul_f32 v75, v75, v139
        v_mul_f32 v140, v76, v76
        v_fma_f32 v140, v140, 0x3d372713, 1.0
        v_mul_f32 v140, v140, v76
        v_mul_f32 v140, 0xc0135761, v140
        v_exp_f32 v140, v140
        v_add_f32 v140, 1.0, v140
        v_rcp_f32 v140, v140
        v_mul_f32 v76, v76, v140
        v_mul_f32 v141, v77, v77
        v_fma_f32 v141, v141, 0x3d372713, 1.0
        v_mul_f32 v141, v141, v77
        v_mul_f32 v141, 0xc0135761, v141
        v_exp_f32 v141, v141
        v_add_f32 v141, 1.0, v141
        v_rcp_f32 v141, v141
        v_mul_f32 v77, v77, v141
        v_mul_f32 v142, v78, v78
        v_fma_f32 v142, v142, 0x3d372713, 1.0
        v_mul_f32 v142, v142, v78
        v_mul_f32 v142, 0xc0135761, v142
        v_exp_f32 v142, v142
        v_add_f32 v142, 1.0, v142
        v_rcp_f32 v142, v142
        v_mul_f32 v78, v78, v142
        v_mul_f32 v143, v79, v79
        v_fma_f32 v143, v143, 0x3d372713, 1.0
        v_mul_f32 v143, v143, v79
        v_mul_f32 v143, 0xc0135761, v143
        v_exp_f32 v143, v143
        v_add_f32 v143, 1.0, v143
        v_rcp_f32 v143, v143
        v_mul_f32 v79, v79, v143
        v_mul_f32 v144, v80, v80
        v_fma_f32 v144, v144, 0x3d372713, 1.0
        v_mul_f32 v144, v144, v80
        v_mul_f32 v144, 0xc0135761, v144
        v_exp_f32 v144, v144
        v_add_f32 v144, 1.0, v144
        v_rcp_f32 v144, v144
        v_mul_f32 v80, v80, v144
        v_mul_f32 v145, v81, v81
        v_fma_f32 v145, v145, 0x3d372713, 1.0
        v_mul_f32 v145, v145, v81
        v_mul_f32 v145, 0xc0135761, v145
        v_exp_f32 v145, v145
        v_add_f32 v145, 1.0, v145
        v_rcp_f32 v145, v145
        v_mul_f32 v81, v81, v145
        v_mul_f32 v146, v82, v82
        v_fma_f32 v146, v146, 0x3d372713, 1.0
        v_mul_f32 v146, v146, v82
        v_mul_f32 v146, 0xc0135761, v146
        v_exp_f32 v146, v146
        v_add_f32 v146, 1.0, v146
        v_rcp_f32 v146, v146
        v_mul_f32 v82, v82, v146
        v_mul_f32 v147, v83, v83
        v_fma_f32 v147, v147, 0x3d372713, 1.0
        v_mul_f32 v147, v147, v83
        v_mul_f32 v147, 0xc0135761, v147
        v_exp_f32 v147, v147
        v_add_f32 v147, 1.0, v147
        v_rcp_f32 v147, v147
        v_mul_f32 v83, v83, v147
        v_mul_f32 v148, v84, v84
        v_fma_f32 v148, v148, 0x3d372713, 1.0
        v_mul_f32 v148, v148, v84
        v_mul_f32 v148, 0xc0135761, v148
        v_exp_f32 v148, v148
        v_add_f32 v148, 1.0, v148
        v_rcp_f32 v148, v148
        v_mul_f32 v84, v84, v148
        v_mul_f32 v149, v85, v85
        v_fma_f32 v149, v149, 0x3d372713, 1.0
        v_mul_f32 v149, v149, v85
        v_mul_f32 v149, 0xc0135761, v149
        v_exp_f32 v149, v149
        v_add_f32 v149, 1.0, v149
        v_rcp_f32 v149, v149
        v_mul_f32 v85, v85, v149
        v_mul_f32 v150, v86, v86
        v_fma_f32 v150, v150, 0x3d372713, 1.0
        v_mul_f32 v150, v150, v86
        v_mul_f32 v150, 0xc0135761, v150
        v_exp_f32 v150, v150
        v_add_f32 v150, 1.0, v150
        v_rcp_f32 v150, v150
        v_mul_f32 v86, v86, v150
        v_mul_f32 v151, v87, v87
        v_fma_f32 v151, v151, 0x3d372713, 1.0
        v_mul_f32 v151, v151, v87
        v_mul_f32 v151, 0xc0135761, v151
        v_exp_f32 v151, v151
        v_add_f32 v151, 1.0, v151
        v_rcp_f32 v151, v151
        v_mul_f32 v87, v87, v151
        v_mul_f32 v152, v88, v88
        v_fma_f32 v152, v152, 0x3d372713, 1.0
        v_mul_f32 v152, v152, v88
        v_mul_f32 v152, 0xc0135761, v152
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v88, v88, v152
        v_mul_f32 v153, v89, v89
        v_fma_f32 v153, v153, 0x3d372713, 1.0
        v_mul_f32 v153, v153, v89
        v_mul_f32 v153, 0xc0135761, v153
        v_exp_f32 v153, v153
        v_add_f32 v153, 1.0, v153
        v_rcp_f32 v153, v153
        v_mul_f32 v89, v89, v153
        v_mul_f32 v154, v90, v90
        v_fma_f32 v154, v154, 0x3d372713, 1.0
        v_mul_f32 v154, v154, v90
        v_mul_f32 v154, 0xc0135761, v154
        v_exp_f32 v154, v154
        v_add_f32 v154, 1.0, v154
        v_rcp_f32 v154, v154
        v_mul_f32 v90, v90, v154
        v_mul_f32 v155, v91, v91
        v_fma_f32 v155, v155, 0x3d372713, 1.0
        v_mul_f32 v155, v155, v91
        v_mul_f32 v155, 0xc0135761, v155
        v_exp_f32 v155, v155
        v_add_f32 v155, 1.0, v155
        v_rcp_f32 v155, v155
        v_mul_f32 v91, v91, v155
        v_mul_f32 v156, v92, v92
        v_fma_f32 v156, v156, 0x3d372713, 1.0
        v_mul_f32 v156, v156, v92
        v_mul_f32 v156, 0xc0135761, v156
        v_exp_f32 v156, v156
        v_add_f32 v156, 1.0, v156
        v_rcp_f32 v156, v156
        v_mul_f32 v92, v92, v156
        v_mul_f32 v157, v93, v93
        v_fma_f32 v157, v157, 0x3d372713, 1.0
        v_mul_f32 v157, v157, v93
        v_mul_f32 v157, 0xc0135761, v157
        v_exp_f32 v157, v157
        v_add_f32 v157, 1.0, v157
        v_rcp_f32 v157, v157
        v_mul_f32 v93, v93, v157
        v_mul_f32 v158, v94, v94
        v_fma_f32 v158, v158, 0x3d372713, 1.0
        v_mul_f32 v158, v158, v94
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v94, v94, v158
        v_mul_f32 v159, v95, v95
        v_fma_f32 v159, v159, 0x3d372713, 1.0
        v_mul_f32 v159, v159, v95
        v_mul_f32 v159, 0xc0135761, v159
        v_exp_f32 v159, v159
        v_add_f32 v159, 1.0, v159
        v_rcp_f32 v159, v159
        v_mul_f32 v95, v95, v159
        v_mul_f32 v160, v96, v96
        v_fma_f32 v160, v160, 0x3d372713, 1.0
        v_mul_f32 v160, v160, v96
        v_mul_f32 v160, 0xc0135761, v160
        v_exp_f32 v160, v160
        v_add_f32 v160, 1.0, v160
        v_rcp_f32 v160, v160
        v_mul_f32 v96, v96, v160
        v_mul_f32 v161, v97, v97
        v_fma_f32 v161, v161, 0x3d372713, 1.0
        v_mul_f32 v161, v161, v97
        v_mul_f32 v161, 0xc0135761, v161
        v_exp_f32 v161, v161
        v_add_f32 v161, 1.0, v161
        v_rcp_f32 v161, v161
        v_mul_f32 v97, v97, v161
        v_mul_f32 v162, v98, v98
        v_fma_f32 v162, v162, 0x3d372713, 1.0
        v_mul_f32 v162, v162, v98
        v_mul_f32 v162, 0xc0135761, v162
        v_exp_f32 v162, v162
        v_add_f32 v162, 1.0, v162
        v_rcp_f32 v162, v162
        v_mul_f32 v98, v98, v162
        v_mul_f32 v163, v99, v99
        v_fma_f32 v163, v163, 0x3d372713, 1.0
        v_mul_f32 v163, v163, v99
        v_mul_f32 v163, 0xc0135761, v163
        v_exp_f32 v163, v163
        v_add_f32 v163, 1.0, v163
        v_rcp_f32 v163, v163
        v_mul_f32 v99, v99, v163
        v_mul_f32 v164, v100, v100
        v_fma_f32 v164, v164, 0x3d372713, 1.0
        v_mul_f32 v164, v164, v100
        v_mul_f32 v164, 0xc0135761, v164
        v_exp_f32 v164, v164
        v_add_f32 v164, 1.0, v164
        v_rcp_f32 v164, v164
        v_mul_f32 v100, v100, v164
        v_mul_f32 v165, v101, v101
        v_fma_f32 v165, v165, 0x3d372713, 1.0
        v_mul_f32 v165, v165, v101
        v_mul_f32 v165, 0xc0135761, v165
        v_exp_f32 v165, v165
        v_add_f32 v165, 1.0, v165
        v_rcp_f32 v165, v165
        v_mul_f32 v101, v101, v165
        v_mul_f32 v166, v102, v102
        v_fma_f32 v166, v166, 0x3d372713, 1.0
        v_mul_f32 v166, v166, v102
        v_mul_f32 v166, 0xc0135761, v166
        v_exp_f32 v166, v166
        v_add_f32 v166, 1.0, v166
        v_rcp_f32 v166, v166
        v_mul_f32 v102, v102, v166
        v_mul_f32 v167, v103, v103
        v_fma_f32 v167, v167, 0x3d372713, 1.0
        v_mul_f32 v167, v167, v103
        v_mul_f32 v167, 0xc0135761, v167
        v_exp_f32 v167, v167
        v_add_f32 v167, 1.0, v167
        v_rcp_f32 v167, v167
        v_mul_f32 v103, v103, v167
        v_mul_f32 v168, v104, v104
        v_fma_f32 v168, v168, 0x3d372713, 1.0
        v_mul_f32 v168, v168, v104
        v_mul_f32 v168, 0xc0135761, v168
        v_exp_f32 v168, v168
        v_add_f32 v168, 1.0, v168
        v_rcp_f32 v168, v168
        v_mul_f32 v104, v104, v168
        v_mul_f32 v169, v105, v105
        v_fma_f32 v169, v169, 0x3d372713, 1.0
        v_mul_f32 v169, v169, v105
        v_mul_f32 v169, 0xc0135761, v169
        v_exp_f32 v169, v169
        v_add_f32 v169, 1.0, v169
        v_rcp_f32 v169, v169
        v_mul_f32 v105, v105, v169
        v_mul_f32 v170, v106, v106
        v_fma_f32 v170, v170, 0x3d372713, 1.0
        v_mul_f32 v170, v170, v106
        v_mul_f32 v170, 0xc0135761, v170
        v_exp_f32 v170, v170
        v_add_f32 v170, 1.0, v170
        v_rcp_f32 v170, v170
        v_mul_f32 v106, v106, v170
        v_mul_f32 v171, v107, v107
        v_fma_f32 v171, v171, 0x3d372713, 1.0
        v_mul_f32 v171, v171, v107
        v_mul_f32 v171, 0xc0135761, v171
        v_exp_f32 v171, v171
        v_add_f32 v171, 1.0, v171
        v_rcp_f32 v171, v171
        v_mul_f32 v107, v107, v171
        v_mul_f32 v172, v108, v108
        v_fma_f32 v172, v172, 0x3d372713, 1.0
        v_mul_f32 v172, v172, v108
        v_mul_f32 v172, 0xc0135761, v172
        v_exp_f32 v172, v172
        v_add_f32 v172, 1.0, v172
        v_rcp_f32 v172, v172
        v_mul_f32 v108, v108, v172
        v_mul_f32 v173, v109, v109
        v_fma_f32 v173, v173, 0x3d372713, 1.0
        v_mul_f32 v173, v173, v109
        v_mul_f32 v173, 0xc0135761, v173
        v_exp_f32 v173, v173
        v_add_f32 v173, 1.0, v173
        v_rcp_f32 v173, v173
        v_mul_f32 v109, v109, v173
        v_mul_f32 v174, v110, v110
        v_fma_f32 v174, v174, 0x3d372713, 1.0
        v_mul_f32 v174, v174, v110
        v_mul_f32 v174, 0xc0135761, v174
        v_exp_f32 v174, v174
        v_add_f32 v174, 1.0, v174
        v_rcp_f32 v174, v174
        v_mul_f32 v110, v110, v174
        v_mul_f32 v175, v111, v111
        v_fma_f32 v175, v175, 0x3d372713, 1.0
        v_mul_f32 v175, v175, v111
        v_mul_f32 v175, 0xc0135761, v175
        v_exp_f32 v175, v175
        v_add_f32 v175, 1.0, v175
        v_rcp_f32 v175, v175
        v_mul_f32 v111, v111, v175
        v_mul_f32 v176, v112, v112
        v_fma_f32 v176, v176, 0x3d372713, 1.0
        v_mul_f32 v176, v176, v112
        v_mul_f32 v176, 0xc0135761, v176
        v_exp_f32 v176, v176
        v_add_f32 v176, 1.0, v176
        v_rcp_f32 v176, v176
        v_mul_f32 v112, v112, v176
        v_mul_f32 v177, v113, v113
        v_fma_f32 v177, v177, 0x3d372713, 1.0
        v_mul_f32 v177, v177, v113
        v_mul_f32 v177, 0xc0135761, v177
        v_exp_f32 v177, v177
        v_add_f32 v177, 1.0, v177
        v_rcp_f32 v177, v177
        v_mul_f32 v113, v113, v177
        v_mul_f32 v178, v114, v114
        v_fma_f32 v178, v178, 0x3d372713, 1.0
        v_mul_f32 v178, v178, v114
        v_mul_f32 v178, 0xc0135761, v178
        v_exp_f32 v178, v178
        v_add_f32 v178, 1.0, v178
        v_rcp_f32 v178, v178
        v_mul_f32 v114, v114, v178
        v_mul_f32 v179, v115, v115
        v_fma_f32 v179, v179, 0x3d372713, 1.0
        v_mul_f32 v179, v179, v115
        v_mul_f32 v179, 0xc0135761, v179
        v_exp_f32 v179, v179
        v_add_f32 v179, 1.0, v179
        v_rcp_f32 v179, v179
        v_mul_f32 v115, v115, v179
        v_mul_f32 v180, v116, v116
        v_fma_f32 v180, v180, 0x3d372713, 1.0
        v_mul_f32 v180, v180, v116
        v_mul_f32 v180, 0xc0135761, v180
        v_exp_f32 v180, v180
        v_add_f32 v180, 1.0, v180
        v_rcp_f32 v180, v180
        v_mul_f32 v116, v116, v180
        v_mul_f32 v181, v117, v117
        v_fma_f32 v181, v181, 0x3d372713, 1.0
        v_mul_f32 v181, v181, v117
        v_mul_f32 v181, 0xc0135761, v181
        v_exp_f32 v181, v181
        v_add_f32 v181, 1.0, v181
        v_rcp_f32 v181, v181
        v_mul_f32 v117, v117, v181
        v_mul_f32 v182, v118, v118
        v_fma_f32 v182, v182, 0x3d372713, 1.0
        v_mul_f32 v182, v182, v118
        v_mul_f32 v182, 0xc0135761, v182
        v_exp_f32 v182, v182
        v_add_f32 v182, 1.0, v182
        v_rcp_f32 v182, v182
        v_mul_f32 v118, v118, v182
        v_mul_f32 v183, v119, v119
        v_fma_f32 v183, v183, 0x3d372713, 1.0
        v_mul_f32 v183, v183, v119
        v_mul_f32 v183, 0xc0135761, v183
        v_exp_f32 v183, v183
        v_add_f32 v183, 1.0, v183
        v_rcp_f32 v183, v183
        v_mul_f32 v119, v119, v183
        v_mul_f32 v184, v120, v120
        v_fma_f32 v184, v184, 0x3d372713, 1.0
        v_mul_f32 v184, v184, v120
        v_mul_f32 v184, 0xc0135761, v184
        v_exp_f32 v184, v184
        v_add_f32 v184, 1.0, v184
        v_rcp_f32 v184, v184
        v_mul_f32 v120, v120, v184
        v_mul_f32 v185, v121, v121
        v_fma_f32 v185, v185, 0x3d372713, 1.0
        v_mul_f32 v185, v185, v121
        v_mul_f32 v185, 0xc0135761, v185
        v_exp_f32 v185, v185
        v_add_f32 v185, 1.0, v185
        v_rcp_f32 v185, v185
        v_mul_f32 v121, v121, v185
        v_mul_f32 v186, v122, v122
        v_fma_f32 v186, v186, 0x3d372713, 1.0
        v_mul_f32 v186, v186, v122
        v_mul_f32 v186, 0xc0135761, v186
        v_exp_f32 v186, v186
        v_add_f32 v186, 1.0, v186
        v_rcp_f32 v186, v186
        v_mul_f32 v122, v122, v186
        v_mul_f32 v187, v123, v123
        v_fma_f32 v187, v187, 0x3d372713, 1.0
        v_mul_f32 v187, v187, v123
        v_mul_f32 v187, 0xc0135761, v187
        v_exp_f32 v187, v187
        v_add_f32 v187, 1.0, v187
        v_rcp_f32 v187, v187
        v_mul_f32 v123, v123, v187
        v_mul_f32 v188, v124, v124
        v_fma_f32 v188, v188, 0x3d372713, 1.0
        v_mul_f32 v188, v188, v124
        v_mul_f32 v188, 0xc0135761, v188
        v_exp_f32 v188, v188
        v_add_f32 v188, 1.0, v188
        v_rcp_f32 v188, v188
        v_mul_f32 v124, v124, v188
        v_mul_f32 v189, v125, v125
        v_fma_f32 v189, v189, 0x3d372713, 1.0
        v_mul_f32 v189, v189, v125
        v_mul_f32 v189, 0xc0135761, v189
        v_exp_f32 v189, v189
        v_add_f32 v189, 1.0, v189
        v_rcp_f32 v189, v189
        v_mul_f32 v125, v125, v189
        v_mul_f32 v190, v126, v126
        v_fma_f32 v190, v190, 0x3d372713, 1.0
        v_mul_f32 v190, v190, v126
        v_mul_f32 v190, 0xc0135761, v190
        v_exp_f32 v190, v190
        v_add_f32 v190, 1.0, v190
        v_rcp_f32 v190, v190
        v_mul_f32 v126, v126, v190
        v_mul_f32 v191, v127, v127
        v_fma_f32 v191, v191, 0x3d372713, 1.0
        v_mul_f32 v191, v191, v127
        v_mul_f32 v191, 0xc0135761, v191
        v_exp_f32 v191, v191
        v_add_f32 v191, 1.0, v191
        v_rcp_f32 v191, v191
        v_mul_f32 v127, v127, v191
        v_maximum3_f32 v8, |v64|, |v65|, |v66|
        v_maximum3_f32 v8, v8, |v67|, |v68|
        v_maximum3_f32 v8, v8, |v69|, |v70|
        v_maximum3_f32 v8, v8, |v71|, |v72|
        v_maximum3_f32 v8, v8, |v73|, |v74|
        v_maximum3_f32 v8, v8, |v75|, |v76|
        v_maximum3_f32 v8, v8, |v77|, |v78|
        v_maximum_f32 v8, v8, |v79|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        v_cndmask_b32_e64 v10, v10, 0, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v64, v64, v16 :: v_dual_mul_f32 v65, v65, v17
        v_dual_mul_f32 v66, v66, v16 :: v_dual_mul_f32 v67, v67, v17
        v_dual_mul_f32 v68, v68, v16 :: v_dual_mul_f32 v69, v69, v17
        v_dual_mul_f32 v70, v70, v16 :: v_dual_mul_f32 v71, v71, v17
        v_dual_mul_f32 v72, v72, v16 :: v_dual_mul_f32 v73, v73, v17
        v_dual_mul_f32 v74, v74, v16 :: v_dual_mul_f32 v75, v75, v17
        v_dual_mul_f32 v76, v76, v16 :: v_dual_mul_f32 v77, v77, v17
        v_dual_mul_f32 v78, v78, v16 :: v_dual_mul_f32 v79, v79, v17
        v_dual_add_f32 v64, s60, v64 :: v_dual_add_f32 v65, s60, v65
        v_dual_add_f32 v66, s60, v66 :: v_dual_add_f32 v67, s60, v67
        v_dual_add_f32 v68, s60, v68 :: v_dual_add_f32 v69, s60, v69
        v_dual_add_f32 v70, s60, v70 :: v_dual_add_f32 v71, s60, v71
        v_dual_add_f32 v72, s60, v72 :: v_dual_add_f32 v73, s60, v73
        v_dual_add_f32 v74, s60, v74 :: v_dual_add_f32 v75, s60, v75
        v_dual_add_f32 v76, s60, v76 :: v_dual_add_f32 v77, s60, v77
        v_dual_add_f32 v78, s60, v78 :: v_dual_add_f32 v79, s60, v79
        v_perm_b32 v28, v65, v64, 0x0c0c0501
        v_perm_b32 v29, v67, v66, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v69, v68, 0x0c0c0501
        v_perm_b32 v29, v71, v70, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v73, v72, 0x0c0c0501
        v_perm_b32 v29, v75, v74, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v77, v76, 0x0c0c0501
        v_perm_b32 v29, v79, v78, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v65, v64, 0x0c0c0400
        v_perm_b32 v29, v67, v66, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v69, v68, 0x0c0c0400
        v_perm_b32 v29, v71, v70, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v73, v72, 0x0c0c0400
        v_perm_b32 v29, v75, v74, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v77, v76, 0x0c0c0400
        v_perm_b32 v29, v79, v78, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:64
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:576
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:0
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v80|, |v81|, |v82|
        v_maximum3_f32 v8, v8, |v83|, |v84|
        v_maximum3_f32 v8, v8, |v85|, |v86|
        v_maximum3_f32 v8, v8, |v87|, |v88|
        v_maximum3_f32 v8, v8, |v89|, |v90|
        v_maximum3_f32 v8, v8, |v91|, |v92|
        v_maximum3_f32 v8, v8, |v93|, |v94|
        v_maximum_f32 v8, v8, |v95|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v80, v80, v16 :: v_dual_mul_f32 v81, v81, v17
        v_dual_mul_f32 v82, v82, v16 :: v_dual_mul_f32 v83, v83, v17
        v_dual_mul_f32 v84, v84, v16 :: v_dual_mul_f32 v85, v85, v17
        v_dual_mul_f32 v86, v86, v16 :: v_dual_mul_f32 v87, v87, v17
        v_dual_mul_f32 v88, v88, v16 :: v_dual_mul_f32 v89, v89, v17
        v_dual_mul_f32 v90, v90, v16 :: v_dual_mul_f32 v91, v91, v17
        v_dual_mul_f32 v92, v92, v16 :: v_dual_mul_f32 v93, v93, v17
        v_dual_mul_f32 v94, v94, v16 :: v_dual_mul_f32 v95, v95, v17
        v_dual_add_f32 v80, s60, v80 :: v_dual_add_f32 v81, s60, v81
        v_dual_add_f32 v82, s60, v82 :: v_dual_add_f32 v83, s60, v83
        v_dual_add_f32 v84, s60, v84 :: v_dual_add_f32 v85, s60, v85
        v_dual_add_f32 v86, s60, v86 :: v_dual_add_f32 v87, s60, v87
        v_dual_add_f32 v88, s60, v88 :: v_dual_add_f32 v89, s60, v89
        v_dual_add_f32 v90, s60, v90 :: v_dual_add_f32 v91, s60, v91
        v_dual_add_f32 v92, s60, v92 :: v_dual_add_f32 v93, s60, v93
        v_dual_add_f32 v94, s60, v94 :: v_dual_add_f32 v95, s60, v95
        v_perm_b32 v28, v81, v80, 0x0c0c0501
        v_perm_b32 v29, v83, v82, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v85, v84, 0x0c0c0501
        v_perm_b32 v29, v87, v86, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v89, v88, 0x0c0c0501
        v_perm_b32 v29, v91, v90, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v93, v92, 0x0c0c0501
        v_perm_b32 v29, v95, v94, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v81, v80, 0x0c0c0400
        v_perm_b32 v29, v83, v82, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v85, v84, 0x0c0c0400
        v_perm_b32 v29, v87, v86, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v89, v88, 0x0c0c0400
        v_perm_b32 v29, v91, v90, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v93, v92, 0x0c0c0400
        v_perm_b32 v29, v95, v94, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:1152
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:1664
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:1088
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v96|, |v97|, |v98|
        v_maximum3_f32 v8, v8, |v99|, |v100|
        v_maximum3_f32 v8, v8, |v101|, |v102|
        v_maximum3_f32 v8, v8, |v103|, |v104|
        v_maximum3_f32 v8, v8, |v105|, |v106|
        v_maximum3_f32 v8, v8, |v107|, |v108|
        v_maximum3_f32 v8, v8, |v109|, |v110|
        v_maximum_f32 v8, v8, |v111|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v96, v96, v16 :: v_dual_mul_f32 v97, v97, v17
        v_dual_mul_f32 v98, v98, v16 :: v_dual_mul_f32 v99, v99, v17
        v_dual_mul_f32 v100, v100, v16 :: v_dual_mul_f32 v101, v101, v17
        v_dual_mul_f32 v102, v102, v16 :: v_dual_mul_f32 v103, v103, v17
        v_dual_mul_f32 v104, v104, v16 :: v_dual_mul_f32 v105, v105, v17
        v_dual_mul_f32 v106, v106, v16 :: v_dual_mul_f32 v107, v107, v17
        v_dual_mul_f32 v108, v108, v16 :: v_dual_mul_f32 v109, v109, v17
        v_dual_mul_f32 v110, v110, v16 :: v_dual_mul_f32 v111, v111, v17
        v_dual_add_f32 v96, s60, v96 :: v_dual_add_f32 v97, s60, v97
        v_dual_add_f32 v98, s60, v98 :: v_dual_add_f32 v99, s60, v99
        v_dual_add_f32 v100, s60, v100 :: v_dual_add_f32 v101, s60, v101
        v_dual_add_f32 v102, s60, v102 :: v_dual_add_f32 v103, s60, v103
        v_dual_add_f32 v104, s60, v104 :: v_dual_add_f32 v105, s60, v105
        v_dual_add_f32 v106, s60, v106 :: v_dual_add_f32 v107, s60, v107
        v_dual_add_f32 v108, s60, v108 :: v_dual_add_f32 v109, s60, v109
        v_dual_add_f32 v110, s60, v110 :: v_dual_add_f32 v111, s60, v111
        v_perm_b32 v28, v97, v96, 0x0c0c0501
        v_perm_b32 v29, v99, v98, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v101, v100, 0x0c0c0501
        v_perm_b32 v29, v103, v102, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v105, v104, 0x0c0c0501
        v_perm_b32 v29, v107, v106, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v109, v108, 0x0c0c0501
        v_perm_b32 v29, v111, v110, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v97, v96, 0x0c0c0400
        v_perm_b32 v29, v99, v98, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v101, v100, 0x0c0c0400
        v_perm_b32 v29, v103, v102, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v105, v104, 0x0c0c0400
        v_perm_b32 v29, v107, v106, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v109, v108, 0x0c0c0400
        v_perm_b32 v29, v111, v110, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:2240
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:2752
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:2176
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v112|, |v113|, |v114|
        v_maximum3_f32 v8, v8, |v115|, |v116|
        v_maximum3_f32 v8, v8, |v117|, |v118|
        v_maximum3_f32 v8, v8, |v119|, |v120|
        v_maximum3_f32 v8, v8, |v121|, |v122|
        v_maximum3_f32 v8, v8, |v123|, |v124|
        v_maximum3_f32 v8, v8, |v125|, |v126|
        v_maximum_f32 v8, v8, |v127|
        v_permlanex16_b32 v9, v8, s76, s77
        v_maximum_f32 v8, v8, v9
        v_cndmask_b32_e64 v8, 0, v8, s20
        v_div_scale_f32 v11, null, v60, v60, v8
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v8, v60, v8
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v60, v8
        v_div_scale_f32 v11, null, v8, v8, v60
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v60, v8, v60
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v16, v11, v8, v60
        v_cmp_class_f32 s21, v8, 0x203
        v_cmp_gt_f32 s22, 0x0d800000, v8
        s_or_b32 vcc_lo, s21, s22
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s22
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
        v_mov_b32 v17, v16
        v_dual_mul_f32 v112, v112, v16 :: v_dual_mul_f32 v113, v113, v17
        v_dual_mul_f32 v114, v114, v16 :: v_dual_mul_f32 v115, v115, v17
        v_dual_mul_f32 v116, v116, v16 :: v_dual_mul_f32 v117, v117, v17
        v_dual_mul_f32 v118, v118, v16 :: v_dual_mul_f32 v119, v119, v17
        v_dual_mul_f32 v120, v120, v16 :: v_dual_mul_f32 v121, v121, v17
        v_dual_mul_f32 v122, v122, v16 :: v_dual_mul_f32 v123, v123, v17
        v_dual_mul_f32 v124, v124, v16 :: v_dual_mul_f32 v125, v125, v17
        v_dual_mul_f32 v126, v126, v16 :: v_dual_mul_f32 v127, v127, v17
        v_dual_add_f32 v112, s60, v112 :: v_dual_add_f32 v113, s60, v113
        v_dual_add_f32 v114, s60, v114 :: v_dual_add_f32 v115, s60, v115
        v_dual_add_f32 v116, s60, v116 :: v_dual_add_f32 v117, s60, v117
        v_dual_add_f32 v118, s60, v118 :: v_dual_add_f32 v119, s60, v119
        v_dual_add_f32 v120, s60, v120 :: v_dual_add_f32 v121, s60, v121
        v_dual_add_f32 v122, s60, v122 :: v_dual_add_f32 v123, s60, v123
        v_dual_add_f32 v124, s60, v124 :: v_dual_add_f32 v125, s60, v125
        v_dual_add_f32 v126, s60, v126 :: v_dual_add_f32 v127, s60, v127
        v_perm_b32 v28, v113, v112, 0x0c0c0501
        v_perm_b32 v29, v115, v114, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v117, v116, 0x0c0c0501
        v_perm_b32 v29, v119, v118, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v121, v120, 0x0c0c0501
        v_perm_b32 v29, v123, v122, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v125, v124, 0x0c0c0501
        v_perm_b32 v29, v127, v126, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v113, v112, 0x0c0c0400
        v_perm_b32 v29, v115, v114, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v117, v116, 0x0c0c0400
        v_perm_b32 v29, v119, v118, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v121, v120, 0x0c0c0400
        v_perm_b32 v29, v123, v122, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v125, v124, 0x0c0c0400
        v_perm_b32 v29, v127, v126, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[6:7] offset:3328
        global_store_dwordx4 v6, v[20:23], s[6:7] offset:3840
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[6:7] offset:3264
        s_mov_b32 exec_lo, -1
        s_endpgm
