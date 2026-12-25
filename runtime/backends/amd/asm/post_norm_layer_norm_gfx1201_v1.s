// =============================================================================
// File: post_norm_layer_norm_gfx1201_v1.s
// Description: gfx1201 post-norm LayerNorm over rows of f32, a lane a row: the row's sum and its sum of squared deviations from +0 in ascending order, the mean, variance and quotient correctly rounded divisions, the correctly rounded square root, then the scale and the bias, every operation separately rounded, denormals kept; the graph LayerNorm's values bit for bit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj post_norm_layer_norm_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] x, s[8:9] scale, s[10:11] bias, s12 rows, s13 n, s14 f32(n), s15 epsilon
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // v1 = the lane's row; a lane past the rows is off
        s_lshl_b32 s16, ttmp9, 5
        v_add_nc_u32 v1, s16, v0
        v_cmp_gt_u32 vcc_lo, s12, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        // v2 = the row's byte offset, s23 = the row's bytes, s25 = its last step's offset
        s_lshl_b32 s23, s13, 2
        s_sub_u32 s25, s23, 128
        v_mul_lo_u32 v2, v1, s23
        // pass 1: v10 = the row's sum from +0, in ascending order
        v_mov_b32 v10, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
        s_min_u32 s24, s21, s25
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[32:35], v3, s[6:7] offset:0
        global_load_b128 v[36:39], v3, s[6:7] offset:16
        global_load_b128 v[40:43], v3, s[6:7] offset:32
        global_load_b128 v[44:47], v3, s[6:7] offset:48
        global_load_b128 v[48:51], v3, s[6:7] offset:64
        global_load_b128 v[52:55], v3, s[6:7] offset:80
        global_load_b128 v[56:59], v3, s[6:7] offset:96
        global_load_b128 v[60:63], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[64:67], v3, s[6:7] offset:0
        global_load_b128 v[68:71], v3, s[6:7] offset:16
        global_load_b128 v[72:75], v3, s[6:7] offset:32
        global_load_b128 v[76:79], v3, s[6:7] offset:48
        global_load_b128 v[80:83], v3, s[6:7] offset:64
        global_load_b128 v[84:87], v3, s[6:7] offset:80
        global_load_b128 v[88:91], v3, s[6:7] offset:96
        global_load_b128 v[92:95], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[96:99], v3, s[6:7] offset:0
        global_load_b128 v[100:103], v3, s[6:7] offset:16
        global_load_b128 v[104:107], v3, s[6:7] offset:32
        global_load_b128 v[108:111], v3, s[6:7] offset:48
        global_load_b128 v[112:115], v3, s[6:7] offset:64
        global_load_b128 v[116:119], v3, s[6:7] offset:80
        global_load_b128 v[120:123], v3, s[6:7] offset:96
        global_load_b128 v[124:127], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
.Lpass0:
        s_wait_loadcnt 0x10
        v_add_f32 v10, v10, v32
        v_add_f32 v10, v10, v33
        v_add_f32 v10, v10, v34
        v_add_f32 v10, v10, v35
        v_add_f32 v10, v10, v36
        v_add_f32 v10, v10, v37
        v_add_f32 v10, v10, v38
        v_add_f32 v10, v10, v39
        v_add_f32 v10, v10, v40
        v_add_f32 v10, v10, v41
        v_add_f32 v10, v10, v42
        v_add_f32 v10, v10, v43
        v_add_f32 v10, v10, v44
        v_add_f32 v10, v10, v45
        v_add_f32 v10, v10, v46
        v_add_f32 v10, v10, v47
        v_add_f32 v10, v10, v48
        v_add_f32 v10, v10, v49
        v_add_f32 v10, v10, v50
        v_add_f32 v10, v10, v51
        v_add_f32 v10, v10, v52
        v_add_f32 v10, v10, v53
        v_add_f32 v10, v10, v54
        v_add_f32 v10, v10, v55
        v_add_f32 v10, v10, v56
        v_add_f32 v10, v10, v57
        v_add_f32 v10, v10, v58
        v_add_f32 v10, v10, v59
        v_add_f32 v10, v10, v60
        v_add_f32 v10, v10, v61
        v_add_f32 v10, v10, v62
        v_add_f32 v10, v10, v63
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[128:131], v3, s[6:7] offset:0
        global_load_b128 v[132:135], v3, s[6:7] offset:16
        global_load_b128 v[136:139], v3, s[6:7] offset:32
        global_load_b128 v[140:143], v3, s[6:7] offset:48
        global_load_b128 v[144:147], v3, s[6:7] offset:64
        global_load_b128 v[148:151], v3, s[6:7] offset:80
        global_load_b128 v[152:155], v3, s[6:7] offset:96
        global_load_b128 v[156:159], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_wait_loadcnt 0x10
        v_add_f32 v10, v10, v64
        v_add_f32 v10, v10, v65
        v_add_f32 v10, v10, v66
        v_add_f32 v10, v10, v67
        v_add_f32 v10, v10, v68
        v_add_f32 v10, v10, v69
        v_add_f32 v10, v10, v70
        v_add_f32 v10, v10, v71
        v_add_f32 v10, v10, v72
        v_add_f32 v10, v10, v73
        v_add_f32 v10, v10, v74
        v_add_f32 v10, v10, v75
        v_add_f32 v10, v10, v76
        v_add_f32 v10, v10, v77
        v_add_f32 v10, v10, v78
        v_add_f32 v10, v10, v79
        v_add_f32 v10, v10, v80
        v_add_f32 v10, v10, v81
        v_add_f32 v10, v10, v82
        v_add_f32 v10, v10, v83
        v_add_f32 v10, v10, v84
        v_add_f32 v10, v10, v85
        v_add_f32 v10, v10, v86
        v_add_f32 v10, v10, v87
        v_add_f32 v10, v10, v88
        v_add_f32 v10, v10, v89
        v_add_f32 v10, v10, v90
        v_add_f32 v10, v10, v91
        v_add_f32 v10, v10, v92
        v_add_f32 v10, v10, v93
        v_add_f32 v10, v10, v94
        v_add_f32 v10, v10, v95
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[32:35], v3, s[6:7] offset:0
        global_load_b128 v[36:39], v3, s[6:7] offset:16
        global_load_b128 v[40:43], v3, s[6:7] offset:32
        global_load_b128 v[44:47], v3, s[6:7] offset:48
        global_load_b128 v[48:51], v3, s[6:7] offset:64
        global_load_b128 v[52:55], v3, s[6:7] offset:80
        global_load_b128 v[56:59], v3, s[6:7] offset:96
        global_load_b128 v[60:63], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_wait_loadcnt 0x10
        v_add_f32 v10, v10, v96
        v_add_f32 v10, v10, v97
        v_add_f32 v10, v10, v98
        v_add_f32 v10, v10, v99
        v_add_f32 v10, v10, v100
        v_add_f32 v10, v10, v101
        v_add_f32 v10, v10, v102
        v_add_f32 v10, v10, v103
        v_add_f32 v10, v10, v104
        v_add_f32 v10, v10, v105
        v_add_f32 v10, v10, v106
        v_add_f32 v10, v10, v107
        v_add_f32 v10, v10, v108
        v_add_f32 v10, v10, v109
        v_add_f32 v10, v10, v110
        v_add_f32 v10, v10, v111
        v_add_f32 v10, v10, v112
        v_add_f32 v10, v10, v113
        v_add_f32 v10, v10, v114
        v_add_f32 v10, v10, v115
        v_add_f32 v10, v10, v116
        v_add_f32 v10, v10, v117
        v_add_f32 v10, v10, v118
        v_add_f32 v10, v10, v119
        v_add_f32 v10, v10, v120
        v_add_f32 v10, v10, v121
        v_add_f32 v10, v10, v122
        v_add_f32 v10, v10, v123
        v_add_f32 v10, v10, v124
        v_add_f32 v10, v10, v125
        v_add_f32 v10, v10, v126
        v_add_f32 v10, v10, v127
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[64:67], v3, s[6:7] offset:0
        global_load_b128 v[68:71], v3, s[6:7] offset:16
        global_load_b128 v[72:75], v3, s[6:7] offset:32
        global_load_b128 v[76:79], v3, s[6:7] offset:48
        global_load_b128 v[80:83], v3, s[6:7] offset:64
        global_load_b128 v[84:87], v3, s[6:7] offset:80
        global_load_b128 v[88:91], v3, s[6:7] offset:96
        global_load_b128 v[92:95], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_wait_loadcnt 0x10
        v_add_f32 v10, v10, v128
        v_add_f32 v10, v10, v129
        v_add_f32 v10, v10, v130
        v_add_f32 v10, v10, v131
        v_add_f32 v10, v10, v132
        v_add_f32 v10, v10, v133
        v_add_f32 v10, v10, v134
        v_add_f32 v10, v10, v135
        v_add_f32 v10, v10, v136
        v_add_f32 v10, v10, v137
        v_add_f32 v10, v10, v138
        v_add_f32 v10, v10, v139
        v_add_f32 v10, v10, v140
        v_add_f32 v10, v10, v141
        v_add_f32 v10, v10, v142
        v_add_f32 v10, v10, v143
        v_add_f32 v10, v10, v144
        v_add_f32 v10, v10, v145
        v_add_f32 v10, v10, v146
        v_add_f32 v10, v10, v147
        v_add_f32 v10, v10, v148
        v_add_f32 v10, v10, v149
        v_add_f32 v10, v10, v150
        v_add_f32 v10, v10, v151
        v_add_f32 v10, v10, v152
        v_add_f32 v10, v10, v153
        v_add_f32 v10, v10, v154
        v_add_f32 v10, v10, v155
        v_add_f32 v10, v10, v156
        v_add_f32 v10, v10, v157
        v_add_f32 v10, v10, v158
        v_add_f32 v10, v10, v159
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[96:99], v3, s[6:7] offset:0
        global_load_b128 v[100:103], v3, s[6:7] offset:16
        global_load_b128 v[104:107], v3, s[6:7] offset:32
        global_load_b128 v[108:111], v3, s[6:7] offset:48
        global_load_b128 v[112:115], v3, s[6:7] offset:64
        global_load_b128 v[116:119], v3, s[6:7] offset:80
        global_load_b128 v[120:123], v3, s[6:7] offset:96
        global_load_b128 v[124:127], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_cmp_lt_u32 s22, s23
        s_cbranch_scc1 .Lpass0
        s_wait_loadcnt 0x0
        // v11 = mean = sum / f32(n), correctly rounded; s34 its NaN mask
        v_mov_b32 v12, s14
        v_div_scale_f32 v13, null, v12, v12, v10
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v10, v12, v10
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v11, v13, v12, v10
        v_cmp_u_f32_e64 s34, v11, v11
        // pass 2: v18 = the sum of d * d from +0, d = x - mean, each operation rounded
        v_mov_b32 v18, 0
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[32:35], v3, s[6:7] offset:0
        global_load_b128 v[36:39], v3, s[6:7] offset:16
        global_load_b128 v[40:43], v3, s[6:7] offset:32
        global_load_b128 v[44:47], v3, s[6:7] offset:48
        global_load_b128 v[48:51], v3, s[6:7] offset:64
        global_load_b128 v[52:55], v3, s[6:7] offset:80
        global_load_b128 v[56:59], v3, s[6:7] offset:96
        global_load_b128 v[60:63], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[64:67], v3, s[6:7] offset:0
        global_load_b128 v[68:71], v3, s[6:7] offset:16
        global_load_b128 v[72:75], v3, s[6:7] offset:32
        global_load_b128 v[76:79], v3, s[6:7] offset:48
        global_load_b128 v[80:83], v3, s[6:7] offset:64
        global_load_b128 v[84:87], v3, s[6:7] offset:80
        global_load_b128 v[88:91], v3, s[6:7] offset:96
        global_load_b128 v[92:95], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[96:99], v3, s[6:7] offset:0
        global_load_b128 v[100:103], v3, s[6:7] offset:16
        global_load_b128 v[104:107], v3, s[6:7] offset:32
        global_load_b128 v[108:111], v3, s[6:7] offset:48
        global_load_b128 v[112:115], v3, s[6:7] offset:64
        global_load_b128 v[116:119], v3, s[6:7] offset:80
        global_load_b128 v[120:123], v3, s[6:7] offset:96
        global_load_b128 v[124:127], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
.Lpass1:
        s_wait_loadcnt 0x10
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lstep1_32_nan
        v_sub_f32 v160, v32, v11
        v_sub_f32 v161, v33, v11
        v_sub_f32 v162, v34, v11
        v_sub_f32 v163, v35, v11
        v_sub_f32 v164, v36, v11
        v_sub_f32 v165, v37, v11
        v_sub_f32 v166, v38, v11
        v_sub_f32 v167, v39, v11
        v_sub_f32 v168, v40, v11
        v_sub_f32 v169, v41, v11
        v_sub_f32 v170, v42, v11
        v_sub_f32 v171, v43, v11
        v_sub_f32 v172, v44, v11
        v_sub_f32 v173, v45, v11
        v_sub_f32 v174, v46, v11
        v_sub_f32 v175, v47, v11
        v_sub_f32 v176, v48, v11
        v_sub_f32 v177, v49, v11
        v_sub_f32 v178, v50, v11
        v_sub_f32 v179, v51, v11
        v_sub_f32 v180, v52, v11
        v_sub_f32 v181, v53, v11
        v_sub_f32 v182, v54, v11
        v_sub_f32 v183, v55, v11
        v_sub_f32 v184, v56, v11
        v_sub_f32 v185, v57, v11
        v_sub_f32 v186, v58, v11
        v_sub_f32 v187, v59, v11
        v_sub_f32 v188, v60, v11
        v_sub_f32 v189, v61, v11
        v_sub_f32 v190, v62, v11
        v_sub_f32 v191, v63, v11
        v_mul_f32 v160, v160, v160
        v_mul_f32 v161, v161, v161
        v_mul_f32 v162, v162, v162
        v_mul_f32 v163, v163, v163
        v_mul_f32 v164, v164, v164
        v_mul_f32 v165, v165, v165
        v_mul_f32 v166, v166, v166
        v_mul_f32 v167, v167, v167
        v_mul_f32 v168, v168, v168
        v_mul_f32 v169, v169, v169
        v_mul_f32 v170, v170, v170
        v_mul_f32 v171, v171, v171
        v_mul_f32 v172, v172, v172
        v_mul_f32 v173, v173, v173
        v_mul_f32 v174, v174, v174
        v_mul_f32 v175, v175, v175
        v_mul_f32 v176, v176, v176
        v_mul_f32 v177, v177, v177
        v_mul_f32 v178, v178, v178
        v_mul_f32 v179, v179, v179
        v_mul_f32 v180, v180, v180
        v_mul_f32 v181, v181, v181
        v_mul_f32 v182, v182, v182
        v_mul_f32 v183, v183, v183
        v_mul_f32 v184, v184, v184
        v_mul_f32 v185, v185, v185
        v_mul_f32 v186, v186, v186
        v_mul_f32 v187, v187, v187
        v_mul_f32 v188, v188, v188
        v_mul_f32 v189, v189, v189
        v_mul_f32 v190, v190, v190
        v_mul_f32 v191, v191, v191
        v_add_f32 v18, v18, v160
        v_add_f32 v18, v18, v161
        v_add_f32 v18, v18, v162
        v_add_f32 v18, v18, v163
        v_add_f32 v18, v18, v164
        v_add_f32 v18, v18, v165
        v_add_f32 v18, v18, v166
        v_add_f32 v18, v18, v167
        v_add_f32 v18, v18, v168
        v_add_f32 v18, v18, v169
        v_add_f32 v18, v18, v170
        v_add_f32 v18, v18, v171
        v_add_f32 v18, v18, v172
        v_add_f32 v18, v18, v173
        v_add_f32 v18, v18, v174
        v_add_f32 v18, v18, v175
        v_add_f32 v18, v18, v176
        v_add_f32 v18, v18, v177
        v_add_f32 v18, v18, v178
        v_add_f32 v18, v18, v179
        v_add_f32 v18, v18, v180
        v_add_f32 v18, v18, v181
        v_add_f32 v18, v18, v182
        v_add_f32 v18, v18, v183
        v_add_f32 v18, v18, v184
        v_add_f32 v18, v18, v185
        v_add_f32 v18, v18, v186
        v_add_f32 v18, v18, v187
        v_add_f32 v18, v18, v188
        v_add_f32 v18, v18, v189
        v_add_f32 v18, v18, v190
        v_add_f32 v18, v18, v191
        s_branch .Lstep1_32_done
.Lstep1_32_nan:
        v_sub_f32 v5, v32, v11
        v_cmp_o_f32_e64 s35, v32, v32
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v33, v11
        v_cmp_o_f32_e64 s35, v33, v33
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v34, v11
        v_cmp_o_f32_e64 s35, v34, v34
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v35, v11
        v_cmp_o_f32_e64 s35, v35, v35
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v36, v11
        v_cmp_o_f32_e64 s35, v36, v36
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v37, v11
        v_cmp_o_f32_e64 s35, v37, v37
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v38, v11
        v_cmp_o_f32_e64 s35, v38, v38
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v39, v11
        v_cmp_o_f32_e64 s35, v39, v39
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v40, v11
        v_cmp_o_f32_e64 s35, v40, v40
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v41, v11
        v_cmp_o_f32_e64 s35, v41, v41
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v42, v11
        v_cmp_o_f32_e64 s35, v42, v42
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v43, v11
        v_cmp_o_f32_e64 s35, v43, v43
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v44, v11
        v_cmp_o_f32_e64 s35, v44, v44
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v45, v11
        v_cmp_o_f32_e64 s35, v45, v45
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v46, v11
        v_cmp_o_f32_e64 s35, v46, v46
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v47, v11
        v_cmp_o_f32_e64 s35, v47, v47
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v48, v11
        v_cmp_o_f32_e64 s35, v48, v48
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v49, v11
        v_cmp_o_f32_e64 s35, v49, v49
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v50, v11
        v_cmp_o_f32_e64 s35, v50, v50
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v51, v11
        v_cmp_o_f32_e64 s35, v51, v51
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v52, v11
        v_cmp_o_f32_e64 s35, v52, v52
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v53, v11
        v_cmp_o_f32_e64 s35, v53, v53
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v54, v11
        v_cmp_o_f32_e64 s35, v54, v54
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v55, v11
        v_cmp_o_f32_e64 s35, v55, v55
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v56, v11
        v_cmp_o_f32_e64 s35, v56, v56
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v57, v11
        v_cmp_o_f32_e64 s35, v57, v57
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v58, v11
        v_cmp_o_f32_e64 s35, v58, v58
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v59, v11
        v_cmp_o_f32_e64 s35, v59, v59
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v60, v11
        v_cmp_o_f32_e64 s35, v60, v60
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v61, v11
        v_cmp_o_f32_e64 s35, v61, v61
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v62, v11
        v_cmp_o_f32_e64 s35, v62, v62
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v63, v11
        v_cmp_o_f32_e64 s35, v63, v63
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
.Lstep1_32_done:
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[128:131], v3, s[6:7] offset:0
        global_load_b128 v[132:135], v3, s[6:7] offset:16
        global_load_b128 v[136:139], v3, s[6:7] offset:32
        global_load_b128 v[140:143], v3, s[6:7] offset:48
        global_load_b128 v[144:147], v3, s[6:7] offset:64
        global_load_b128 v[148:151], v3, s[6:7] offset:80
        global_load_b128 v[152:155], v3, s[6:7] offset:96
        global_load_b128 v[156:159], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_wait_loadcnt 0x10
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lstep1_64_nan
        v_sub_f32 v160, v64, v11
        v_sub_f32 v161, v65, v11
        v_sub_f32 v162, v66, v11
        v_sub_f32 v163, v67, v11
        v_sub_f32 v164, v68, v11
        v_sub_f32 v165, v69, v11
        v_sub_f32 v166, v70, v11
        v_sub_f32 v167, v71, v11
        v_sub_f32 v168, v72, v11
        v_sub_f32 v169, v73, v11
        v_sub_f32 v170, v74, v11
        v_sub_f32 v171, v75, v11
        v_sub_f32 v172, v76, v11
        v_sub_f32 v173, v77, v11
        v_sub_f32 v174, v78, v11
        v_sub_f32 v175, v79, v11
        v_sub_f32 v176, v80, v11
        v_sub_f32 v177, v81, v11
        v_sub_f32 v178, v82, v11
        v_sub_f32 v179, v83, v11
        v_sub_f32 v180, v84, v11
        v_sub_f32 v181, v85, v11
        v_sub_f32 v182, v86, v11
        v_sub_f32 v183, v87, v11
        v_sub_f32 v184, v88, v11
        v_sub_f32 v185, v89, v11
        v_sub_f32 v186, v90, v11
        v_sub_f32 v187, v91, v11
        v_sub_f32 v188, v92, v11
        v_sub_f32 v189, v93, v11
        v_sub_f32 v190, v94, v11
        v_sub_f32 v191, v95, v11
        v_mul_f32 v160, v160, v160
        v_mul_f32 v161, v161, v161
        v_mul_f32 v162, v162, v162
        v_mul_f32 v163, v163, v163
        v_mul_f32 v164, v164, v164
        v_mul_f32 v165, v165, v165
        v_mul_f32 v166, v166, v166
        v_mul_f32 v167, v167, v167
        v_mul_f32 v168, v168, v168
        v_mul_f32 v169, v169, v169
        v_mul_f32 v170, v170, v170
        v_mul_f32 v171, v171, v171
        v_mul_f32 v172, v172, v172
        v_mul_f32 v173, v173, v173
        v_mul_f32 v174, v174, v174
        v_mul_f32 v175, v175, v175
        v_mul_f32 v176, v176, v176
        v_mul_f32 v177, v177, v177
        v_mul_f32 v178, v178, v178
        v_mul_f32 v179, v179, v179
        v_mul_f32 v180, v180, v180
        v_mul_f32 v181, v181, v181
        v_mul_f32 v182, v182, v182
        v_mul_f32 v183, v183, v183
        v_mul_f32 v184, v184, v184
        v_mul_f32 v185, v185, v185
        v_mul_f32 v186, v186, v186
        v_mul_f32 v187, v187, v187
        v_mul_f32 v188, v188, v188
        v_mul_f32 v189, v189, v189
        v_mul_f32 v190, v190, v190
        v_mul_f32 v191, v191, v191
        v_add_f32 v18, v18, v160
        v_add_f32 v18, v18, v161
        v_add_f32 v18, v18, v162
        v_add_f32 v18, v18, v163
        v_add_f32 v18, v18, v164
        v_add_f32 v18, v18, v165
        v_add_f32 v18, v18, v166
        v_add_f32 v18, v18, v167
        v_add_f32 v18, v18, v168
        v_add_f32 v18, v18, v169
        v_add_f32 v18, v18, v170
        v_add_f32 v18, v18, v171
        v_add_f32 v18, v18, v172
        v_add_f32 v18, v18, v173
        v_add_f32 v18, v18, v174
        v_add_f32 v18, v18, v175
        v_add_f32 v18, v18, v176
        v_add_f32 v18, v18, v177
        v_add_f32 v18, v18, v178
        v_add_f32 v18, v18, v179
        v_add_f32 v18, v18, v180
        v_add_f32 v18, v18, v181
        v_add_f32 v18, v18, v182
        v_add_f32 v18, v18, v183
        v_add_f32 v18, v18, v184
        v_add_f32 v18, v18, v185
        v_add_f32 v18, v18, v186
        v_add_f32 v18, v18, v187
        v_add_f32 v18, v18, v188
        v_add_f32 v18, v18, v189
        v_add_f32 v18, v18, v190
        v_add_f32 v18, v18, v191
        s_branch .Lstep1_64_done
.Lstep1_64_nan:
        v_sub_f32 v5, v64, v11
        v_cmp_o_f32_e64 s35, v64, v64
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v65, v11
        v_cmp_o_f32_e64 s35, v65, v65
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v66, v11
        v_cmp_o_f32_e64 s35, v66, v66
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v67, v11
        v_cmp_o_f32_e64 s35, v67, v67
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v68, v11
        v_cmp_o_f32_e64 s35, v68, v68
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v69, v11
        v_cmp_o_f32_e64 s35, v69, v69
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v70, v11
        v_cmp_o_f32_e64 s35, v70, v70
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v71, v11
        v_cmp_o_f32_e64 s35, v71, v71
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v72, v11
        v_cmp_o_f32_e64 s35, v72, v72
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v73, v11
        v_cmp_o_f32_e64 s35, v73, v73
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v74, v11
        v_cmp_o_f32_e64 s35, v74, v74
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v75, v11
        v_cmp_o_f32_e64 s35, v75, v75
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v76, v11
        v_cmp_o_f32_e64 s35, v76, v76
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v77, v11
        v_cmp_o_f32_e64 s35, v77, v77
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v78, v11
        v_cmp_o_f32_e64 s35, v78, v78
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v79, v11
        v_cmp_o_f32_e64 s35, v79, v79
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v80, v11
        v_cmp_o_f32_e64 s35, v80, v80
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v81, v11
        v_cmp_o_f32_e64 s35, v81, v81
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v82, v11
        v_cmp_o_f32_e64 s35, v82, v82
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v83, v11
        v_cmp_o_f32_e64 s35, v83, v83
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v84, v11
        v_cmp_o_f32_e64 s35, v84, v84
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v85, v11
        v_cmp_o_f32_e64 s35, v85, v85
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v86, v11
        v_cmp_o_f32_e64 s35, v86, v86
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v87, v11
        v_cmp_o_f32_e64 s35, v87, v87
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v88, v11
        v_cmp_o_f32_e64 s35, v88, v88
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v89, v11
        v_cmp_o_f32_e64 s35, v89, v89
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v90, v11
        v_cmp_o_f32_e64 s35, v90, v90
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v91, v11
        v_cmp_o_f32_e64 s35, v91, v91
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v92, v11
        v_cmp_o_f32_e64 s35, v92, v92
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v93, v11
        v_cmp_o_f32_e64 s35, v93, v93
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v94, v11
        v_cmp_o_f32_e64 s35, v94, v94
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v95, v11
        v_cmp_o_f32_e64 s35, v95, v95
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
.Lstep1_64_done:
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[32:35], v3, s[6:7] offset:0
        global_load_b128 v[36:39], v3, s[6:7] offset:16
        global_load_b128 v[40:43], v3, s[6:7] offset:32
        global_load_b128 v[44:47], v3, s[6:7] offset:48
        global_load_b128 v[48:51], v3, s[6:7] offset:64
        global_load_b128 v[52:55], v3, s[6:7] offset:80
        global_load_b128 v[56:59], v3, s[6:7] offset:96
        global_load_b128 v[60:63], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_wait_loadcnt 0x10
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lstep1_96_nan
        v_sub_f32 v160, v96, v11
        v_sub_f32 v161, v97, v11
        v_sub_f32 v162, v98, v11
        v_sub_f32 v163, v99, v11
        v_sub_f32 v164, v100, v11
        v_sub_f32 v165, v101, v11
        v_sub_f32 v166, v102, v11
        v_sub_f32 v167, v103, v11
        v_sub_f32 v168, v104, v11
        v_sub_f32 v169, v105, v11
        v_sub_f32 v170, v106, v11
        v_sub_f32 v171, v107, v11
        v_sub_f32 v172, v108, v11
        v_sub_f32 v173, v109, v11
        v_sub_f32 v174, v110, v11
        v_sub_f32 v175, v111, v11
        v_sub_f32 v176, v112, v11
        v_sub_f32 v177, v113, v11
        v_sub_f32 v178, v114, v11
        v_sub_f32 v179, v115, v11
        v_sub_f32 v180, v116, v11
        v_sub_f32 v181, v117, v11
        v_sub_f32 v182, v118, v11
        v_sub_f32 v183, v119, v11
        v_sub_f32 v184, v120, v11
        v_sub_f32 v185, v121, v11
        v_sub_f32 v186, v122, v11
        v_sub_f32 v187, v123, v11
        v_sub_f32 v188, v124, v11
        v_sub_f32 v189, v125, v11
        v_sub_f32 v190, v126, v11
        v_sub_f32 v191, v127, v11
        v_mul_f32 v160, v160, v160
        v_mul_f32 v161, v161, v161
        v_mul_f32 v162, v162, v162
        v_mul_f32 v163, v163, v163
        v_mul_f32 v164, v164, v164
        v_mul_f32 v165, v165, v165
        v_mul_f32 v166, v166, v166
        v_mul_f32 v167, v167, v167
        v_mul_f32 v168, v168, v168
        v_mul_f32 v169, v169, v169
        v_mul_f32 v170, v170, v170
        v_mul_f32 v171, v171, v171
        v_mul_f32 v172, v172, v172
        v_mul_f32 v173, v173, v173
        v_mul_f32 v174, v174, v174
        v_mul_f32 v175, v175, v175
        v_mul_f32 v176, v176, v176
        v_mul_f32 v177, v177, v177
        v_mul_f32 v178, v178, v178
        v_mul_f32 v179, v179, v179
        v_mul_f32 v180, v180, v180
        v_mul_f32 v181, v181, v181
        v_mul_f32 v182, v182, v182
        v_mul_f32 v183, v183, v183
        v_mul_f32 v184, v184, v184
        v_mul_f32 v185, v185, v185
        v_mul_f32 v186, v186, v186
        v_mul_f32 v187, v187, v187
        v_mul_f32 v188, v188, v188
        v_mul_f32 v189, v189, v189
        v_mul_f32 v190, v190, v190
        v_mul_f32 v191, v191, v191
        v_add_f32 v18, v18, v160
        v_add_f32 v18, v18, v161
        v_add_f32 v18, v18, v162
        v_add_f32 v18, v18, v163
        v_add_f32 v18, v18, v164
        v_add_f32 v18, v18, v165
        v_add_f32 v18, v18, v166
        v_add_f32 v18, v18, v167
        v_add_f32 v18, v18, v168
        v_add_f32 v18, v18, v169
        v_add_f32 v18, v18, v170
        v_add_f32 v18, v18, v171
        v_add_f32 v18, v18, v172
        v_add_f32 v18, v18, v173
        v_add_f32 v18, v18, v174
        v_add_f32 v18, v18, v175
        v_add_f32 v18, v18, v176
        v_add_f32 v18, v18, v177
        v_add_f32 v18, v18, v178
        v_add_f32 v18, v18, v179
        v_add_f32 v18, v18, v180
        v_add_f32 v18, v18, v181
        v_add_f32 v18, v18, v182
        v_add_f32 v18, v18, v183
        v_add_f32 v18, v18, v184
        v_add_f32 v18, v18, v185
        v_add_f32 v18, v18, v186
        v_add_f32 v18, v18, v187
        v_add_f32 v18, v18, v188
        v_add_f32 v18, v18, v189
        v_add_f32 v18, v18, v190
        v_add_f32 v18, v18, v191
        s_branch .Lstep1_96_done
.Lstep1_96_nan:
        v_sub_f32 v5, v96, v11
        v_cmp_o_f32_e64 s35, v96, v96
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v97, v11
        v_cmp_o_f32_e64 s35, v97, v97
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v98, v11
        v_cmp_o_f32_e64 s35, v98, v98
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v99, v11
        v_cmp_o_f32_e64 s35, v99, v99
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v100, v11
        v_cmp_o_f32_e64 s35, v100, v100
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v101, v11
        v_cmp_o_f32_e64 s35, v101, v101
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v102, v11
        v_cmp_o_f32_e64 s35, v102, v102
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v103, v11
        v_cmp_o_f32_e64 s35, v103, v103
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v104, v11
        v_cmp_o_f32_e64 s35, v104, v104
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v105, v11
        v_cmp_o_f32_e64 s35, v105, v105
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v106, v11
        v_cmp_o_f32_e64 s35, v106, v106
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v107, v11
        v_cmp_o_f32_e64 s35, v107, v107
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v108, v11
        v_cmp_o_f32_e64 s35, v108, v108
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v109, v11
        v_cmp_o_f32_e64 s35, v109, v109
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v110, v11
        v_cmp_o_f32_e64 s35, v110, v110
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v111, v11
        v_cmp_o_f32_e64 s35, v111, v111
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v112, v11
        v_cmp_o_f32_e64 s35, v112, v112
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v113, v11
        v_cmp_o_f32_e64 s35, v113, v113
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v114, v11
        v_cmp_o_f32_e64 s35, v114, v114
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v115, v11
        v_cmp_o_f32_e64 s35, v115, v115
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v116, v11
        v_cmp_o_f32_e64 s35, v116, v116
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v117, v11
        v_cmp_o_f32_e64 s35, v117, v117
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v118, v11
        v_cmp_o_f32_e64 s35, v118, v118
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v119, v11
        v_cmp_o_f32_e64 s35, v119, v119
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v120, v11
        v_cmp_o_f32_e64 s35, v120, v120
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v121, v11
        v_cmp_o_f32_e64 s35, v121, v121
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v122, v11
        v_cmp_o_f32_e64 s35, v122, v122
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v123, v11
        v_cmp_o_f32_e64 s35, v123, v123
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v124, v11
        v_cmp_o_f32_e64 s35, v124, v124
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v125, v11
        v_cmp_o_f32_e64 s35, v125, v125
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v126, v11
        v_cmp_o_f32_e64 s35, v126, v126
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v127, v11
        v_cmp_o_f32_e64 s35, v127, v127
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
.Lstep1_96_done:
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[64:67], v3, s[6:7] offset:0
        global_load_b128 v[68:71], v3, s[6:7] offset:16
        global_load_b128 v[72:75], v3, s[6:7] offset:32
        global_load_b128 v[76:79], v3, s[6:7] offset:48
        global_load_b128 v[80:83], v3, s[6:7] offset:64
        global_load_b128 v[84:87], v3, s[6:7] offset:80
        global_load_b128 v[88:91], v3, s[6:7] offset:96
        global_load_b128 v[92:95], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_wait_loadcnt 0x10
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lstep1_128_nan
        v_sub_f32 v160, v128, v11
        v_sub_f32 v161, v129, v11
        v_sub_f32 v162, v130, v11
        v_sub_f32 v163, v131, v11
        v_sub_f32 v164, v132, v11
        v_sub_f32 v165, v133, v11
        v_sub_f32 v166, v134, v11
        v_sub_f32 v167, v135, v11
        v_sub_f32 v168, v136, v11
        v_sub_f32 v169, v137, v11
        v_sub_f32 v170, v138, v11
        v_sub_f32 v171, v139, v11
        v_sub_f32 v172, v140, v11
        v_sub_f32 v173, v141, v11
        v_sub_f32 v174, v142, v11
        v_sub_f32 v175, v143, v11
        v_sub_f32 v176, v144, v11
        v_sub_f32 v177, v145, v11
        v_sub_f32 v178, v146, v11
        v_sub_f32 v179, v147, v11
        v_sub_f32 v180, v148, v11
        v_sub_f32 v181, v149, v11
        v_sub_f32 v182, v150, v11
        v_sub_f32 v183, v151, v11
        v_sub_f32 v184, v152, v11
        v_sub_f32 v185, v153, v11
        v_sub_f32 v186, v154, v11
        v_sub_f32 v187, v155, v11
        v_sub_f32 v188, v156, v11
        v_sub_f32 v189, v157, v11
        v_sub_f32 v190, v158, v11
        v_sub_f32 v191, v159, v11
        v_mul_f32 v160, v160, v160
        v_mul_f32 v161, v161, v161
        v_mul_f32 v162, v162, v162
        v_mul_f32 v163, v163, v163
        v_mul_f32 v164, v164, v164
        v_mul_f32 v165, v165, v165
        v_mul_f32 v166, v166, v166
        v_mul_f32 v167, v167, v167
        v_mul_f32 v168, v168, v168
        v_mul_f32 v169, v169, v169
        v_mul_f32 v170, v170, v170
        v_mul_f32 v171, v171, v171
        v_mul_f32 v172, v172, v172
        v_mul_f32 v173, v173, v173
        v_mul_f32 v174, v174, v174
        v_mul_f32 v175, v175, v175
        v_mul_f32 v176, v176, v176
        v_mul_f32 v177, v177, v177
        v_mul_f32 v178, v178, v178
        v_mul_f32 v179, v179, v179
        v_mul_f32 v180, v180, v180
        v_mul_f32 v181, v181, v181
        v_mul_f32 v182, v182, v182
        v_mul_f32 v183, v183, v183
        v_mul_f32 v184, v184, v184
        v_mul_f32 v185, v185, v185
        v_mul_f32 v186, v186, v186
        v_mul_f32 v187, v187, v187
        v_mul_f32 v188, v188, v188
        v_mul_f32 v189, v189, v189
        v_mul_f32 v190, v190, v190
        v_mul_f32 v191, v191, v191
        v_add_f32 v18, v18, v160
        v_add_f32 v18, v18, v161
        v_add_f32 v18, v18, v162
        v_add_f32 v18, v18, v163
        v_add_f32 v18, v18, v164
        v_add_f32 v18, v18, v165
        v_add_f32 v18, v18, v166
        v_add_f32 v18, v18, v167
        v_add_f32 v18, v18, v168
        v_add_f32 v18, v18, v169
        v_add_f32 v18, v18, v170
        v_add_f32 v18, v18, v171
        v_add_f32 v18, v18, v172
        v_add_f32 v18, v18, v173
        v_add_f32 v18, v18, v174
        v_add_f32 v18, v18, v175
        v_add_f32 v18, v18, v176
        v_add_f32 v18, v18, v177
        v_add_f32 v18, v18, v178
        v_add_f32 v18, v18, v179
        v_add_f32 v18, v18, v180
        v_add_f32 v18, v18, v181
        v_add_f32 v18, v18, v182
        v_add_f32 v18, v18, v183
        v_add_f32 v18, v18, v184
        v_add_f32 v18, v18, v185
        v_add_f32 v18, v18, v186
        v_add_f32 v18, v18, v187
        v_add_f32 v18, v18, v188
        v_add_f32 v18, v18, v189
        v_add_f32 v18, v18, v190
        v_add_f32 v18, v18, v191
        s_branch .Lstep1_128_done
.Lstep1_128_nan:
        v_sub_f32 v5, v128, v11
        v_cmp_o_f32_e64 s35, v128, v128
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v129, v11
        v_cmp_o_f32_e64 s35, v129, v129
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v130, v11
        v_cmp_o_f32_e64 s35, v130, v130
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v131, v11
        v_cmp_o_f32_e64 s35, v131, v131
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v132, v11
        v_cmp_o_f32_e64 s35, v132, v132
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v133, v11
        v_cmp_o_f32_e64 s35, v133, v133
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v134, v11
        v_cmp_o_f32_e64 s35, v134, v134
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v135, v11
        v_cmp_o_f32_e64 s35, v135, v135
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v136, v11
        v_cmp_o_f32_e64 s35, v136, v136
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v137, v11
        v_cmp_o_f32_e64 s35, v137, v137
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v138, v11
        v_cmp_o_f32_e64 s35, v138, v138
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v139, v11
        v_cmp_o_f32_e64 s35, v139, v139
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v140, v11
        v_cmp_o_f32_e64 s35, v140, v140
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v141, v11
        v_cmp_o_f32_e64 s35, v141, v141
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v142, v11
        v_cmp_o_f32_e64 s35, v142, v142
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v143, v11
        v_cmp_o_f32_e64 s35, v143, v143
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v144, v11
        v_cmp_o_f32_e64 s35, v144, v144
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v145, v11
        v_cmp_o_f32_e64 s35, v145, v145
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v146, v11
        v_cmp_o_f32_e64 s35, v146, v146
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v147, v11
        v_cmp_o_f32_e64 s35, v147, v147
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v148, v11
        v_cmp_o_f32_e64 s35, v148, v148
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v149, v11
        v_cmp_o_f32_e64 s35, v149, v149
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v150, v11
        v_cmp_o_f32_e64 s35, v150, v150
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v151, v11
        v_cmp_o_f32_e64 s35, v151, v151
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v152, v11
        v_cmp_o_f32_e64 s35, v152, v152
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v153, v11
        v_cmp_o_f32_e64 s35, v153, v153
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v154, v11
        v_cmp_o_f32_e64 s35, v154, v154
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v155, v11
        v_cmp_o_f32_e64 s35, v155, v155
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v156, v11
        v_cmp_o_f32_e64 s35, v156, v156
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v157, v11
        v_cmp_o_f32_e64 s35, v157, v157
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v158, v11
        v_cmp_o_f32_e64 s35, v158, v158
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
        v_sub_f32 v5, v159, v11
        v_cmp_o_f32_e64 s35, v159, v159
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_mul_f32 v5, v5, v5
        v_add_f32 v18, v18, v5
.Lstep1_128_done:
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[96:99], v3, s[6:7] offset:0
        global_load_b128 v[100:103], v3, s[6:7] offset:16
        global_load_b128 v[104:107], v3, s[6:7] offset:32
        global_load_b128 v[108:111], v3, s[6:7] offset:48
        global_load_b128 v[112:115], v3, s[6:7] offset:64
        global_load_b128 v[116:119], v3, s[6:7] offset:80
        global_load_b128 v[120:123], v3, s[6:7] offset:96
        global_load_b128 v[124:127], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_cmp_lt_u32 s22, s23
        s_cbranch_scc1 .Lpass1
        s_wait_loadcnt 0x0
        // v19 = root = sqrt(squares / f32(n) + epsilon), each step correctly rounded
        v_div_scale_f32 v13, null, v12, v12, v18
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v18, v12, v18
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v19, v13, v12, v18
        v_add_f32_e64 v19, v19, s15
        // sqrt: an argument below 2^-96 is scaled by 2^32 first
        v_cmp_gt_f32 vcc_lo, 0x0f800000, v19
        s_mov_b32 s36, vcc_lo
        v_mul_f32 v20, 0x4f800000, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v19, v20, vcc_lo
        // s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals
        v_sqrt_f32 v20, v19
        s_nop 1
        v_add_nc_u32 v21, -1, v20
        v_fma_f32 v23, -v21, v20, v19
        v_add_nc_u32 v22, 1, v20
        v_fma_f32 v24, -v22, v20, v19
        // s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s
        v_cmp_ge_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v21, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v24
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        // the scale undone where it was applied
        v_mul_f32 v21, 0x37800000, v20
        s_mov_b32 vcc_lo, s36
        s_wait_alu 0xfffe
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // a zero or +inf argument answers itself
        v_mov_b32 v21, 0x260
        v_cmp_class_f32 vcc_lo, v19, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v20, v19, vcc_lo
        // pass 3: y = f32(d / root) * scale[i] + bias[i]
        s_mov_b32 s21, 0
        s_mov_b32 s22, 0
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[32:35], v3, s[6:7] offset:0
        global_load_b128 v[36:39], v3, s[6:7] offset:16
        global_load_b128 v[40:43], v3, s[6:7] offset:32
        global_load_b128 v[44:47], v3, s[6:7] offset:48
        global_load_b128 v[48:51], v3, s[6:7] offset:64
        global_load_b128 v[52:55], v3, s[6:7] offset:80
        global_load_b128 v[56:59], v3, s[6:7] offset:96
        global_load_b128 v[60:63], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
.Lpass2:
        s_wait_loadcnt 0x0
        // the step's scale in s[40:71], its bias in s[72:103]
        s_load_b512 s[40:55], s[8:9], s22
        s_load_b512 s[56:71], s[8:9], s22 offset:0x40
        s_load_b512 s[72:87], s[10:11], s22
        s_load_b512 s[88:103], s[10:11], s22 offset:0x40
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lstep2_32_nan
        v_sub_f32 v32, v32, v11
        v_sub_f32 v33, v33, v11
        v_sub_f32 v34, v34, v11
        v_sub_f32 v35, v35, v11
        v_sub_f32 v36, v36, v11
        v_sub_f32 v37, v37, v11
        v_sub_f32 v38, v38, v11
        v_sub_f32 v39, v39, v11
        v_sub_f32 v40, v40, v11
        v_sub_f32 v41, v41, v11
        v_sub_f32 v42, v42, v11
        v_sub_f32 v43, v43, v11
        v_sub_f32 v44, v44, v11
        v_sub_f32 v45, v45, v11
        v_sub_f32 v46, v46, v11
        v_sub_f32 v47, v47, v11
        v_sub_f32 v48, v48, v11
        v_sub_f32 v49, v49, v11
        v_sub_f32 v50, v50, v11
        v_sub_f32 v51, v51, v11
        v_sub_f32 v52, v52, v11
        v_sub_f32 v53, v53, v11
        v_sub_f32 v54, v54, v11
        v_sub_f32 v55, v55, v11
        v_sub_f32 v56, v56, v11
        v_sub_f32 v57, v57, v11
        v_sub_f32 v58, v58, v11
        v_sub_f32 v59, v59, v11
        v_sub_f32 v60, v60, v11
        v_sub_f32 v61, v61, v11
        v_sub_f32 v62, v62, v11
        v_sub_f32 v63, v63, v11
        v_div_scale_f32 v160, null, v19, v19, v32
        v_div_scale_f32 v165, null, v19, v19, v33
        v_div_scale_f32 v170, null, v19, v19, v34
        v_div_scale_f32 v175, null, v19, v19, v35
        v_div_scale_f32 v180, null, v19, v19, v36
        v_div_scale_f32 v185, null, v19, v19, v37
        v_div_scale_f32 v190, null, v19, v19, v38
        v_div_scale_f32 v195, null, v19, v19, v39
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v32, v19, v32
        v_div_scale_f32 v167, s27, v33, v19, v33
        v_div_scale_f32 v172, s28, v34, v19, v34
        v_div_scale_f32 v177, s29, v35, v19, v35
        v_div_scale_f32 v182, s30, v36, v19, v36
        v_div_scale_f32 v187, s31, v37, v19, v37
        v_div_scale_f32 v192, s32, v38, v19, v38
        v_div_scale_f32 v197, s33, v39, v19, v39
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v32, v160, v19, v32
        v_div_fixup_f32 v33, v165, v19, v33
        v_div_fixup_f32 v34, v170, v19, v34
        v_div_fixup_f32 v35, v175, v19, v35
        v_div_fixup_f32 v36, v180, v19, v36
        v_div_fixup_f32 v37, v185, v19, v37
        v_div_fixup_f32 v38, v190, v19, v38
        v_div_fixup_f32 v39, v195, v19, v39
        v_div_scale_f32 v160, null, v19, v19, v40
        v_div_scale_f32 v165, null, v19, v19, v41
        v_div_scale_f32 v170, null, v19, v19, v42
        v_div_scale_f32 v175, null, v19, v19, v43
        v_div_scale_f32 v180, null, v19, v19, v44
        v_div_scale_f32 v185, null, v19, v19, v45
        v_div_scale_f32 v190, null, v19, v19, v46
        v_div_scale_f32 v195, null, v19, v19, v47
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v40, v19, v40
        v_div_scale_f32 v167, s27, v41, v19, v41
        v_div_scale_f32 v172, s28, v42, v19, v42
        v_div_scale_f32 v177, s29, v43, v19, v43
        v_div_scale_f32 v182, s30, v44, v19, v44
        v_div_scale_f32 v187, s31, v45, v19, v45
        v_div_scale_f32 v192, s32, v46, v19, v46
        v_div_scale_f32 v197, s33, v47, v19, v47
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v40, v160, v19, v40
        v_div_fixup_f32 v41, v165, v19, v41
        v_div_fixup_f32 v42, v170, v19, v42
        v_div_fixup_f32 v43, v175, v19, v43
        v_div_fixup_f32 v44, v180, v19, v44
        v_div_fixup_f32 v45, v185, v19, v45
        v_div_fixup_f32 v46, v190, v19, v46
        v_div_fixup_f32 v47, v195, v19, v47
        v_div_scale_f32 v160, null, v19, v19, v48
        v_div_scale_f32 v165, null, v19, v19, v49
        v_div_scale_f32 v170, null, v19, v19, v50
        v_div_scale_f32 v175, null, v19, v19, v51
        v_div_scale_f32 v180, null, v19, v19, v52
        v_div_scale_f32 v185, null, v19, v19, v53
        v_div_scale_f32 v190, null, v19, v19, v54
        v_div_scale_f32 v195, null, v19, v19, v55
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v48, v19, v48
        v_div_scale_f32 v167, s27, v49, v19, v49
        v_div_scale_f32 v172, s28, v50, v19, v50
        v_div_scale_f32 v177, s29, v51, v19, v51
        v_div_scale_f32 v182, s30, v52, v19, v52
        v_div_scale_f32 v187, s31, v53, v19, v53
        v_div_scale_f32 v192, s32, v54, v19, v54
        v_div_scale_f32 v197, s33, v55, v19, v55
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v48, v160, v19, v48
        v_div_fixup_f32 v49, v165, v19, v49
        v_div_fixup_f32 v50, v170, v19, v50
        v_div_fixup_f32 v51, v175, v19, v51
        v_div_fixup_f32 v52, v180, v19, v52
        v_div_fixup_f32 v53, v185, v19, v53
        v_div_fixup_f32 v54, v190, v19, v54
        v_div_fixup_f32 v55, v195, v19, v55
        v_div_scale_f32 v160, null, v19, v19, v56
        v_div_scale_f32 v165, null, v19, v19, v57
        v_div_scale_f32 v170, null, v19, v19, v58
        v_div_scale_f32 v175, null, v19, v19, v59
        v_div_scale_f32 v180, null, v19, v19, v60
        v_div_scale_f32 v185, null, v19, v19, v61
        v_div_scale_f32 v190, null, v19, v19, v62
        v_div_scale_f32 v195, null, v19, v19, v63
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v56, v19, v56
        v_div_scale_f32 v167, s27, v57, v19, v57
        v_div_scale_f32 v172, s28, v58, v19, v58
        v_div_scale_f32 v177, s29, v59, v19, v59
        v_div_scale_f32 v182, s30, v60, v19, v60
        v_div_scale_f32 v187, s31, v61, v19, v61
        v_div_scale_f32 v192, s32, v62, v19, v62
        v_div_scale_f32 v197, s33, v63, v19, v63
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v56, v160, v19, v56
        v_div_fixup_f32 v57, v165, v19, v57
        v_div_fixup_f32 v58, v170, v19, v58
        v_div_fixup_f32 v59, v175, v19, v59
        v_div_fixup_f32 v60, v180, v19, v60
        v_div_fixup_f32 v61, v185, v19, v61
        v_div_fixup_f32 v62, v190, v19, v62
        v_div_fixup_f32 v63, v195, v19, v63
        s_branch .Lstep2_32_done
.Lstep2_32_nan:
        v_sub_f32 v5, v32, v11
        v_cmp_o_f32_e64 s35, v32, v32
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v32, v13, v19, v5
        v_sub_f32 v5, v33, v11
        v_cmp_o_f32_e64 s35, v33, v33
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v33, v13, v19, v5
        v_sub_f32 v5, v34, v11
        v_cmp_o_f32_e64 s35, v34, v34
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v34, v13, v19, v5
        v_sub_f32 v5, v35, v11
        v_cmp_o_f32_e64 s35, v35, v35
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v35, v13, v19, v5
        v_sub_f32 v5, v36, v11
        v_cmp_o_f32_e64 s35, v36, v36
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v36, v13, v19, v5
        v_sub_f32 v5, v37, v11
        v_cmp_o_f32_e64 s35, v37, v37
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v37, v13, v19, v5
        v_sub_f32 v5, v38, v11
        v_cmp_o_f32_e64 s35, v38, v38
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v38, v13, v19, v5
        v_sub_f32 v5, v39, v11
        v_cmp_o_f32_e64 s35, v39, v39
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v39, v13, v19, v5
        v_sub_f32 v5, v40, v11
        v_cmp_o_f32_e64 s35, v40, v40
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v40, v13, v19, v5
        v_sub_f32 v5, v41, v11
        v_cmp_o_f32_e64 s35, v41, v41
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v41, v13, v19, v5
        v_sub_f32 v5, v42, v11
        v_cmp_o_f32_e64 s35, v42, v42
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v42, v13, v19, v5
        v_sub_f32 v5, v43, v11
        v_cmp_o_f32_e64 s35, v43, v43
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v43, v13, v19, v5
        v_sub_f32 v5, v44, v11
        v_cmp_o_f32_e64 s35, v44, v44
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v44, v13, v19, v5
        v_sub_f32 v5, v45, v11
        v_cmp_o_f32_e64 s35, v45, v45
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v45, v13, v19, v5
        v_sub_f32 v5, v46, v11
        v_cmp_o_f32_e64 s35, v46, v46
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v46, v13, v19, v5
        v_sub_f32 v5, v47, v11
        v_cmp_o_f32_e64 s35, v47, v47
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v47, v13, v19, v5
        v_sub_f32 v5, v48, v11
        v_cmp_o_f32_e64 s35, v48, v48
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v48, v13, v19, v5
        v_sub_f32 v5, v49, v11
        v_cmp_o_f32_e64 s35, v49, v49
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v49, v13, v19, v5
        v_sub_f32 v5, v50, v11
        v_cmp_o_f32_e64 s35, v50, v50
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v50, v13, v19, v5
        v_sub_f32 v5, v51, v11
        v_cmp_o_f32_e64 s35, v51, v51
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v51, v13, v19, v5
        v_sub_f32 v5, v52, v11
        v_cmp_o_f32_e64 s35, v52, v52
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v52, v13, v19, v5
        v_sub_f32 v5, v53, v11
        v_cmp_o_f32_e64 s35, v53, v53
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v53, v13, v19, v5
        v_sub_f32 v5, v54, v11
        v_cmp_o_f32_e64 s35, v54, v54
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v54, v13, v19, v5
        v_sub_f32 v5, v55, v11
        v_cmp_o_f32_e64 s35, v55, v55
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v55, v13, v19, v5
        v_sub_f32 v5, v56, v11
        v_cmp_o_f32_e64 s35, v56, v56
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v56, v13, v19, v5
        v_sub_f32 v5, v57, v11
        v_cmp_o_f32_e64 s35, v57, v57
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v57, v13, v19, v5
        v_sub_f32 v5, v58, v11
        v_cmp_o_f32_e64 s35, v58, v58
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v58, v13, v19, v5
        v_sub_f32 v5, v59, v11
        v_cmp_o_f32_e64 s35, v59, v59
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v59, v13, v19, v5
        v_sub_f32 v5, v60, v11
        v_cmp_o_f32_e64 s35, v60, v60
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v60, v13, v19, v5
        v_sub_f32 v5, v61, v11
        v_cmp_o_f32_e64 s35, v61, v61
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v61, v13, v19, v5
        v_sub_f32 v5, v62, v11
        v_cmp_o_f32_e64 s35, v62, v62
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v62, v13, v19, v5
        v_sub_f32 v5, v63, v11
        v_cmp_o_f32_e64 s35, v63, v63
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v63, v13, v19, v5
.Lstep2_32_done:
        s_wait_kmcnt 0x0
        v_mul_f32_e64 v32, v32, s40
        v_mul_f32_e64 v33, v33, s41
        v_mul_f32_e64 v34, v34, s42
        v_mul_f32_e64 v35, v35, s43
        v_mul_f32_e64 v36, v36, s44
        v_mul_f32_e64 v37, v37, s45
        v_mul_f32_e64 v38, v38, s46
        v_mul_f32_e64 v39, v39, s47
        v_mul_f32_e64 v40, v40, s48
        v_mul_f32_e64 v41, v41, s49
        v_mul_f32_e64 v42, v42, s50
        v_mul_f32_e64 v43, v43, s51
        v_mul_f32_e64 v44, v44, s52
        v_mul_f32_e64 v45, v45, s53
        v_mul_f32_e64 v46, v46, s54
        v_mul_f32_e64 v47, v47, s55
        v_mul_f32_e64 v48, v48, s56
        v_mul_f32_e64 v49, v49, s57
        v_mul_f32_e64 v50, v50, s58
        v_mul_f32_e64 v51, v51, s59
        v_mul_f32_e64 v52, v52, s60
        v_mul_f32_e64 v53, v53, s61
        v_mul_f32_e64 v54, v54, s62
        v_mul_f32_e64 v55, v55, s63
        v_mul_f32_e64 v56, v56, s64
        v_mul_f32_e64 v57, v57, s65
        v_mul_f32_e64 v58, v58, s66
        v_mul_f32_e64 v59, v59, s67
        v_mul_f32_e64 v60, v60, s68
        v_mul_f32_e64 v61, v61, s69
        v_mul_f32_e64 v62, v62, s70
        v_mul_f32_e64 v63, v63, s71
        v_add_f32_e64 v32, v32, s72
        v_add_f32_e64 v33, v33, s73
        v_add_f32_e64 v34, v34, s74
        v_add_f32_e64 v35, v35, s75
        v_add_f32_e64 v36, v36, s76
        v_add_f32_e64 v37, v37, s77
        v_add_f32_e64 v38, v38, s78
        v_add_f32_e64 v39, v39, s79
        v_add_f32_e64 v40, v40, s80
        v_add_f32_e64 v41, v41, s81
        v_add_f32_e64 v42, v42, s82
        v_add_f32_e64 v43, v43, s83
        v_add_f32_e64 v44, v44, s84
        v_add_f32_e64 v45, v45, s85
        v_add_f32_e64 v46, v46, s86
        v_add_f32_e64 v47, v47, s87
        v_add_f32_e64 v48, v48, s88
        v_add_f32_e64 v49, v49, s89
        v_add_f32_e64 v50, v50, s90
        v_add_f32_e64 v51, v51, s91
        v_add_f32_e64 v52, v52, s92
        v_add_f32_e64 v53, v53, s93
        v_add_f32_e64 v54, v54, s94
        v_add_f32_e64 v55, v55, s95
        v_add_f32_e64 v56, v56, s96
        v_add_f32_e64 v57, v57, s97
        v_add_f32_e64 v58, v58, s98
        v_add_f32_e64 v59, v59, s99
        v_add_f32_e64 v60, v60, s100
        v_add_f32_e64 v61, v61, s101
        v_add_f32_e64 v62, v62, s102
        v_add_f32_e64 v63, v63, s103
        v_add_nc_u32 v3, s22, v2
        global_store_b128 v3, v[32:35], s[4:5] offset:0
        global_store_b128 v3, v[36:39], s[4:5] offset:16
        global_store_b128 v3, v[40:43], s[4:5] offset:32
        global_store_b128 v3, v[44:47], s[4:5] offset:48
        global_store_b128 v3, v[48:51], s[4:5] offset:64
        global_store_b128 v3, v[52:55], s[4:5] offset:80
        global_store_b128 v3, v[56:59], s[4:5] offset:96
        global_store_b128 v3, v[60:63], s[4:5] offset:112
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[64:67], v3, s[6:7] offset:0
        global_load_b128 v[68:71], v3, s[6:7] offset:16
        global_load_b128 v[72:75], v3, s[6:7] offset:32
        global_load_b128 v[76:79], v3, s[6:7] offset:48
        global_load_b128 v[80:83], v3, s[6:7] offset:64
        global_load_b128 v[84:87], v3, s[6:7] offset:80
        global_load_b128 v[88:91], v3, s[6:7] offset:96
        global_load_b128 v[92:95], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_wait_loadcnt 0x0
        // the step's scale in s[40:71], its bias in s[72:103]
        s_load_b512 s[40:55], s[8:9], s22
        s_load_b512 s[56:71], s[8:9], s22 offset:0x40
        s_load_b512 s[72:87], s[10:11], s22
        s_load_b512 s[88:103], s[10:11], s22 offset:0x40
        s_cmp_lg_u32 s34, 0
        s_cbranch_scc1 .Lstep2_64_nan
        v_sub_f32 v64, v64, v11
        v_sub_f32 v65, v65, v11
        v_sub_f32 v66, v66, v11
        v_sub_f32 v67, v67, v11
        v_sub_f32 v68, v68, v11
        v_sub_f32 v69, v69, v11
        v_sub_f32 v70, v70, v11
        v_sub_f32 v71, v71, v11
        v_sub_f32 v72, v72, v11
        v_sub_f32 v73, v73, v11
        v_sub_f32 v74, v74, v11
        v_sub_f32 v75, v75, v11
        v_sub_f32 v76, v76, v11
        v_sub_f32 v77, v77, v11
        v_sub_f32 v78, v78, v11
        v_sub_f32 v79, v79, v11
        v_sub_f32 v80, v80, v11
        v_sub_f32 v81, v81, v11
        v_sub_f32 v82, v82, v11
        v_sub_f32 v83, v83, v11
        v_sub_f32 v84, v84, v11
        v_sub_f32 v85, v85, v11
        v_sub_f32 v86, v86, v11
        v_sub_f32 v87, v87, v11
        v_sub_f32 v88, v88, v11
        v_sub_f32 v89, v89, v11
        v_sub_f32 v90, v90, v11
        v_sub_f32 v91, v91, v11
        v_sub_f32 v92, v92, v11
        v_sub_f32 v93, v93, v11
        v_sub_f32 v94, v94, v11
        v_sub_f32 v95, v95, v11
        v_div_scale_f32 v160, null, v19, v19, v64
        v_div_scale_f32 v165, null, v19, v19, v65
        v_div_scale_f32 v170, null, v19, v19, v66
        v_div_scale_f32 v175, null, v19, v19, v67
        v_div_scale_f32 v180, null, v19, v19, v68
        v_div_scale_f32 v185, null, v19, v19, v69
        v_div_scale_f32 v190, null, v19, v19, v70
        v_div_scale_f32 v195, null, v19, v19, v71
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v64, v19, v64
        v_div_scale_f32 v167, s27, v65, v19, v65
        v_div_scale_f32 v172, s28, v66, v19, v66
        v_div_scale_f32 v177, s29, v67, v19, v67
        v_div_scale_f32 v182, s30, v68, v19, v68
        v_div_scale_f32 v187, s31, v69, v19, v69
        v_div_scale_f32 v192, s32, v70, v19, v70
        v_div_scale_f32 v197, s33, v71, v19, v71
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v64, v160, v19, v64
        v_div_fixup_f32 v65, v165, v19, v65
        v_div_fixup_f32 v66, v170, v19, v66
        v_div_fixup_f32 v67, v175, v19, v67
        v_div_fixup_f32 v68, v180, v19, v68
        v_div_fixup_f32 v69, v185, v19, v69
        v_div_fixup_f32 v70, v190, v19, v70
        v_div_fixup_f32 v71, v195, v19, v71
        v_div_scale_f32 v160, null, v19, v19, v72
        v_div_scale_f32 v165, null, v19, v19, v73
        v_div_scale_f32 v170, null, v19, v19, v74
        v_div_scale_f32 v175, null, v19, v19, v75
        v_div_scale_f32 v180, null, v19, v19, v76
        v_div_scale_f32 v185, null, v19, v19, v77
        v_div_scale_f32 v190, null, v19, v19, v78
        v_div_scale_f32 v195, null, v19, v19, v79
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v72, v19, v72
        v_div_scale_f32 v167, s27, v73, v19, v73
        v_div_scale_f32 v172, s28, v74, v19, v74
        v_div_scale_f32 v177, s29, v75, v19, v75
        v_div_scale_f32 v182, s30, v76, v19, v76
        v_div_scale_f32 v187, s31, v77, v19, v77
        v_div_scale_f32 v192, s32, v78, v19, v78
        v_div_scale_f32 v197, s33, v79, v19, v79
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v72, v160, v19, v72
        v_div_fixup_f32 v73, v165, v19, v73
        v_div_fixup_f32 v74, v170, v19, v74
        v_div_fixup_f32 v75, v175, v19, v75
        v_div_fixup_f32 v76, v180, v19, v76
        v_div_fixup_f32 v77, v185, v19, v77
        v_div_fixup_f32 v78, v190, v19, v78
        v_div_fixup_f32 v79, v195, v19, v79
        v_div_scale_f32 v160, null, v19, v19, v80
        v_div_scale_f32 v165, null, v19, v19, v81
        v_div_scale_f32 v170, null, v19, v19, v82
        v_div_scale_f32 v175, null, v19, v19, v83
        v_div_scale_f32 v180, null, v19, v19, v84
        v_div_scale_f32 v185, null, v19, v19, v85
        v_div_scale_f32 v190, null, v19, v19, v86
        v_div_scale_f32 v195, null, v19, v19, v87
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v80, v19, v80
        v_div_scale_f32 v167, s27, v81, v19, v81
        v_div_scale_f32 v172, s28, v82, v19, v82
        v_div_scale_f32 v177, s29, v83, v19, v83
        v_div_scale_f32 v182, s30, v84, v19, v84
        v_div_scale_f32 v187, s31, v85, v19, v85
        v_div_scale_f32 v192, s32, v86, v19, v86
        v_div_scale_f32 v197, s33, v87, v19, v87
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v80, v160, v19, v80
        v_div_fixup_f32 v81, v165, v19, v81
        v_div_fixup_f32 v82, v170, v19, v82
        v_div_fixup_f32 v83, v175, v19, v83
        v_div_fixup_f32 v84, v180, v19, v84
        v_div_fixup_f32 v85, v185, v19, v85
        v_div_fixup_f32 v86, v190, v19, v86
        v_div_fixup_f32 v87, v195, v19, v87
        v_div_scale_f32 v160, null, v19, v19, v88
        v_div_scale_f32 v165, null, v19, v19, v89
        v_div_scale_f32 v170, null, v19, v19, v90
        v_div_scale_f32 v175, null, v19, v19, v91
        v_div_scale_f32 v180, null, v19, v19, v92
        v_div_scale_f32 v185, null, v19, v19, v93
        v_div_scale_f32 v190, null, v19, v19, v94
        v_div_scale_f32 v195, null, v19, v19, v95
        v_rcp_f32 v161, v160
        v_rcp_f32 v166, v165
        v_rcp_f32 v171, v170
        v_rcp_f32 v176, v175
        v_rcp_f32 v181, v180
        v_rcp_f32 v186, v185
        v_rcp_f32 v191, v190
        v_rcp_f32 v196, v195
        v_xor_b32 v160, 0x80000000, v160
        v_xor_b32 v165, 0x80000000, v165
        v_xor_b32 v170, 0x80000000, v170
        v_xor_b32 v175, 0x80000000, v175
        v_xor_b32 v180, 0x80000000, v180
        v_xor_b32 v185, 0x80000000, v185
        v_xor_b32 v190, 0x80000000, v190
        v_xor_b32 v195, 0x80000000, v195
        v_fma_f32 v162, v160, v161, 1.0
        v_fma_f32 v167, v165, v166, 1.0
        v_fma_f32 v172, v170, v171, 1.0
        v_fma_f32 v177, v175, v176, 1.0
        v_fma_f32 v182, v180, v181, 1.0
        v_fma_f32 v187, v185, v186, 1.0
        v_fma_f32 v192, v190, v191, 1.0
        v_fma_f32 v197, v195, v196, 1.0
        v_fmac_f32 v161, v162, v161
        v_fmac_f32 v166, v167, v166
        v_fmac_f32 v171, v172, v171
        v_fmac_f32 v176, v177, v176
        v_fmac_f32 v181, v182, v181
        v_fmac_f32 v186, v187, v186
        v_fmac_f32 v191, v192, v191
        v_fmac_f32 v196, v197, v196
        v_div_scale_f32 v162, s26, v88, v19, v88
        v_div_scale_f32 v167, s27, v89, v19, v89
        v_div_scale_f32 v172, s28, v90, v19, v90
        v_div_scale_f32 v177, s29, v91, v19, v91
        v_div_scale_f32 v182, s30, v92, v19, v92
        v_div_scale_f32 v187, s31, v93, v19, v93
        v_div_scale_f32 v192, s32, v94, v19, v94
        v_div_scale_f32 v197, s33, v95, v19, v95
        v_mul_f32 v163, v162, v161
        v_mul_f32 v168, v167, v166
        v_mul_f32 v173, v172, v171
        v_mul_f32 v178, v177, v176
        v_mul_f32 v183, v182, v181
        v_mul_f32 v188, v187, v186
        v_mul_f32 v193, v192, v191
        v_mul_f32 v198, v197, v196
        v_fma_f32 v164, v160, v163, v162
        v_fma_f32 v169, v165, v168, v167
        v_fma_f32 v174, v170, v173, v172
        v_fma_f32 v179, v175, v178, v177
        v_fma_f32 v184, v180, v183, v182
        v_fma_f32 v189, v185, v188, v187
        v_fma_f32 v194, v190, v193, v192
        v_fma_f32 v199, v195, v198, v197
        v_fmac_f32 v163, v164, v161
        v_fmac_f32 v168, v169, v166
        v_fmac_f32 v173, v174, v171
        v_fmac_f32 v178, v179, v176
        v_fmac_f32 v183, v184, v181
        v_fmac_f32 v188, v189, v186
        v_fmac_f32 v193, v194, v191
        v_fmac_f32 v198, v199, v196
        v_fmac_f32 v162, v160, v163
        v_fmac_f32 v167, v165, v168
        v_fmac_f32 v172, v170, v173
        v_fmac_f32 v177, v175, v178
        v_fmac_f32 v182, v180, v183
        v_fmac_f32 v187, v185, v188
        v_fmac_f32 v192, v190, v193
        v_fmac_f32 v197, v195, v198
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_div_fmas_f32 v160, v162, v161, v163
        s_mov_b32 vcc_lo, s27
        s_wait_alu 0xfffe
        v_div_fmas_f32 v165, v167, v166, v168
        s_mov_b32 vcc_lo, s28
        s_wait_alu 0xfffe
        v_div_fmas_f32 v170, v172, v171, v173
        s_mov_b32 vcc_lo, s29
        s_wait_alu 0xfffe
        v_div_fmas_f32 v175, v177, v176, v178
        s_mov_b32 vcc_lo, s30
        s_wait_alu 0xfffe
        v_div_fmas_f32 v180, v182, v181, v183
        s_mov_b32 vcc_lo, s31
        s_wait_alu 0xfffe
        v_div_fmas_f32 v185, v187, v186, v188
        s_mov_b32 vcc_lo, s32
        s_wait_alu 0xfffe
        v_div_fmas_f32 v190, v192, v191, v193
        s_mov_b32 vcc_lo, s33
        s_wait_alu 0xfffe
        v_div_fmas_f32 v195, v197, v196, v198
        v_div_fixup_f32 v88, v160, v19, v88
        v_div_fixup_f32 v89, v165, v19, v89
        v_div_fixup_f32 v90, v170, v19, v90
        v_div_fixup_f32 v91, v175, v19, v91
        v_div_fixup_f32 v92, v180, v19, v92
        v_div_fixup_f32 v93, v185, v19, v93
        v_div_fixup_f32 v94, v190, v19, v94
        v_div_fixup_f32 v95, v195, v19, v95
        s_branch .Lstep2_64_done
.Lstep2_64_nan:
        v_sub_f32 v5, v64, v11
        v_cmp_o_f32_e64 s35, v64, v64
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v64, v13, v19, v5
        v_sub_f32 v5, v65, v11
        v_cmp_o_f32_e64 s35, v65, v65
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v65, v13, v19, v5
        v_sub_f32 v5, v66, v11
        v_cmp_o_f32_e64 s35, v66, v66
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v66, v13, v19, v5
        v_sub_f32 v5, v67, v11
        v_cmp_o_f32_e64 s35, v67, v67
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v67, v13, v19, v5
        v_sub_f32 v5, v68, v11
        v_cmp_o_f32_e64 s35, v68, v68
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v68, v13, v19, v5
        v_sub_f32 v5, v69, v11
        v_cmp_o_f32_e64 s35, v69, v69
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v69, v13, v19, v5
        v_sub_f32 v5, v70, v11
        v_cmp_o_f32_e64 s35, v70, v70
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v70, v13, v19, v5
        v_sub_f32 v5, v71, v11
        v_cmp_o_f32_e64 s35, v71, v71
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v71, v13, v19, v5
        v_sub_f32 v5, v72, v11
        v_cmp_o_f32_e64 s35, v72, v72
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v72, v13, v19, v5
        v_sub_f32 v5, v73, v11
        v_cmp_o_f32_e64 s35, v73, v73
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v73, v13, v19, v5
        v_sub_f32 v5, v74, v11
        v_cmp_o_f32_e64 s35, v74, v74
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v74, v13, v19, v5
        v_sub_f32 v5, v75, v11
        v_cmp_o_f32_e64 s35, v75, v75
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v75, v13, v19, v5
        v_sub_f32 v5, v76, v11
        v_cmp_o_f32_e64 s35, v76, v76
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v76, v13, v19, v5
        v_sub_f32 v5, v77, v11
        v_cmp_o_f32_e64 s35, v77, v77
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v77, v13, v19, v5
        v_sub_f32 v5, v78, v11
        v_cmp_o_f32_e64 s35, v78, v78
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v78, v13, v19, v5
        v_sub_f32 v5, v79, v11
        v_cmp_o_f32_e64 s35, v79, v79
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v79, v13, v19, v5
        v_sub_f32 v5, v80, v11
        v_cmp_o_f32_e64 s35, v80, v80
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v80, v13, v19, v5
        v_sub_f32 v5, v81, v11
        v_cmp_o_f32_e64 s35, v81, v81
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v81, v13, v19, v5
        v_sub_f32 v5, v82, v11
        v_cmp_o_f32_e64 s35, v82, v82
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v82, v13, v19, v5
        v_sub_f32 v5, v83, v11
        v_cmp_o_f32_e64 s35, v83, v83
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v83, v13, v19, v5
        v_sub_f32 v5, v84, v11
        v_cmp_o_f32_e64 s35, v84, v84
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v84, v13, v19, v5
        v_sub_f32 v5, v85, v11
        v_cmp_o_f32_e64 s35, v85, v85
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v85, v13, v19, v5
        v_sub_f32 v5, v86, v11
        v_cmp_o_f32_e64 s35, v86, v86
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v86, v13, v19, v5
        v_sub_f32 v5, v87, v11
        v_cmp_o_f32_e64 s35, v87, v87
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v87, v13, v19, v5
        v_sub_f32 v5, v88, v11
        v_cmp_o_f32_e64 s35, v88, v88
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v88, v13, v19, v5
        v_sub_f32 v5, v89, v11
        v_cmp_o_f32_e64 s35, v89, v89
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v89, v13, v19, v5
        v_sub_f32 v5, v90, v11
        v_cmp_o_f32_e64 s35, v90, v90
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v90, v13, v19, v5
        v_sub_f32 v5, v91, v11
        v_cmp_o_f32_e64 s35, v91, v91
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v91, v13, v19, v5
        v_sub_f32 v5, v92, v11
        v_cmp_o_f32_e64 s35, v92, v92
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v92, v13, v19, v5
        v_sub_f32 v5, v93, v11
        v_cmp_o_f32_e64 s35, v93, v93
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v93, v13, v19, v5
        v_sub_f32 v5, v94, v11
        v_cmp_o_f32_e64 s35, v94, v94
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v94, v13, v19, v5
        v_sub_f32 v5, v95, v11
        v_cmp_o_f32_e64 s35, v95, v95
        s_and_b32 s35, s34, s35
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v5, v5, v11, s35
        v_div_scale_f32 v13, null, v19, v19, v5
        v_rcp_f32 v14, v13
        v_xor_b32 v13, 0x80000000, v13
        v_fma_f32 v15, v13, v14, 1.0
        v_fmac_f32 v14, v15, v14
        v_div_scale_f32 v15, vcc_lo, v5, v19, v5
        v_mul_f32 v16, v15, v14
        v_fma_f32 v17, v13, v16, v15
        v_fmac_f32 v16, v17, v14
        v_fmac_f32 v15, v13, v16
        s_wait_alu 0xfffd
        v_div_fmas_f32 v13, v15, v14, v16
        v_div_fixup_f32 v95, v13, v19, v5
.Lstep2_64_done:
        s_wait_kmcnt 0x0
        v_mul_f32_e64 v64, v64, s40
        v_mul_f32_e64 v65, v65, s41
        v_mul_f32_e64 v66, v66, s42
        v_mul_f32_e64 v67, v67, s43
        v_mul_f32_e64 v68, v68, s44
        v_mul_f32_e64 v69, v69, s45
        v_mul_f32_e64 v70, v70, s46
        v_mul_f32_e64 v71, v71, s47
        v_mul_f32_e64 v72, v72, s48
        v_mul_f32_e64 v73, v73, s49
        v_mul_f32_e64 v74, v74, s50
        v_mul_f32_e64 v75, v75, s51
        v_mul_f32_e64 v76, v76, s52
        v_mul_f32_e64 v77, v77, s53
        v_mul_f32_e64 v78, v78, s54
        v_mul_f32_e64 v79, v79, s55
        v_mul_f32_e64 v80, v80, s56
        v_mul_f32_e64 v81, v81, s57
        v_mul_f32_e64 v82, v82, s58
        v_mul_f32_e64 v83, v83, s59
        v_mul_f32_e64 v84, v84, s60
        v_mul_f32_e64 v85, v85, s61
        v_mul_f32_e64 v86, v86, s62
        v_mul_f32_e64 v87, v87, s63
        v_mul_f32_e64 v88, v88, s64
        v_mul_f32_e64 v89, v89, s65
        v_mul_f32_e64 v90, v90, s66
        v_mul_f32_e64 v91, v91, s67
        v_mul_f32_e64 v92, v92, s68
        v_mul_f32_e64 v93, v93, s69
        v_mul_f32_e64 v94, v94, s70
        v_mul_f32_e64 v95, v95, s71
        v_add_f32_e64 v64, v64, s72
        v_add_f32_e64 v65, v65, s73
        v_add_f32_e64 v66, v66, s74
        v_add_f32_e64 v67, v67, s75
        v_add_f32_e64 v68, v68, s76
        v_add_f32_e64 v69, v69, s77
        v_add_f32_e64 v70, v70, s78
        v_add_f32_e64 v71, v71, s79
        v_add_f32_e64 v72, v72, s80
        v_add_f32_e64 v73, v73, s81
        v_add_f32_e64 v74, v74, s82
        v_add_f32_e64 v75, v75, s83
        v_add_f32_e64 v76, v76, s84
        v_add_f32_e64 v77, v77, s85
        v_add_f32_e64 v78, v78, s86
        v_add_f32_e64 v79, v79, s87
        v_add_f32_e64 v80, v80, s88
        v_add_f32_e64 v81, v81, s89
        v_add_f32_e64 v82, v82, s90
        v_add_f32_e64 v83, v83, s91
        v_add_f32_e64 v84, v84, s92
        v_add_f32_e64 v85, v85, s93
        v_add_f32_e64 v86, v86, s94
        v_add_f32_e64 v87, v87, s95
        v_add_f32_e64 v88, v88, s96
        v_add_f32_e64 v89, v89, s97
        v_add_f32_e64 v90, v90, s98
        v_add_f32_e64 v91, v91, s99
        v_add_f32_e64 v92, v92, s100
        v_add_f32_e64 v93, v93, s101
        v_add_f32_e64 v94, v94, s102
        v_add_f32_e64 v95, v95, s103
        v_add_nc_u32 v3, s22, v2
        global_store_b128 v3, v[64:67], s[4:5] offset:0
        global_store_b128 v3, v[68:71], s[4:5] offset:16
        global_store_b128 v3, v[72:75], s[4:5] offset:32
        global_store_b128 v3, v[76:79], s[4:5] offset:48
        global_store_b128 v3, v[80:83], s[4:5] offset:64
        global_store_b128 v3, v[84:87], s[4:5] offset:80
        global_store_b128 v3, v[88:91], s[4:5] offset:96
        global_store_b128 v3, v[92:95], s[4:5] offset:112
        s_add_u32 s22, s22, 128
        s_min_u32 s24, s21, s25
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s24, v2
        global_load_b128 v[32:35], v3, s[6:7] offset:0
        global_load_b128 v[36:39], v3, s[6:7] offset:16
        global_load_b128 v[40:43], v3, s[6:7] offset:32
        global_load_b128 v[44:47], v3, s[6:7] offset:48
        global_load_b128 v[48:51], v3, s[6:7] offset:64
        global_load_b128 v[52:55], v3, s[6:7] offset:80
        global_load_b128 v[56:59], v3, s[6:7] offset:96
        global_load_b128 v[60:63], v3, s[6:7] offset:112
        s_add_u32 s21, s21, 128
        s_cmp_lt_u32 s22, s23
        s_cbranch_scc1 .Lpass2
        s_wait_loadcnt 0x0
.Ldone:
        s_endpgm
