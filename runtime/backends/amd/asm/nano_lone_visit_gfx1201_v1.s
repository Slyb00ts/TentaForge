// =============================================================================
// File: nano_lone_visit_gfx1201_v1.s
// Description: The update of Nano's three residual streams and one or two normalized reads of one row, in one workgroup.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_lone_visit_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_load_dwordx4 s[48:51], s[0:1], 0x50
        s_load_dwordx4 s[52:55], s[0:1], 0x60
        s_load_dwordx2 s[56:57], s[0:1], 0x70
        v_and_b32 v0, 0x3ff, v0
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s44, v1
        v_lshrrev_b32 v1, 2, v0
        v_mul_u32_u24 v1, 192, v1
        v_and_b32 v2, 3, v0
        v_lshlrev_b32 v2, 4, v2
        v_add_nc_u32 v1, v1, v2
        v_lshlrev_b32 v2, 4, v0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[14:15], 0x0
        s_load_dwordx2 s[40:41], s[14:15], 0x40
        s_mul_i32 s46, ttmp9, 36864
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, ttmp9, 4
        s_add_u32 s20, s20, s46
        s_addc_u32 s21, s21, 0
        s_mul_i32 s46, ttmp9, 12288
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[8:9], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_mul_i32 s46, ttmp9, 12288
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[12:13], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s12, s12, s46
        s_addc_u32 s13, s13, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[54:55], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s54, s54, s46
        s_addc_u32 s55, s55, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[56:57], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s56, s56, s46
        s_addc_u32 s57, s57, 0
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:0
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:64
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:128
        global_load_dwordx4 v[28:31], v2, s[6:7]
        global_load_dwordx4 v[36:39], v2, s[16:17]
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lone
        global_load_dwordx4 v[32:35], v2, s[8:9]
        s_wait_loadcnt 0x0
        v_add_f32 v28, v28, v32
        v_add_f32 v29, v29, v33
        v_add_f32 v30, v30, v34
        v_add_f32 v31, v31, v35
.Lone:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Ltwo
        global_load_dwordx4 v[32:35], v2, s[54:55]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v28, v28, v32
        v_add_f32 v29, v29, v33
        v_add_f32 v30, v30, v34
        v_add_f32 v31, v31, v35
.Ltwo:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix
        v_mov_b32 v48, v28
        v_mov_b32 v49, v29
        v_mov_b32 v50, v30
        v_mov_b32 v51, v31
        v_mov_b32 v52, v28
        v_mov_b32 v53, v29
        v_mov_b32 v54, v30
        v_mov_b32 v55, v31
        v_mov_b32 v56, v28
        v_mov_b32 v57, v29
        v_mov_b32 v58, v30
        v_mov_b32 v59, v31
        s_branch .Lmixed
.Lmix:
        v_mul_f32 v48, s24, v16
        v_mul_f32 v49, s24, v17
        v_mul_f32 v50, s24, v18
        v_mul_f32 v51, s24, v19
        v_mul_f32 v60, s25, v20
        v_mul_f32 v61, s25, v21
        v_mul_f32 v62, s25, v22
        v_mul_f32 v63, s25, v23
        v_add_f32 v48, v48, v60
        v_add_f32 v49, v49, v61
        v_add_f32 v50, v50, v62
        v_add_f32 v51, v51, v63
        v_mul_f32 v60, s26, v24
        v_mul_f32 v61, s26, v25
        v_mul_f32 v62, s26, v26
        v_mul_f32 v63, s26, v27
        v_add_f32 v48, v48, v60
        v_add_f32 v49, v49, v61
        v_add_f32 v50, v50, v62
        v_add_f32 v51, v51, v63
        v_mul_f32 v60, s33, v28
        v_mul_f32 v61, s33, v29
        v_mul_f32 v62, s33, v30
        v_mul_f32 v63, s33, v31
        v_add_f32 v48, v48, v60
        v_add_f32 v49, v49, v61
        v_add_f32 v50, v50, v62
        v_add_f32 v51, v51, v63
        v_mul_f32 v52, s27, v16
        v_mul_f32 v53, s27, v17
        v_mul_f32 v54, s27, v18
        v_mul_f32 v55, s27, v19
        v_mul_f32 v60, s28, v20
        v_mul_f32 v61, s28, v21
        v_mul_f32 v62, s28, v22
        v_mul_f32 v63, s28, v23
        v_add_f32 v52, v52, v60
        v_add_f32 v53, v53, v61
        v_add_f32 v54, v54, v62
        v_add_f32 v55, v55, v63
        v_mul_f32 v60, s29, v24
        v_mul_f32 v61, s29, v25
        v_mul_f32 v62, s29, v26
        v_mul_f32 v63, s29, v27
        v_add_f32 v52, v52, v60
        v_add_f32 v53, v53, v61
        v_add_f32 v54, v54, v62
        v_add_f32 v55, v55, v63
        v_mul_f32 v60, s34, v28
        v_mul_f32 v61, s34, v29
        v_mul_f32 v62, s34, v30
        v_mul_f32 v63, s34, v31
        v_add_f32 v52, v52, v60
        v_add_f32 v53, v53, v61
        v_add_f32 v54, v54, v62
        v_add_f32 v55, v55, v63
        v_mul_f32 v56, s30, v16
        v_mul_f32 v57, s30, v17
        v_mul_f32 v58, s30, v18
        v_mul_f32 v59, s30, v19
        v_mul_f32 v60, s31, v20
        v_mul_f32 v61, s31, v21
        v_mul_f32 v62, s31, v22
        v_mul_f32 v63, s31, v23
        v_add_f32 v56, v56, v60
        v_add_f32 v57, v57, v61
        v_add_f32 v58, v58, v62
        v_add_f32 v59, v59, v63
        v_mul_f32 v60, s32, v24
        v_mul_f32 v61, s32, v25
        v_mul_f32 v62, s32, v26
        v_mul_f32 v63, s32, v27
        v_add_f32 v56, v56, v60
        v_add_f32 v57, v57, v61
        v_add_f32 v58, v58, v62
        v_add_f32 v59, v59, v63
        v_mul_f32 v60, s35, v28
        v_mul_f32 v61, s35, v29
        v_mul_f32 v62, s35, v30
        v_mul_f32 v63, s35, v31
        v_add_f32 v56, v56, v60
        v_add_f32 v57, v57, v61
        v_add_f32 v58, v58, v62
        v_add_f32 v59, v59, v63
.Lmixed:
        global_store_dwordx4 v1, v[48:51], s[4:5] offset:0
        global_store_dwordx4 v1, v[52:55], s[4:5] offset:64
        global_store_dwordx4 v1, v[56:59], s[4:5] offset:128
        v_mul_f32 v64, s36, v48
        v_mul_f32 v65, s36, v49
        v_mul_f32 v66, s36, v50
        v_mul_f32 v67, s36, v51
        v_mul_f32 v60, s37, v52
        v_mul_f32 v61, s37, v53
        v_mul_f32 v62, s37, v54
        v_mul_f32 v63, s37, v55
        v_add_f32 v64, v64, v60
        v_add_f32 v65, v65, v61
        v_add_f32 v66, v66, v62
        v_add_f32 v67, v67, v63
        v_mul_f32 v60, s38, v56
        v_mul_f32 v61, s38, v57
        v_mul_f32 v62, s38, v58
        v_mul_f32 v63, s38, v59
        v_add_f32 v64, v64, v60
        v_add_f32 v65, v65, v61
        v_add_f32 v66, v66, v62
        v_add_f32 v67, v67, v63
        ds_store_b128 v2, v[64:67] offset:0
        s_mov_b32 s42, 1
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lread
        global_load_dwordx4 v[40:43], v2, s[18:19]
        v_mul_f32 v68, s39, v48
        v_mul_f32 v69, s39, v49
        v_mul_f32 v70, s39, v50
        v_mul_f32 v71, s39, v51
        v_mul_f32 v60, s40, v52
        v_mul_f32 v61, s40, v53
        v_mul_f32 v62, s40, v54
        v_mul_f32 v63, s40, v55
        v_add_f32 v68, v68, v60
        v_add_f32 v69, v69, v61
        v_add_f32 v70, v70, v62
        v_add_f32 v71, v71, v63
        v_mul_f32 v60, s41, v56
        v_mul_f32 v61, s41, v57
        v_mul_f32 v62, s41, v58
        v_mul_f32 v63, s41, v59
        v_add_f32 v68, v68, v60
        v_add_f32 v69, v69, v61
        v_add_f32 v70, v70, v62
        v_add_f32 v71, v71, v63
        ds_store_b128 v2, v[68:71] offset:12288
        s_mov_b32 s42, 2
.Lread:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // s42 the reads, and the first wave of each sums its squares
        s_cmp_ge_u32 s44, s42
        s_cbranch_scc1 .Lsummed
        s_mul_i32 s45, s44, 12288
        v_and_b32 v3, 31, v0
        v_mul_u32_u24 v3, 384, v3
        v_add_nc_u32 v3, s45, v3
        ds_load_b128 v[80:83], v3 offset:0
        ds_load_b128 v[84:87], v3 offset:16
        ds_load_b128 v[88:91], v3 offset:32
        ds_load_b128 v[92:95], v3 offset:48
        ds_load_b128 v[96:99], v3 offset:64
        ds_load_b128 v[100:103], v3 offset:80
        ds_load_b128 v[104:107], v3 offset:96
        ds_load_b128 v[108:111], v3 offset:112
        ds_load_b128 v[112:115], v3 offset:128
        ds_load_b128 v[116:119], v3 offset:144
        ds_load_b128 v[120:123], v3 offset:160
        ds_load_b128 v[124:127], v3 offset:176
        ds_load_b128 v[128:131], v3 offset:192
        ds_load_b128 v[132:135], v3 offset:208
        ds_load_b128 v[136:139], v3 offset:224
        ds_load_b128 v[140:143], v3 offset:240
        ds_load_b128 v[144:147], v3 offset:256
        ds_load_b128 v[148:151], v3 offset:272
        ds_load_b128 v[152:155], v3 offset:288
        ds_load_b128 v[156:159], v3 offset:304
        ds_load_b128 v[160:163], v3 offset:320
        ds_load_b128 v[164:167], v3 offset:336
        ds_load_b128 v[168:171], v3 offset:352
        ds_load_b128 v[172:175], v3 offset:368
        s_wait_dscnt 0x0
        v_mul_f32 v80, v80, v80
        v_mul_f32 v81, v81, v81
        v_mul_f32 v82, v82, v82
        v_mul_f32 v83, v83, v83
        v_mul_f32 v84, v84, v84
        v_mul_f32 v85, v85, v85
        v_mul_f32 v86, v86, v86
        v_mul_f32 v87, v87, v87
        v_mul_f32 v88, v88, v88
        v_mul_f32 v89, v89, v89
        v_mul_f32 v90, v90, v90
        v_mul_f32 v91, v91, v91
        v_mul_f32 v92, v92, v92
        v_mul_f32 v93, v93, v93
        v_mul_f32 v94, v94, v94
        v_mul_f32 v95, v95, v95
        v_mul_f32 v96, v96, v96
        v_mul_f32 v97, v97, v97
        v_mul_f32 v98, v98, v98
        v_mul_f32 v99, v99, v99
        v_mul_f32 v100, v100, v100
        v_mul_f32 v101, v101, v101
        v_mul_f32 v102, v102, v102
        v_mul_f32 v103, v103, v103
        v_mul_f32 v104, v104, v104
        v_mul_f32 v105, v105, v105
        v_mul_f32 v106, v106, v106
        v_mul_f32 v107, v107, v107
        v_mul_f32 v108, v108, v108
        v_mul_f32 v109, v109, v109
        v_mul_f32 v110, v110, v110
        v_mul_f32 v111, v111, v111
        v_mul_f32 v112, v112, v112
        v_mul_f32 v113, v113, v113
        v_mul_f32 v114, v114, v114
        v_mul_f32 v115, v115, v115
        v_mul_f32 v116, v116, v116
        v_mul_f32 v117, v117, v117
        v_mul_f32 v118, v118, v118
        v_mul_f32 v119, v119, v119
        v_mul_f32 v120, v120, v120
        v_mul_f32 v121, v121, v121
        v_mul_f32 v122, v122, v122
        v_mul_f32 v123, v123, v123
        v_mul_f32 v124, v124, v124
        v_mul_f32 v125, v125, v125
        v_mul_f32 v126, v126, v126
        v_mul_f32 v127, v127, v127
        v_mul_f32 v128, v128, v128
        v_mul_f32 v129, v129, v129
        v_mul_f32 v130, v130, v130
        v_mul_f32 v131, v131, v131
        v_mul_f32 v132, v132, v132
        v_mul_f32 v133, v133, v133
        v_mul_f32 v134, v134, v134
        v_mul_f32 v135, v135, v135
        v_mul_f32 v136, v136, v136
        v_mul_f32 v137, v137, v137
        v_mul_f32 v138, v138, v138
        v_mul_f32 v139, v139, v139
        v_mul_f32 v140, v140, v140
        v_mul_f32 v141, v141, v141
        v_mul_f32 v142, v142, v142
        v_mul_f32 v143, v143, v143
        v_mul_f32 v144, v144, v144
        v_mul_f32 v145, v145, v145
        v_mul_f32 v146, v146, v146
        v_mul_f32 v147, v147, v147
        v_mul_f32 v148, v148, v148
        v_mul_f32 v149, v149, v149
        v_mul_f32 v150, v150, v150
        v_mul_f32 v151, v151, v151
        v_mul_f32 v152, v152, v152
        v_mul_f32 v153, v153, v153
        v_mul_f32 v154, v154, v154
        v_mul_f32 v155, v155, v155
        v_mul_f32 v156, v156, v156
        v_mul_f32 v157, v157, v157
        v_mul_f32 v158, v158, v158
        v_mul_f32 v159, v159, v159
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
        v_mov_b32 v4, v80
        v_add_f32 v4, v4, v81
        v_add_f32 v4, v4, v82
        v_add_f32 v4, v4, v83
        v_add_f32 v4, v4, v84
        v_add_f32 v4, v4, v85
        v_add_f32 v4, v4, v86
        v_add_f32 v4, v4, v87
        v_add_f32 v4, v4, v88
        v_add_f32 v4, v4, v89
        v_add_f32 v4, v4, v90
        v_add_f32 v4, v4, v91
        v_add_f32 v4, v4, v92
        v_add_f32 v4, v4, v93
        v_add_f32 v4, v4, v94
        v_add_f32 v4, v4, v95
        v_add_f32 v4, v4, v96
        v_add_f32 v4, v4, v97
        v_add_f32 v4, v4, v98
        v_add_f32 v4, v4, v99
        v_add_f32 v4, v4, v100
        v_add_f32 v4, v4, v101
        v_add_f32 v4, v4, v102
        v_add_f32 v4, v4, v103
        v_add_f32 v4, v4, v104
        v_add_f32 v4, v4, v105
        v_add_f32 v4, v4, v106
        v_add_f32 v4, v4, v107
        v_add_f32 v4, v4, v108
        v_add_f32 v4, v4, v109
        v_add_f32 v4, v4, v110
        v_add_f32 v4, v4, v111
        v_add_f32 v4, v4, v112
        v_add_f32 v4, v4, v113
        v_add_f32 v4, v4, v114
        v_add_f32 v4, v4, v115
        v_add_f32 v4, v4, v116
        v_add_f32 v4, v4, v117
        v_add_f32 v4, v4, v118
        v_add_f32 v4, v4, v119
        v_add_f32 v4, v4, v120
        v_add_f32 v4, v4, v121
        v_add_f32 v4, v4, v122
        v_add_f32 v4, v4, v123
        v_add_f32 v4, v4, v124
        v_add_f32 v4, v4, v125
        v_add_f32 v4, v4, v126
        v_add_f32 v4, v4, v127
        v_add_f32 v4, v4, v128
        v_add_f32 v4, v4, v129
        v_add_f32 v4, v4, v130
        v_add_f32 v4, v4, v131
        v_add_f32 v4, v4, v132
        v_add_f32 v4, v4, v133
        v_add_f32 v4, v4, v134
        v_add_f32 v4, v4, v135
        v_add_f32 v4, v4, v136
        v_add_f32 v4, v4, v137
        v_add_f32 v4, v4, v138
        v_add_f32 v4, v4, v139
        v_add_f32 v4, v4, v140
        v_add_f32 v4, v4, v141
        v_add_f32 v4, v4, v142
        v_add_f32 v4, v4, v143
        v_add_f32 v4, v4, v144
        v_add_f32 v4, v4, v145
        v_add_f32 v4, v4, v146
        v_add_f32 v4, v4, v147
        v_add_f32 v4, v4, v148
        v_add_f32 v4, v4, v149
        v_add_f32 v4, v4, v150
        v_add_f32 v4, v4, v151
        v_add_f32 v4, v4, v152
        v_add_f32 v4, v4, v153
        v_add_f32 v4, v4, v154
        v_add_f32 v4, v4, v155
        v_add_f32 v4, v4, v156
        v_add_f32 v4, v4, v157
        v_add_f32 v4, v4, v158
        v_add_f32 v4, v4, v159
        v_add_f32 v4, v4, v160
        v_add_f32 v4, v4, v161
        v_add_f32 v4, v4, v162
        v_add_f32 v4, v4, v163
        v_add_f32 v4, v4, v164
        v_add_f32 v4, v4, v165
        v_add_f32 v4, v4, v166
        v_add_f32 v4, v4, v167
        v_add_f32 v4, v4, v168
        v_add_f32 v4, v4, v169
        v_add_f32 v4, v4, v170
        v_add_f32 v4, v4, v171
        v_add_f32 v4, v4, v172
        v_add_f32 v4, v4, v173
        v_add_f32 v4, v4, v174
        v_add_f32 v4, v4, v175
        v_add_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v7, v4, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_f32 v4, v4, v7
        s_mov_b32 exec_lo, -1
        v_permlanex16_b32 v5, v4, -1, -1
        v_mov_b32 v5, v4 row_shr:1
        s_mov_b32 exec_lo, 1
        v_mov_b32 v5, 0
        s_mov_b32 exec_lo, -1
        s_mov_b32 s43, 0
.Lround:
        v_add_f32 v4, v5, v80
        v_add_f32 v4, v4, v81
        v_add_f32 v4, v4, v82
        v_add_f32 v4, v4, v83
        v_add_f32 v4, v4, v84
        v_add_f32 v4, v4, v85
        v_add_f32 v4, v4, v86
        v_add_f32 v4, v4, v87
        v_add_f32 v4, v4, v88
        v_add_f32 v4, v4, v89
        v_add_f32 v4, v4, v90
        v_add_f32 v4, v4, v91
        v_add_f32 v4, v4, v92
        v_add_f32 v4, v4, v93
        v_add_f32 v4, v4, v94
        v_add_f32 v4, v4, v95
        v_add_f32 v4, v4, v96
        v_add_f32 v4, v4, v97
        v_add_f32 v4, v4, v98
        v_add_f32 v4, v4, v99
        v_add_f32 v4, v4, v100
        v_add_f32 v4, v4, v101
        v_add_f32 v4, v4, v102
        v_add_f32 v4, v4, v103
        v_add_f32 v4, v4, v104
        v_add_f32 v4, v4, v105
        v_add_f32 v4, v4, v106
        v_add_f32 v4, v4, v107
        v_add_f32 v4, v4, v108
        v_add_f32 v4, v4, v109
        v_add_f32 v4, v4, v110
        v_add_f32 v4, v4, v111
        v_add_f32 v4, v4, v112
        v_add_f32 v4, v4, v113
        v_add_f32 v4, v4, v114
        v_add_f32 v4, v4, v115
        v_add_f32 v4, v4, v116
        v_add_f32 v4, v4, v117
        v_add_f32 v4, v4, v118
        v_add_f32 v4, v4, v119
        v_add_f32 v4, v4, v120
        v_add_f32 v4, v4, v121
        v_add_f32 v4, v4, v122
        v_add_f32 v4, v4, v123
        v_add_f32 v4, v4, v124
        v_add_f32 v4, v4, v125
        v_add_f32 v4, v4, v126
        v_add_f32 v4, v4, v127
        v_add_f32 v4, v4, v128
        v_add_f32 v4, v4, v129
        v_add_f32 v4, v4, v130
        v_add_f32 v4, v4, v131
        v_add_f32 v4, v4, v132
        v_add_f32 v4, v4, v133
        v_add_f32 v4, v4, v134
        v_add_f32 v4, v4, v135
        v_add_f32 v4, v4, v136
        v_add_f32 v4, v4, v137
        v_add_f32 v4, v4, v138
        v_add_f32 v4, v4, v139
        v_add_f32 v4, v4, v140
        v_add_f32 v4, v4, v141
        v_add_f32 v4, v4, v142
        v_add_f32 v4, v4, v143
        v_add_f32 v4, v4, v144
        v_add_f32 v4, v4, v145
        v_add_f32 v4, v4, v146
        v_add_f32 v4, v4, v147
        v_add_f32 v4, v4, v148
        v_add_f32 v4, v4, v149
        v_add_f32 v4, v4, v150
        v_add_f32 v4, v4, v151
        v_add_f32 v4, v4, v152
        v_add_f32 v4, v4, v153
        v_add_f32 v4, v4, v154
        v_add_f32 v4, v4, v155
        v_add_f32 v4, v4, v156
        v_add_f32 v4, v4, v157
        v_add_f32 v4, v4, v158
        v_add_f32 v4, v4, v159
        v_add_f32 v4, v4, v160
        v_add_f32 v4, v4, v161
        v_add_f32 v4, v4, v162
        v_add_f32 v4, v4, v163
        v_add_f32 v4, v4, v164
        v_add_f32 v4, v4, v165
        v_add_f32 v4, v4, v166
        v_add_f32 v4, v4, v167
        v_add_f32 v4, v4, v168
        v_add_f32 v4, v4, v169
        v_add_f32 v4, v4, v170
        v_add_f32 v4, v4, v171
        v_add_f32 v4, v4, v172
        v_add_f32 v4, v4, v173
        v_add_f32 v4, v4, v174
        v_add_f32 v4, v4, v175
        v_permlanex16_b32 v6, v4, -1, -1
        v_mov_b32 v6, v4 row_shr:1
        s_mov_b32 exec_lo, 1
        v_mov_b32 v6, 0
        s_mov_b32 exec_lo, -1
        v_cmp_ne_u32 vcc_lo, v6, v5
        s_cmp_eq_u32 vcc_lo, 0
        s_cbranch_scc1 .Lsettled
        s_add_u32 s43, s43, 1
        s_cmp_gt_u32 s43, 8
        s_cbranch_scc1 .Lstep
        v_sub_f32 v6, v6, v5
        v_add_f32 v6, v6, v6 row_shr:1 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:2 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:4 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v7, v6, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_f32 v6, v6, v7
        s_mov_b32 exec_lo, -1
        v_add_f32 v5, v5, v6
        s_branch .Lround
.Lstep:
        v_mov_b32 v5, v6
        s_branch .Lround
.Lsettled:
        v_readlane_b32 s47, v4, 31
        v_mov_b32 v4, s47
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v4, 0x207
        v_mov_b32 v6, 0
        v_mov_b32 v7, 1
        global_store_dword v6, v7, s[20:21]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s46
        v_mov_b32 v5, 0x45400000
        v_div_scale_f32 v7, null, v5, v5, v4
        v_rcp_f32 v8, v7
        v_xor_b32 v7, 0x80000000, v7
        v_fma_f32 v9, v7, v8, 1.0
        v_fmac_f32 v8, v9, v8
        v_div_scale_f32 v9, vcc_lo, v4, v5, v4
        v_mul_f32 v10, v9, v8
        v_fma_f32 v11, v7, v10, v9
        v_fmac_f32 v10, v11, v8
        v_fmac_f32 v9, v7, v10
        v_div_fmas_f32 v7, v9, v8, v10
        v_div_fixup_f32 v6, v7, v5, v4
        v_add_f32 v6, 0x3727c5ac, v6
        v_sqrt_f32 v7, v6
        v_add_nc_u32 v8, -1, v7
        v_add_nc_u32 v9, 1, v7
        v_fma_f32 v10, -v8, v7, v6
        v_cmp_ge_f32 vcc_lo, 0, v10
        v_fma_f32 v10, -v9, v7, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v8, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v9, vcc_lo
        v_mov_b32 v6, 1.0
        v_div_scale_f32 v8, null, v7, v7, v6
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v6, v7, v6
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        s_wait_alu 0xfffd
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v5, v8, v7, v6
        s_mov_b32 exec_lo, 1
        v_mov_b32 v3, s44
        v_lshlrev_b32 v3, 2, v3
        ds_store_b32 v3, v5 offset:24576
        s_mov_b32 exec_lo, -1
.Lsummed:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v3, 0
        ds_load_b64 v[14:15], v3 offset:24576
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        v_mul_f32 v64, v64, v14
        v_mul_f32 v65, v65, v14
        v_mul_f32 v66, v66, v14
        v_mul_f32 v67, v67, v14
        v_mul_f32 v64, v64, v36
        v_mul_f32 v65, v65, v37
        v_mul_f32 v66, v66, v38
        v_mul_f32 v67, v67, v39
        global_store_dwordx4 v2, v[64:67], s[10:11] offset:0
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lhere
        global_store_dwordx4 v2, v[64:67], s[56:57]
.Lhere:
        // the codes of the first read, for this card and for another one
        s_or_b64 s[54:55], s[48:49], s[50:51]
        s_or_b64 s[54:55], s[54:55], s[52:53]
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lrows
        v_lshlrev_b32 v3, 2, v0
        s_and_b32 s46, ttmp9, 15
        v_lshrrev_b32 v80, 5, v3
        v_mul_u32_u24 v93, 1088, v80
        v_and_b32 v80, 7, v3
        v_add_nc_u32 v92, v93, v80
        v_bfe_u32 v80, v3, 4, 1
        v_lshl_add_u32 v92, v80, 3, v92
        v_bfe_u32 v80, v3, 3, 1
        v_lshl_add_u32 v92, v80, 8, v92
        s_wait_alu 0xfffe
        s_lshl_b32 s47, s46, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v92, s47, v92
        s_lshl_b32 s47, s46, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v93, s47, v93
        s_lshr_b32 s45, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s46, s45, 104448
        s_cmp_eq_u64 s[48:49], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s46, 0, s46
        s_wait_alu 0xfffe
        s_add_u32 s48, s48, s46
        s_addc_u32 s49, s49, 0
        s_lshr_b32 s45, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s46, s45, 104448
        s_cmp_eq_u64 s[50:51], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s46, 0, s46
        s_wait_alu 0xfffe
        s_add_u32 s50, s50, s46
        s_addc_u32 s51, s51, 0
        s_lshr_b32 s45, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s46, s45, 104448
        s_cmp_eq_u64 s[52:53], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s46, 0, s46
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s46
        s_addc_u32 s53, s53, 0
        v_maximum_f32 v82, |v64|, |v65|
        v_maximum3_f32 v82, v82, |v66|, |v67|
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v83, 0x46fefe00
        v_div_scale_f32 v84, null, v83, v83, v82
        v_rcp_f32 v85, v84
        v_xor_b32 v84, 0x80000000, v84
        v_fma_f32 v86, v84, v85, 1.0
        v_fmac_f32 v85, v86, v85
        v_div_scale_f32 v86, vcc_lo, v82, v83, v82
        v_mul_f32 v87, v86, v85
        v_fma_f32 v88, v84, v87, v86
        v_fmac_f32 v87, v88, v85
        v_fmac_f32 v86, v84, v87
        s_wait_alu 0xfffd
        v_div_fmas_f32 v84, v86, v85, v87
        v_div_fixup_f32 v80, v84, v83, v82
        v_div_scale_f32 v84, null, v82, v82, v83
        v_rcp_f32 v85, v84
        v_xor_b32 v84, 0x80000000, v84
        v_fma_f32 v86, v84, v85, 1.0
        v_fmac_f32 v85, v86, v85
        v_div_scale_f32 v86, vcc_lo, v83, v82, v83
        v_mul_f32 v87, v86, v85
        v_fma_f32 v88, v84, v87, v86
        v_fmac_f32 v87, v88, v85
        v_fmac_f32 v86, v84, v87
        s_wait_alu 0xfffd
        v_div_fmas_f32 v84, v86, v85, v87
        v_div_fixup_f32 v81, v84, v82, v83
        v_cmp_class_f32 s46, v82, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v82
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v80, v80, 0, s47
        v_cndmask_b32_e64 v80, v80, 0x7fc00000, s46
        v_mul_f32 v64, v64, v81
        v_mul_f32 v65, v65, v81
        v_mul_f32 v66, v66, v81
        v_mul_f32 v67, v67, v81
        v_add_f32 v64, 0x4b400080, v64
        v_add_f32 v65, 0x4b400080, v65
        v_add_f32 v66, 0x4b400080, v66
        v_add_f32 v67, 0x4b400080, v67
        v_perm_b32 v88, v65, v64, 0x0c0c0501
        v_perm_b32 v84, v67, v66, 0x05010c0c
        v_or_b32 v88, v88, v84
        v_perm_b32 v90, v65, v64, 0x0c0c0400
        v_perm_b32 v84, v67, v66, 0x04000c0c
        v_or_b32 v90, v90, v84
        v_xor_b32 v90, 0x80808080, v90
        v_mov_b32 v83, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v88, v88, v83, vcc_lo
        v_cndmask_b32 v90, v90, v83, vcc_lo
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Lpast48
        global_store_dword v92, v88, s[48:49] offset:64
        global_store_dword v92, v90, s[48:49] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v93, v80, s[48:49]
        s_mov_b32 exec_lo, -1
.Lpast48:
        s_cmp_eq_u64 s[50:51], 0
        s_cbranch_scc1 .Lpast50
        global_store_dword v92, v88, s[50:51] offset:64
        global_store_dword v92, v90, s[50:51] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v93, v80, s[50:51]
        s_mov_b32 exec_lo, -1
.Lpast50:
.Lrows:
        s_cmp_eq_u32 s42, 1
        s_cbranch_scc1 .Ldone
        v_mul_f32 v68, v68, v15
        v_mul_f32 v69, v69, v15
        v_mul_f32 v70, v70, v15
        v_mul_f32 v71, v71, v15
        v_mul_f32 v68, v68, v40
        v_mul_f32 v69, v69, v41
        v_mul_f32 v70, v70, v42
        v_mul_f32 v71, v71, v43
        global_store_dwordx4 v2, v[68:71], s[12:13] offset:0
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Ldone
        v_maximum_f32 v82, |v68|, |v69|
        v_maximum3_f32 v82, v82, |v70|, |v71|
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v82, v82, v82 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v83, 0x46fefe00
        v_div_scale_f32 v84, null, v83, v83, v82
        v_rcp_f32 v85, v84
        v_xor_b32 v84, 0x80000000, v84
        v_fma_f32 v86, v84, v85, 1.0
        v_fmac_f32 v85, v86, v85
        v_div_scale_f32 v86, vcc_lo, v82, v83, v82
        v_mul_f32 v87, v86, v85
        v_fma_f32 v88, v84, v87, v86
        v_fmac_f32 v87, v88, v85
        v_fmac_f32 v86, v84, v87
        s_wait_alu 0xfffd
        v_div_fmas_f32 v84, v86, v85, v87
        v_div_fixup_f32 v80, v84, v83, v82
        v_div_scale_f32 v84, null, v82, v82, v83
        v_rcp_f32 v85, v84
        v_xor_b32 v84, 0x80000000, v84
        v_fma_f32 v86, v84, v85, 1.0
        v_fmac_f32 v85, v86, v85
        v_div_scale_f32 v86, vcc_lo, v83, v82, v83
        v_mul_f32 v87, v86, v85
        v_fma_f32 v88, v84, v87, v86
        v_fmac_f32 v87, v88, v85
        v_fmac_f32 v86, v84, v87
        s_wait_alu 0xfffd
        v_div_fmas_f32 v84, v86, v85, v87
        v_div_fixup_f32 v81, v84, v82, v83
        v_cmp_class_f32 s46, v82, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v82
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v80, v80, 0, s47
        v_cndmask_b32_e64 v80, v80, 0x7fc00000, s46
        v_mul_f32 v68, v68, v81
        v_mul_f32 v69, v69, v81
        v_mul_f32 v70, v70, v81
        v_mul_f32 v71, v71, v81
        v_add_f32 v68, 0x4b400080, v68
        v_add_f32 v69, 0x4b400080, v69
        v_add_f32 v70, 0x4b400080, v70
        v_add_f32 v71, 0x4b400080, v71
        v_perm_b32 v88, v69, v68, 0x0c0c0501
        v_perm_b32 v84, v71, v70, 0x05010c0c
        v_or_b32 v88, v88, v84
        v_perm_b32 v90, v69, v68, 0x0c0c0400
        v_perm_b32 v84, v71, v70, 0x04000c0c
        v_or_b32 v90, v90, v84
        v_xor_b32 v90, 0x80808080, v90
        v_mov_b32 v83, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v88, v88, v83, vcc_lo
        v_cndmask_b32 v90, v90, v83, vcc_lo
        global_store_dword v92, v88, s[52:53] offset:64
        global_store_dword v92, v90, s[52:53] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v93, v80, s[52:53]
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
