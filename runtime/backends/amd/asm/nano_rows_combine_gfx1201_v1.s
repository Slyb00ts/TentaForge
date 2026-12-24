// =============================================================================
// File: nano_rows_combine_gfx1201_v1.s
// Description: The weighted and normalized sum of the ten expert rows of a token, eight rows a wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_rows_combine_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        v_and_b32 v0, 31, v0
        s_lshl_b32 s43, ttmp9, 3
        v_lshrrev_b32 v5, 2, v0
        s_wait_kmcnt 0x0
        v_or_b32 v5, s43, v5
        v_cmpx_gt_u32 s16, v5
        v_and_b32 v3, 3, v0
        v_lshlrev_b32 v3, 4, v3
        v_mul_u32_u24 v1, 40, v5
        v_mul_u32_u24 v2, 3072, v5
        v_add_nc_u32 v2, v2, v3
        v_lshlrev_b32 v4, 2, v5
        v_mov_b32 v14, 0
        global_load_dwordx4 v[16:19], v1, s[6:7]
        global_load_dwordx4 v[20:23], v1, s[6:7] offset:16
        global_load_dwordx2 v[24:25], v1, s[6:7] offset:32
        global_load_dwordx4 v[32:35], v1, s[8:9]
        global_load_dwordx4 v[36:39], v1, s[8:9] offset:16
        global_load_dwordx2 v[40:41], v1, s[8:9] offset:32
        s_mov_b64 s[48:49], s[10:11]
        s_wait_loadcnt 0x0
        v_mul_u32_u24 v16, 3072, v16
        v_add_nc_u32 v16, v16, v3
        v_mul_u32_u24 v17, 3072, v17
        v_add_nc_u32 v17, v17, v3
        v_mul_u32_u24 v18, 3072, v18
        v_add_nc_u32 v18, v18, v3
        v_mul_u32_u24 v19, 3072, v19
        v_add_nc_u32 v19, v19, v3
        v_mul_u32_u24 v20, 3072, v20
        v_add_nc_u32 v20, v20, v3
        v_mul_u32_u24 v21, 3072, v21
        v_add_nc_u32 v21, v21, v3
        v_mul_u32_u24 v22, 3072, v22
        v_add_nc_u32 v22, v22, v3
        v_mul_u32_u24 v23, 3072, v23
        v_add_nc_u32 v23, v23, v3
        v_mul_u32_u24 v24, 3072, v24
        v_add_nc_u32 v24, v24, v3
        v_mul_u32_u24 v25, 3072, v25
        v_add_nc_u32 v25, v25, v3
        global_load_dwordx4 v[64:67], v16, s[4:5] offset:0
        global_load_dwordx4 v[68:71], v17, s[4:5] offset:0
        global_load_dwordx4 v[72:75], v18, s[4:5] offset:0
        global_load_dwordx4 v[76:79], v19, s[4:5] offset:0
        global_load_dwordx4 v[80:83], v20, s[4:5] offset:0
        global_load_dwordx4 v[84:87], v21, s[4:5] offset:0
        global_load_dwordx4 v[88:91], v22, s[4:5] offset:0
        global_load_dwordx4 v[92:95], v23, s[4:5] offset:0
        global_load_dwordx4 v[96:99], v24, s[4:5] offset:0
        global_load_dwordx4 v[100:103], v25, s[4:5] offset:0
        global_load_dwordx4 v[104:107], v16, s[4:5] offset:64
        global_load_dwordx4 v[108:111], v17, s[4:5] offset:64
        global_load_dwordx4 v[112:115], v18, s[4:5] offset:64
        global_load_dwordx4 v[116:119], v19, s[4:5] offset:64
        global_load_dwordx4 v[120:123], v20, s[4:5] offset:64
        global_load_dwordx4 v[124:127], v21, s[4:5] offset:64
        global_load_dwordx4 v[128:131], v22, s[4:5] offset:64
        global_load_dwordx4 v[132:135], v23, s[4:5] offset:64
        global_load_dwordx4 v[136:139], v24, s[4:5] offset:64
        global_load_dwordx4 v[140:143], v25, s[4:5] offset:64
        global_load_dwordx4 v[144:147], v16, s[4:5] offset:128
        global_load_dwordx4 v[148:151], v17, s[4:5] offset:128
        global_load_dwordx4 v[152:155], v18, s[4:5] offset:128
        global_load_dwordx4 v[156:159], v19, s[4:5] offset:128
        global_load_dwordx4 v[160:163], v20, s[4:5] offset:128
        global_load_dwordx4 v[164:167], v21, s[4:5] offset:128
        global_load_dwordx4 v[168:171], v22, s[4:5] offset:128
        global_load_dwordx4 v[172:175], v23, s[4:5] offset:128
        global_load_dwordx4 v[176:179], v24, s[4:5] offset:128
        global_load_dwordx4 v[180:183], v25, s[4:5] offset:128
        global_load_dwordx4 v[184:187], v16, s[4:5] offset:192
        global_load_dwordx4 v[188:191], v17, s[4:5] offset:192
        global_load_dwordx4 v[192:195], v18, s[4:5] offset:192
        global_load_dwordx4 v[196:199], v19, s[4:5] offset:192
        global_load_dwordx4 v[200:203], v20, s[4:5] offset:192
        global_load_dwordx4 v[204:207], v21, s[4:5] offset:192
        global_load_dwordx4 v[208:211], v22, s[4:5] offset:192
        global_load_dwordx4 v[212:215], v23, s[4:5] offset:192
        global_load_dwordx4 v[216:219], v24, s[4:5] offset:192
        global_load_dwordx4 v[220:223], v25, s[4:5] offset:192
        s_mov_b32 s47, 12
.Lwalk:
        s_wait_loadcnt 0x1e
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mul_f32 v64, v64, v32
        v_mul_f32 v65, v65, v32
        v_mul_f32 v66, v66, v32
        v_mul_f32 v67, v67, v32
        v_mul_f32 v68, v68, v33
        v_mul_f32 v69, v69, v33
        v_mul_f32 v70, v70, v33
        v_mul_f32 v71, v71, v33
        v_mul_f32 v72, v72, v34
        v_mul_f32 v73, v73, v34
        v_mul_f32 v74, v74, v34
        v_mul_f32 v75, v75, v34
        v_mul_f32 v76, v76, v35
        v_mul_f32 v77, v77, v35
        v_mul_f32 v78, v78, v35
        v_mul_f32 v79, v79, v35
        v_mul_f32 v80, v80, v36
        v_mul_f32 v81, v81, v36
        v_mul_f32 v82, v82, v36
        v_mul_f32 v83, v83, v36
        v_mul_f32 v84, v84, v37
        v_mul_f32 v85, v85, v37
        v_mul_f32 v86, v86, v37
        v_mul_f32 v87, v87, v37
        v_mul_f32 v88, v88, v38
        v_mul_f32 v89, v89, v38
        v_mul_f32 v90, v90, v38
        v_mul_f32 v91, v91, v38
        v_mul_f32 v92, v92, v39
        v_mul_f32 v93, v93, v39
        v_mul_f32 v94, v94, v39
        v_mul_f32 v95, v95, v39
        v_mul_f32 v96, v96, v40
        v_mul_f32 v97, v97, v40
        v_mul_f32 v98, v98, v40
        v_mul_f32 v99, v99, v40
        v_mul_f32 v100, v100, v41
        v_mul_f32 v101, v101, v41
        v_mul_f32 v102, v102, v41
        v_mul_f32 v103, v103, v41
        v_add_f32 v48, v48, v64
        v_add_f32 v49, v49, v65
        v_add_f32 v50, v50, v66
        v_add_f32 v51, v51, v67
        v_add_f32 v48, v48, v68
        v_add_f32 v49, v49, v69
        v_add_f32 v50, v50, v70
        v_add_f32 v51, v51, v71
        v_add_f32 v48, v48, v72
        v_add_f32 v49, v49, v73
        v_add_f32 v50, v50, v74
        v_add_f32 v51, v51, v75
        v_add_f32 v48, v48, v76
        v_add_f32 v49, v49, v77
        v_add_f32 v50, v50, v78
        v_add_f32 v51, v51, v79
        v_add_f32 v48, v48, v80
        v_add_f32 v49, v49, v81
        v_add_f32 v50, v50, v82
        v_add_f32 v51, v51, v83
        v_add_f32 v48, v48, v84
        v_add_f32 v49, v49, v85
        v_add_f32 v50, v50, v86
        v_add_f32 v51, v51, v87
        v_add_f32 v48, v48, v88
        v_add_f32 v49, v49, v89
        v_add_f32 v50, v50, v90
        v_add_f32 v51, v51, v91
        v_add_f32 v48, v48, v92
        v_add_f32 v49, v49, v93
        v_add_f32 v50, v50, v94
        v_add_f32 v51, v51, v95
        v_add_f32 v48, v48, v96
        v_add_f32 v49, v49, v97
        v_add_f32 v50, v50, v98
        v_add_f32 v51, v51, v99
        v_add_f32 v48, v48, v100
        v_add_f32 v49, v49, v101
        v_add_f32 v50, v50, v102
        v_add_f32 v51, v51, v103
        global_store_dwordx4 v2, v[48:51], s[10:11] offset:0
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[64:67], v16, s[4:5] offset:256
        global_load_dwordx4 v[68:71], v17, s[4:5] offset:256
        global_load_dwordx4 v[72:75], v18, s[4:5] offset:256
        global_load_dwordx4 v[76:79], v19, s[4:5] offset:256
        global_load_dwordx4 v[80:83], v20, s[4:5] offset:256
        global_load_dwordx4 v[84:87], v21, s[4:5] offset:256
        global_load_dwordx4 v[88:91], v22, s[4:5] offset:256
        global_load_dwordx4 v[92:95], v23, s[4:5] offset:256
        global_load_dwordx4 v[96:99], v24, s[4:5] offset:256
        global_load_dwordx4 v[100:103], v25, s[4:5] offset:256
        s_wait_loadcnt 0x1e
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mul_f32 v104, v104, v32
        v_mul_f32 v105, v105, v32
        v_mul_f32 v106, v106, v32
        v_mul_f32 v107, v107, v32
        v_mul_f32 v108, v108, v33
        v_mul_f32 v109, v109, v33
        v_mul_f32 v110, v110, v33
        v_mul_f32 v111, v111, v33
        v_mul_f32 v112, v112, v34
        v_mul_f32 v113, v113, v34
        v_mul_f32 v114, v114, v34
        v_mul_f32 v115, v115, v34
        v_mul_f32 v116, v116, v35
        v_mul_f32 v117, v117, v35
        v_mul_f32 v118, v118, v35
        v_mul_f32 v119, v119, v35
        v_mul_f32 v120, v120, v36
        v_mul_f32 v121, v121, v36
        v_mul_f32 v122, v122, v36
        v_mul_f32 v123, v123, v36
        v_mul_f32 v124, v124, v37
        v_mul_f32 v125, v125, v37
        v_mul_f32 v126, v126, v37
        v_mul_f32 v127, v127, v37
        v_mul_f32 v128, v128, v38
        v_mul_f32 v129, v129, v38
        v_mul_f32 v130, v130, v38
        v_mul_f32 v131, v131, v38
        v_mul_f32 v132, v132, v39
        v_mul_f32 v133, v133, v39
        v_mul_f32 v134, v134, v39
        v_mul_f32 v135, v135, v39
        v_mul_f32 v136, v136, v40
        v_mul_f32 v137, v137, v40
        v_mul_f32 v138, v138, v40
        v_mul_f32 v139, v139, v40
        v_mul_f32 v140, v140, v41
        v_mul_f32 v141, v141, v41
        v_mul_f32 v142, v142, v41
        v_mul_f32 v143, v143, v41
        v_add_f32 v48, v48, v104
        v_add_f32 v49, v49, v105
        v_add_f32 v50, v50, v106
        v_add_f32 v51, v51, v107
        v_add_f32 v48, v48, v108
        v_add_f32 v49, v49, v109
        v_add_f32 v50, v50, v110
        v_add_f32 v51, v51, v111
        v_add_f32 v48, v48, v112
        v_add_f32 v49, v49, v113
        v_add_f32 v50, v50, v114
        v_add_f32 v51, v51, v115
        v_add_f32 v48, v48, v116
        v_add_f32 v49, v49, v117
        v_add_f32 v50, v50, v118
        v_add_f32 v51, v51, v119
        v_add_f32 v48, v48, v120
        v_add_f32 v49, v49, v121
        v_add_f32 v50, v50, v122
        v_add_f32 v51, v51, v123
        v_add_f32 v48, v48, v124
        v_add_f32 v49, v49, v125
        v_add_f32 v50, v50, v126
        v_add_f32 v51, v51, v127
        v_add_f32 v48, v48, v128
        v_add_f32 v49, v49, v129
        v_add_f32 v50, v50, v130
        v_add_f32 v51, v51, v131
        v_add_f32 v48, v48, v132
        v_add_f32 v49, v49, v133
        v_add_f32 v50, v50, v134
        v_add_f32 v51, v51, v135
        v_add_f32 v48, v48, v136
        v_add_f32 v49, v49, v137
        v_add_f32 v50, v50, v138
        v_add_f32 v51, v51, v139
        v_add_f32 v48, v48, v140
        v_add_f32 v49, v49, v141
        v_add_f32 v50, v50, v142
        v_add_f32 v51, v51, v143
        global_store_dwordx4 v2, v[48:51], s[10:11] offset:64
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[104:107], v16, s[4:5] offset:320
        global_load_dwordx4 v[108:111], v17, s[4:5] offset:320
        global_load_dwordx4 v[112:115], v18, s[4:5] offset:320
        global_load_dwordx4 v[116:119], v19, s[4:5] offset:320
        global_load_dwordx4 v[120:123], v20, s[4:5] offset:320
        global_load_dwordx4 v[124:127], v21, s[4:5] offset:320
        global_load_dwordx4 v[128:131], v22, s[4:5] offset:320
        global_load_dwordx4 v[132:135], v23, s[4:5] offset:320
        global_load_dwordx4 v[136:139], v24, s[4:5] offset:320
        global_load_dwordx4 v[140:143], v25, s[4:5] offset:320
        s_wait_loadcnt 0x1e
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mul_f32 v144, v144, v32
        v_mul_f32 v145, v145, v32
        v_mul_f32 v146, v146, v32
        v_mul_f32 v147, v147, v32
        v_mul_f32 v148, v148, v33
        v_mul_f32 v149, v149, v33
        v_mul_f32 v150, v150, v33
        v_mul_f32 v151, v151, v33
        v_mul_f32 v152, v152, v34
        v_mul_f32 v153, v153, v34
        v_mul_f32 v154, v154, v34
        v_mul_f32 v155, v155, v34
        v_mul_f32 v156, v156, v35
        v_mul_f32 v157, v157, v35
        v_mul_f32 v158, v158, v35
        v_mul_f32 v159, v159, v35
        v_mul_f32 v160, v160, v36
        v_mul_f32 v161, v161, v36
        v_mul_f32 v162, v162, v36
        v_mul_f32 v163, v163, v36
        v_mul_f32 v164, v164, v37
        v_mul_f32 v165, v165, v37
        v_mul_f32 v166, v166, v37
        v_mul_f32 v167, v167, v37
        v_mul_f32 v168, v168, v38
        v_mul_f32 v169, v169, v38
        v_mul_f32 v170, v170, v38
        v_mul_f32 v171, v171, v38
        v_mul_f32 v172, v172, v39
        v_mul_f32 v173, v173, v39
        v_mul_f32 v174, v174, v39
        v_mul_f32 v175, v175, v39
        v_mul_f32 v176, v176, v40
        v_mul_f32 v177, v177, v40
        v_mul_f32 v178, v178, v40
        v_mul_f32 v179, v179, v40
        v_mul_f32 v180, v180, v41
        v_mul_f32 v181, v181, v41
        v_mul_f32 v182, v182, v41
        v_mul_f32 v183, v183, v41
        v_add_f32 v48, v48, v144
        v_add_f32 v49, v49, v145
        v_add_f32 v50, v50, v146
        v_add_f32 v51, v51, v147
        v_add_f32 v48, v48, v148
        v_add_f32 v49, v49, v149
        v_add_f32 v50, v50, v150
        v_add_f32 v51, v51, v151
        v_add_f32 v48, v48, v152
        v_add_f32 v49, v49, v153
        v_add_f32 v50, v50, v154
        v_add_f32 v51, v51, v155
        v_add_f32 v48, v48, v156
        v_add_f32 v49, v49, v157
        v_add_f32 v50, v50, v158
        v_add_f32 v51, v51, v159
        v_add_f32 v48, v48, v160
        v_add_f32 v49, v49, v161
        v_add_f32 v50, v50, v162
        v_add_f32 v51, v51, v163
        v_add_f32 v48, v48, v164
        v_add_f32 v49, v49, v165
        v_add_f32 v50, v50, v166
        v_add_f32 v51, v51, v167
        v_add_f32 v48, v48, v168
        v_add_f32 v49, v49, v169
        v_add_f32 v50, v50, v170
        v_add_f32 v51, v51, v171
        v_add_f32 v48, v48, v172
        v_add_f32 v49, v49, v173
        v_add_f32 v50, v50, v174
        v_add_f32 v51, v51, v175
        v_add_f32 v48, v48, v176
        v_add_f32 v49, v49, v177
        v_add_f32 v50, v50, v178
        v_add_f32 v51, v51, v179
        v_add_f32 v48, v48, v180
        v_add_f32 v49, v49, v181
        v_add_f32 v50, v50, v182
        v_add_f32 v51, v51, v183
        global_store_dwordx4 v2, v[48:51], s[10:11] offset:128
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[144:147], v16, s[4:5] offset:384
        global_load_dwordx4 v[148:151], v17, s[4:5] offset:384
        global_load_dwordx4 v[152:155], v18, s[4:5] offset:384
        global_load_dwordx4 v[156:159], v19, s[4:5] offset:384
        global_load_dwordx4 v[160:163], v20, s[4:5] offset:384
        global_load_dwordx4 v[164:167], v21, s[4:5] offset:384
        global_load_dwordx4 v[168:171], v22, s[4:5] offset:384
        global_load_dwordx4 v[172:175], v23, s[4:5] offset:384
        global_load_dwordx4 v[176:179], v24, s[4:5] offset:384
        global_load_dwordx4 v[180:183], v25, s[4:5] offset:384
        s_wait_loadcnt 0x1e
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mul_f32 v184, v184, v32
        v_mul_f32 v185, v185, v32
        v_mul_f32 v186, v186, v32
        v_mul_f32 v187, v187, v32
        v_mul_f32 v188, v188, v33
        v_mul_f32 v189, v189, v33
        v_mul_f32 v190, v190, v33
        v_mul_f32 v191, v191, v33
        v_mul_f32 v192, v192, v34
        v_mul_f32 v193, v193, v34
        v_mul_f32 v194, v194, v34
        v_mul_f32 v195, v195, v34
        v_mul_f32 v196, v196, v35
        v_mul_f32 v197, v197, v35
        v_mul_f32 v198, v198, v35
        v_mul_f32 v199, v199, v35
        v_mul_f32 v200, v200, v36
        v_mul_f32 v201, v201, v36
        v_mul_f32 v202, v202, v36
        v_mul_f32 v203, v203, v36
        v_mul_f32 v204, v204, v37
        v_mul_f32 v205, v205, v37
        v_mul_f32 v206, v206, v37
        v_mul_f32 v207, v207, v37
        v_mul_f32 v208, v208, v38
        v_mul_f32 v209, v209, v38
        v_mul_f32 v210, v210, v38
        v_mul_f32 v211, v211, v38
        v_mul_f32 v212, v212, v39
        v_mul_f32 v213, v213, v39
        v_mul_f32 v214, v214, v39
        v_mul_f32 v215, v215, v39
        v_mul_f32 v216, v216, v40
        v_mul_f32 v217, v217, v40
        v_mul_f32 v218, v218, v40
        v_mul_f32 v219, v219, v40
        v_mul_f32 v220, v220, v41
        v_mul_f32 v221, v221, v41
        v_mul_f32 v222, v222, v41
        v_mul_f32 v223, v223, v41
        v_add_f32 v48, v48, v184
        v_add_f32 v49, v49, v185
        v_add_f32 v50, v50, v186
        v_add_f32 v51, v51, v187
        v_add_f32 v48, v48, v188
        v_add_f32 v49, v49, v189
        v_add_f32 v50, v50, v190
        v_add_f32 v51, v51, v191
        v_add_f32 v48, v48, v192
        v_add_f32 v49, v49, v193
        v_add_f32 v50, v50, v194
        v_add_f32 v51, v51, v195
        v_add_f32 v48, v48, v196
        v_add_f32 v49, v49, v197
        v_add_f32 v50, v50, v198
        v_add_f32 v51, v51, v199
        v_add_f32 v48, v48, v200
        v_add_f32 v49, v49, v201
        v_add_f32 v50, v50, v202
        v_add_f32 v51, v51, v203
        v_add_f32 v48, v48, v204
        v_add_f32 v49, v49, v205
        v_add_f32 v50, v50, v206
        v_add_f32 v51, v51, v207
        v_add_f32 v48, v48, v208
        v_add_f32 v49, v49, v209
        v_add_f32 v50, v50, v210
        v_add_f32 v51, v51, v211
        v_add_f32 v48, v48, v212
        v_add_f32 v49, v49, v213
        v_add_f32 v50, v50, v214
        v_add_f32 v51, v51, v215
        v_add_f32 v48, v48, v216
        v_add_f32 v49, v49, v217
        v_add_f32 v50, v50, v218
        v_add_f32 v51, v51, v219
        v_add_f32 v48, v48, v220
        v_add_f32 v49, v49, v221
        v_add_f32 v50, v50, v222
        v_add_f32 v51, v51, v223
        global_store_dwordx4 v2, v[48:51], s[10:11] offset:192
        v_mul_f32 v48, v48, v48
        v_mul_f32 v49, v49, v49
        v_mul_f32 v50, v50, v50
        v_mul_f32 v51, v51, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        v_add_f32_dpp v14, v14, v48 quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v49
        v_add_f32 v14, v14, v50
        v_add_f32 v14, v14, v51
        global_load_dwordx4 v[184:187], v16, s[4:5] offset:448
        global_load_dwordx4 v[188:191], v17, s[4:5] offset:448
        global_load_dwordx4 v[192:195], v18, s[4:5] offset:448
        global_load_dwordx4 v[196:199], v19, s[4:5] offset:448
        global_load_dwordx4 v[200:203], v20, s[4:5] offset:448
        global_load_dwordx4 v[204:207], v21, s[4:5] offset:448
        global_load_dwordx4 v[208:211], v22, s[4:5] offset:448
        global_load_dwordx4 v[212:215], v23, s[4:5] offset:448
        global_load_dwordx4 v[216:219], v24, s[4:5] offset:448
        global_load_dwordx4 v[220:223], v25, s[4:5] offset:448
        s_add_u32 s4, s4, 256
        s_addc_u32 s5, s5, 0
        s_add_u32 s10, s10, 256
        s_addc_u32 s11, s11, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lwalk
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32_dpp v14, v14 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v14, 0x207
        v_mov_b32 v7, 1
        global_store_dword v4, v7, s[14:15]
        s_mov_b32 exec_lo, s46
        v_mov_b32 v6, 0x44400000
        v_div_scale_f32 v8, null, v6, v6, v14
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v14, v6, v14
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v7, v8, v6, v14
        v_add_f32 v7, 0x3727c5ac, v7
        v_sqrt_f32 v8, v7
        v_add_nc_u32 v9, -1, v8
        v_add_nc_u32 v10, 1, v8
        v_fma_f32 v11, -v9, v8, v7
        v_cmp_ge_f32 vcc_lo, 0, v11
        v_fma_f32 v11, -v10, v8, v7
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v11
        v_cndmask_b32 v8, v8, v10, vcc_lo
        v_mov_b32 v7, 1.0
        v_div_scale_f32 v9, null, v8, v8, v7
        v_rcp_f32 v10, v9
        v_xor_b32 v9, 0x80000000, v9
        v_fma_f32 v11, v9, v10, 1.0
        v_fmac_f32 v10, v11, v10
        v_div_scale_f32 v11, vcc_lo, v7, v8, v7
        v_mul_f32 v12, v11, v10
        v_fma_f32 v13, v9, v12, v11
        v_fmac_f32 v12, v13, v10
        v_fmac_f32 v11, v9, v12
        v_div_fmas_f32 v9, v11, v10, v12
        v_div_fixup_f32 v5, v9, v8, v7
        global_load_dwordx4 v[80:83], v2, s[48:49] offset:0
        global_load_dwordx4 v[96:99], v3, s[12:13] offset:0
        global_load_dwordx4 v[84:87], v2, s[48:49] offset:64
        global_load_dwordx4 v[100:103], v3, s[12:13] offset:64
        global_load_dwordx4 v[88:91], v2, s[48:49] offset:128
        global_load_dwordx4 v[104:107], v3, s[12:13] offset:128
        global_load_dwordx4 v[92:95], v2, s[48:49] offset:192
        global_load_dwordx4 v[108:111], v3, s[12:13] offset:192
        global_load_dwordx4 v[112:115], v2, s[48:49] offset:256
        global_load_dwordx4 v[128:131], v3, s[12:13] offset:256
        global_load_dwordx4 v[116:119], v2, s[48:49] offset:320
        global_load_dwordx4 v[132:135], v3, s[12:13] offset:320
        global_load_dwordx4 v[120:123], v2, s[48:49] offset:384
        global_load_dwordx4 v[136:139], v3, s[12:13] offset:384
        global_load_dwordx4 v[124:127], v2, s[48:49] offset:448
        global_load_dwordx4 v[140:143], v3, s[12:13] offset:448
        global_load_dwordx4 v[144:147], v2, s[48:49] offset:512
        global_load_dwordx4 v[160:163], v3, s[12:13] offset:512
        global_load_dwordx4 v[148:151], v2, s[48:49] offset:576
        global_load_dwordx4 v[164:167], v3, s[12:13] offset:576
        global_load_dwordx4 v[152:155], v2, s[48:49] offset:640
        global_load_dwordx4 v[168:171], v3, s[12:13] offset:640
        global_load_dwordx4 v[156:159], v2, s[48:49] offset:704
        global_load_dwordx4 v[172:175], v3, s[12:13] offset:704
        global_load_dwordx4 v[176:179], v2, s[48:49] offset:768
        global_load_dwordx4 v[192:195], v3, s[12:13] offset:768
        global_load_dwordx4 v[180:183], v2, s[48:49] offset:832
        global_load_dwordx4 v[196:199], v3, s[12:13] offset:832
        global_load_dwordx4 v[184:187], v2, s[48:49] offset:896
        global_load_dwordx4 v[200:203], v3, s[12:13] offset:896
        global_load_dwordx4 v[188:191], v2, s[48:49] offset:960
        global_load_dwordx4 v[204:207], v3, s[12:13] offset:960
        s_mov_b32 s47, 3
.Lnorm:
        s_wait_loadcnt 0x18
        v_mul_f32 v80, v80, v5
        v_mul_f32 v81, v81, v5
        v_mul_f32 v82, v82, v5
        v_mul_f32 v83, v83, v5
        v_mul_f32 v84, v84, v5
        v_mul_f32 v85, v85, v5
        v_mul_f32 v86, v86, v5
        v_mul_f32 v87, v87, v5
        v_mul_f32 v88, v88, v5
        v_mul_f32 v89, v89, v5
        v_mul_f32 v90, v90, v5
        v_mul_f32 v91, v91, v5
        v_mul_f32 v92, v92, v5
        v_mul_f32 v93, v93, v5
        v_mul_f32 v94, v94, v5
        v_mul_f32 v95, v95, v5
        v_mul_f32 v80, v80, v96
        v_mul_f32 v81, v81, v97
        v_mul_f32 v82, v82, v98
        v_mul_f32 v83, v83, v99
        v_mul_f32 v84, v84, v100
        v_mul_f32 v85, v85, v101
        v_mul_f32 v86, v86, v102
        v_mul_f32 v87, v87, v103
        v_mul_f32 v88, v88, v104
        v_mul_f32 v89, v89, v105
        v_mul_f32 v90, v90, v106
        v_mul_f32 v91, v91, v107
        v_mul_f32 v92, v92, v108
        v_mul_f32 v93, v93, v109
        v_mul_f32 v94, v94, v110
        v_mul_f32 v95, v95, v111
        global_store_dwordx4 v2, v[80:83], s[48:49] offset:0
        global_store_dwordx4 v2, v[84:87], s[48:49] offset:64
        global_store_dwordx4 v2, v[88:91], s[48:49] offset:128
        global_store_dwordx4 v2, v[92:95], s[48:49] offset:192
        global_load_dwordx4 v[80:83], v2, s[48:49] offset:1024
        global_load_dwordx4 v[96:99], v3, s[12:13] offset:1024
        global_load_dwordx4 v[84:87], v2, s[48:49] offset:1088
        global_load_dwordx4 v[100:103], v3, s[12:13] offset:1088
        global_load_dwordx4 v[88:91], v2, s[48:49] offset:1152
        global_load_dwordx4 v[104:107], v3, s[12:13] offset:1152
        global_load_dwordx4 v[92:95], v2, s[48:49] offset:1216
        global_load_dwordx4 v[108:111], v3, s[12:13] offset:1216
        s_wait_loadcnt 0x18
        v_mul_f32 v112, v112, v5
        v_mul_f32 v113, v113, v5
        v_mul_f32 v114, v114, v5
        v_mul_f32 v115, v115, v5
        v_mul_f32 v116, v116, v5
        v_mul_f32 v117, v117, v5
        v_mul_f32 v118, v118, v5
        v_mul_f32 v119, v119, v5
        v_mul_f32 v120, v120, v5
        v_mul_f32 v121, v121, v5
        v_mul_f32 v122, v122, v5
        v_mul_f32 v123, v123, v5
        v_mul_f32 v124, v124, v5
        v_mul_f32 v125, v125, v5
        v_mul_f32 v126, v126, v5
        v_mul_f32 v127, v127, v5
        v_mul_f32 v112, v112, v128
        v_mul_f32 v113, v113, v129
        v_mul_f32 v114, v114, v130
        v_mul_f32 v115, v115, v131
        v_mul_f32 v116, v116, v132
        v_mul_f32 v117, v117, v133
        v_mul_f32 v118, v118, v134
        v_mul_f32 v119, v119, v135
        v_mul_f32 v120, v120, v136
        v_mul_f32 v121, v121, v137
        v_mul_f32 v122, v122, v138
        v_mul_f32 v123, v123, v139
        v_mul_f32 v124, v124, v140
        v_mul_f32 v125, v125, v141
        v_mul_f32 v126, v126, v142
        v_mul_f32 v127, v127, v143
        global_store_dwordx4 v2, v[112:115], s[48:49] offset:256
        global_store_dwordx4 v2, v[116:119], s[48:49] offset:320
        global_store_dwordx4 v2, v[120:123], s[48:49] offset:384
        global_store_dwordx4 v2, v[124:127], s[48:49] offset:448
        global_load_dwordx4 v[112:115], v2, s[48:49] offset:1280
        global_load_dwordx4 v[128:131], v3, s[12:13] offset:1280
        global_load_dwordx4 v[116:119], v2, s[48:49] offset:1344
        global_load_dwordx4 v[132:135], v3, s[12:13] offset:1344
        global_load_dwordx4 v[120:123], v2, s[48:49] offset:1408
        global_load_dwordx4 v[136:139], v3, s[12:13] offset:1408
        global_load_dwordx4 v[124:127], v2, s[48:49] offset:1472
        global_load_dwordx4 v[140:143], v3, s[12:13] offset:1472
        s_wait_loadcnt 0x18
        v_mul_f32 v144, v144, v5
        v_mul_f32 v145, v145, v5
        v_mul_f32 v146, v146, v5
        v_mul_f32 v147, v147, v5
        v_mul_f32 v148, v148, v5
        v_mul_f32 v149, v149, v5
        v_mul_f32 v150, v150, v5
        v_mul_f32 v151, v151, v5
        v_mul_f32 v152, v152, v5
        v_mul_f32 v153, v153, v5
        v_mul_f32 v154, v154, v5
        v_mul_f32 v155, v155, v5
        v_mul_f32 v156, v156, v5
        v_mul_f32 v157, v157, v5
        v_mul_f32 v158, v158, v5
        v_mul_f32 v159, v159, v5
        v_mul_f32 v144, v144, v160
        v_mul_f32 v145, v145, v161
        v_mul_f32 v146, v146, v162
        v_mul_f32 v147, v147, v163
        v_mul_f32 v148, v148, v164
        v_mul_f32 v149, v149, v165
        v_mul_f32 v150, v150, v166
        v_mul_f32 v151, v151, v167
        v_mul_f32 v152, v152, v168
        v_mul_f32 v153, v153, v169
        v_mul_f32 v154, v154, v170
        v_mul_f32 v155, v155, v171
        v_mul_f32 v156, v156, v172
        v_mul_f32 v157, v157, v173
        v_mul_f32 v158, v158, v174
        v_mul_f32 v159, v159, v175
        global_store_dwordx4 v2, v[144:147], s[48:49] offset:512
        global_store_dwordx4 v2, v[148:151], s[48:49] offset:576
        global_store_dwordx4 v2, v[152:155], s[48:49] offset:640
        global_store_dwordx4 v2, v[156:159], s[48:49] offset:704
        global_load_dwordx4 v[144:147], v2, s[48:49] offset:1536
        global_load_dwordx4 v[160:163], v3, s[12:13] offset:1536
        global_load_dwordx4 v[148:151], v2, s[48:49] offset:1600
        global_load_dwordx4 v[164:167], v3, s[12:13] offset:1600
        global_load_dwordx4 v[152:155], v2, s[48:49] offset:1664
        global_load_dwordx4 v[168:171], v3, s[12:13] offset:1664
        global_load_dwordx4 v[156:159], v2, s[48:49] offset:1728
        global_load_dwordx4 v[172:175], v3, s[12:13] offset:1728
        s_wait_loadcnt 0x18
        v_mul_f32 v176, v176, v5
        v_mul_f32 v177, v177, v5
        v_mul_f32 v178, v178, v5
        v_mul_f32 v179, v179, v5
        v_mul_f32 v180, v180, v5
        v_mul_f32 v181, v181, v5
        v_mul_f32 v182, v182, v5
        v_mul_f32 v183, v183, v5
        v_mul_f32 v184, v184, v5
        v_mul_f32 v185, v185, v5
        v_mul_f32 v186, v186, v5
        v_mul_f32 v187, v187, v5
        v_mul_f32 v188, v188, v5
        v_mul_f32 v189, v189, v5
        v_mul_f32 v190, v190, v5
        v_mul_f32 v191, v191, v5
        v_mul_f32 v176, v176, v192
        v_mul_f32 v177, v177, v193
        v_mul_f32 v178, v178, v194
        v_mul_f32 v179, v179, v195
        v_mul_f32 v180, v180, v196
        v_mul_f32 v181, v181, v197
        v_mul_f32 v182, v182, v198
        v_mul_f32 v183, v183, v199
        v_mul_f32 v184, v184, v200
        v_mul_f32 v185, v185, v201
        v_mul_f32 v186, v186, v202
        v_mul_f32 v187, v187, v203
        v_mul_f32 v188, v188, v204
        v_mul_f32 v189, v189, v205
        v_mul_f32 v190, v190, v206
        v_mul_f32 v191, v191, v207
        global_store_dwordx4 v2, v[176:179], s[48:49] offset:768
        global_store_dwordx4 v2, v[180:183], s[48:49] offset:832
        global_store_dwordx4 v2, v[184:187], s[48:49] offset:896
        global_store_dwordx4 v2, v[188:191], s[48:49] offset:960
        global_load_dwordx4 v[176:179], v2, s[48:49] offset:1792
        global_load_dwordx4 v[192:195], v3, s[12:13] offset:1792
        global_load_dwordx4 v[180:183], v2, s[48:49] offset:1856
        global_load_dwordx4 v[196:199], v3, s[12:13] offset:1856
        global_load_dwordx4 v[184:187], v2, s[48:49] offset:1920
        global_load_dwordx4 v[200:203], v3, s[12:13] offset:1920
        global_load_dwordx4 v[188:191], v2, s[48:49] offset:1984
        global_load_dwordx4 v[204:207], v3, s[12:13] offset:1984
        s_add_u32 s48, s48, 1024
        s_addc_u32 s49, s49, 0
        s_add_u32 s12, s12, 1024
        s_addc_u32 s13, s13, 0
        s_sub_u32 s47, s47, 1
        s_cmp_lg_u32 s47, 0
        s_cbranch_scc1 .Lnorm
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
