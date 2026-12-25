// =============================================================================
// File: nano_step_store_gfx1201_v1.s
// Description: The E4M3 codes of one Nano position: its key, its value and its normalized index row.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_store_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx2 s[20:21], s[0:1], 0x40
        s_mov_b32 s22, 0xa0b5ed8d
        s_mov_b32 s23, 0x3eb0c6f7
        v_and_b32 v0, 31, v0
        v_lshlrev_b32 v1, 4, v0
        v_mov_b32 v6, 0
        s_wait_kmcnt 0x0
        s_mul_i32 s46, ttmp9, 1024
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, ttmp9, 1024
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        s_mul_i32 s46, ttmp9, 512
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_mul_i32 s46, ttmp9, 4
        s_add_u32 s20, s20, s46
        s_addc_u32 s21, s21, 0
        s_mul_i32 s46, ttmp9, 32
        s_add_u32 s14, s14, s46
        s_addc_u32 s15, s15, 0
        s_load_dwordx4 s[24:27], s[14:15], 0x10
        global_load_dwordx4 v[64:67], v6, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v6, s[8:9] offset:16
        global_load_dwordx4 v[72:75], v6, s[8:9] offset:32
        global_load_dwordx4 v[76:79], v6, s[8:9] offset:48
        global_load_dwordx4 v[80:83], v6, s[8:9] offset:64
        global_load_dwordx4 v[84:87], v6, s[8:9] offset:80
        global_load_dwordx4 v[88:91], v6, s[8:9] offset:96
        global_load_dwordx4 v[92:95], v6, s[8:9] offset:112
        global_load_dwordx4 v[96:99], v6, s[8:9] offset:128
        global_load_dwordx4 v[100:103], v6, s[8:9] offset:144
        global_load_dwordx4 v[104:107], v6, s[8:9] offset:160
        global_load_dwordx4 v[108:111], v6, s[8:9] offset:176
        global_load_dwordx4 v[112:115], v6, s[8:9] offset:192
        global_load_dwordx4 v[116:119], v6, s[8:9] offset:208
        global_load_dwordx4 v[120:123], v6, s[8:9] offset:224
        global_load_dwordx4 v[124:127], v6, s[8:9] offset:240
        global_load_dwordx4 v[128:131], v6, s[8:9] offset:256
        global_load_dwordx4 v[132:135], v6, s[8:9] offset:272
        global_load_dwordx4 v[136:139], v6, s[8:9] offset:288
        global_load_dwordx4 v[140:143], v6, s[8:9] offset:304
        global_load_dwordx4 v[144:147], v6, s[8:9] offset:320
        global_load_dwordx4 v[148:151], v6, s[8:9] offset:336
        global_load_dwordx4 v[152:155], v6, s[8:9] offset:352
        global_load_dwordx4 v[156:159], v6, s[8:9] offset:368
        global_load_dwordx4 v[160:163], v6, s[8:9] offset:384
        global_load_dwordx4 v[164:167], v6, s[8:9] offset:400
        global_load_dwordx4 v[168:171], v6, s[8:9] offset:416
        global_load_dwordx4 v[172:175], v6, s[8:9] offset:432
        global_load_dwordx4 v[176:179], v6, s[8:9] offset:448
        global_load_dwordx4 v[180:183], v6, s[8:9] offset:464
        global_load_dwordx4 v[184:187], v6, s[8:9] offset:480
        global_load_dwordx4 v[188:191], v6, s[8:9] offset:496
        v_lshlrev_b32 v7, 5, v0
        global_load_dwordx4 v[192:195], v7, s[4:5] offset:0
        global_load_dwordx4 v[196:199], v7, s[4:5] offset:16
        global_load_dwordx4 v[200:203], v7, s[6:7] offset:0
        global_load_dwordx4 v[204:207], v7, s[6:7] offset:16
        global_load_dwordx4 v[208:211], v1, s[8:9]
        global_load_dwordx4 v[32:35], v1, s[10:11]
        global_load_dwordx4 v[36:39], v1, s[12:13]
        v_mov_b32 v2, 0
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_mov_b32 v5, 0
        s_wait_loadcnt 0x0
        v_cvt_f64_f32 v[8:9], v64
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v65
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v66
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v67
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v68
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v69
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v70
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v71
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v72
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v73
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v74
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v75
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v76
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v77
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v78
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v79
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v80
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v81
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v82
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v83
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v84
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v85
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v86
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v87
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v88
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v89
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v90
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v91
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v92
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v93
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v94
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v95
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v96
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v97
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v98
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v99
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v100
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v101
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v102
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v103
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v104
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v105
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v106
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v107
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v108
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v109
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v110
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v111
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v112
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v113
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v114
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v115
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v116
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v117
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v118
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v119
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v120
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v121
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v122
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v123
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v124
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v125
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v126
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v127
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v128
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v129
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v130
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v131
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v132
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v133
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v134
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v135
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v136
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v137
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v138
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v139
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v140
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v141
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v142
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v143
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v144
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v145
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v146
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v147
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v148
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v149
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v150
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v151
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v152
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v153
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v154
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v155
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v156
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v157
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v158
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v159
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v160
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v161
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v162
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v163
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v164
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v165
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v166
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v167
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v168
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v169
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v170
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v171
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v172
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v173
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v174
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v175
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v176
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v177
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v178
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v179
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v180
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v181
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v182
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v183
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v184
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v185
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v186
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v187
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v188
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v189
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v190
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_cvt_f64_f32 v[8:9], v191
        v_add_f64 v[2:3], v[2:3], v[8:9]
        v_ldexp_f64 v[2:3], v[2:3], -7
        v_cvt_f64_f32 v[8:9], v64
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v65
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v66
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v67
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v68
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v69
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v70
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v71
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v72
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v73
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v74
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v75
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v76
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v77
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v78
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v79
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v80
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v81
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v82
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v83
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v84
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v85
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v86
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v87
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v88
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v89
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v90
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v91
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v92
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v93
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v94
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v95
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v96
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v97
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v98
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v99
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v100
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v101
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v102
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v103
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v104
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v105
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v106
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v107
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v108
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v109
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v110
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v111
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v112
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v113
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v114
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v115
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v116
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v117
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v118
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v119
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v120
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v121
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v122
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v123
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v124
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v125
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v126
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v127
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v128
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v129
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v130
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v131
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v132
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v133
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v134
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v135
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v136
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v137
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v138
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v139
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v140
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v141
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v142
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v143
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v144
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v145
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v146
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v147
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v148
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v149
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v150
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v151
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v152
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v153
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v154
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v155
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v156
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v157
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v158
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v159
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v160
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v161
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v162
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v163
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v164
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v165
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v166
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v167
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v168
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v169
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v170
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v171
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v172
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v173
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v174
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v175
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v176
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v177
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v178
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v179
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v180
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v181
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v182
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v183
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v184
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v185
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v186
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v187
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v188
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v189
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v190
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_cvt_f64_f32 v[8:9], v191
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_mul_f64 v[8:9], v[8:9], v[8:9]
        v_add_f64 v[4:5], v[4:5], v[8:9]
        v_ldexp_f64 v[4:5], v[4:5], -7
        v_add_f64 v[4:5], v[4:5], s[22:23]
        v_rsq_f64 v[12:13], v[4:5]
        v_mul_f64 v[10:11], v[4:5], v[12:13]
        v_mul_f64 v[12:13], 0.5, v[12:13]
        v_fma_f64 v[14:15], -v[12:13], v[10:11], 0.5
        v_fma_f64 v[10:11], v[10:11], v[14:15], v[10:11]
        v_fma_f64 v[12:13], v[12:13], v[14:15], v[12:13]
        v_fma_f64 v[14:15], -v[10:11], v[10:11], v[4:5]
        v_fma_f64 v[10:11], v[14:15], v[12:13], v[10:11]
        v_fma_f64 v[14:15], -v[10:11], v[10:11], v[4:5]
        v_fma_f64 v[10:11], v[14:15], v[12:13], v[10:11]
        v_cvt_f64_f32 v[8:9], v208
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_div_scale_f64 v[50:51], null, v[10:11], v[10:11], v[8:9]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[8:9], v[10:11], v[8:9]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[8:9], v[60:61], v[10:11], v[8:9]
        v_cvt_f64_f32 v[12:13], v32
        v_mul_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f64_f32 v[12:13], v36
        v_add_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f32_f64 v208, v[8:9]
        v_cvt_f64_f32 v[8:9], v209
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_div_scale_f64 v[50:51], null, v[10:11], v[10:11], v[8:9]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[8:9], v[10:11], v[8:9]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[8:9], v[60:61], v[10:11], v[8:9]
        v_cvt_f64_f32 v[12:13], v33
        v_mul_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f64_f32 v[12:13], v37
        v_add_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f32_f64 v209, v[8:9]
        v_cvt_f64_f32 v[8:9], v210
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_div_scale_f64 v[50:51], null, v[10:11], v[10:11], v[8:9]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[8:9], v[10:11], v[8:9]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[8:9], v[60:61], v[10:11], v[8:9]
        v_cvt_f64_f32 v[12:13], v34
        v_mul_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f64_f32 v[12:13], v38
        v_add_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f32_f64 v210, v[8:9]
        v_cvt_f64_f32 v[8:9], v211
        v_add_f64 v[8:9], v[8:9], -v[2:3]
        v_div_scale_f64 v[50:51], null, v[10:11], v[10:11], v[8:9]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[8:9], v[10:11], v[8:9]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[8:9], v[60:61], v[10:11], v[8:9]
        v_cvt_f64_f32 v[12:13], v35
        v_mul_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f64_f32 v[12:13], v39
        v_add_f64 v[8:9], v[8:9], v[12:13]
        v_cvt_f32_f64 v211, v[8:9]
        v_mov_b32 v2, 0
        v_fma_f32 v2, 0, v192, v2
        v_fma_f32 v2, 0, v193, v2
        v_fma_f32 v2, 0, v194, v2
        v_fma_f32 v2, 0, v195, v2
        v_fma_f32 v2, 0, v196, v2
        v_fma_f32 v2, 0, v197, v2
        v_fma_f32 v2, 0, v198, v2
        v_fma_f32 v2, 0, v199, v2
        v_fma_f32 v2, 0, v200, v2
        v_fma_f32 v2, 0, v201, v2
        v_fma_f32 v2, 0, v202, v2
        v_fma_f32 v2, 0, v203, v2
        v_fma_f32 v2, 0, v204, v2
        v_fma_f32 v2, 0, v205, v2
        v_fma_f32 v2, 0, v206, v2
        v_fma_f32 v2, 0, v207, v2
        v_fma_f32 v2, 0, v208, v2
        v_fma_f32 v2, 0, v209, v2
        v_fma_f32 v2, 0, v210, v2
        v_fma_f32 v2, 0, v211, v2
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v2, 0x207
        v_mov_b32 v3, 0
        v_mov_b32 v4, 1
        global_store_dword v3, v4, s[20:21]
        s_mov_b32 exec_lo, s46
        v_and_b32 v8, 0x7fffffff, v192
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v192, 24, v192
        v_and_b32 v192, 0x80, v192
        v_or_b32 v192, v192, v9
        v_and_b32 v8, 0x7fffffff, v193
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v193, 24, v193
        v_and_b32 v193, 0x80, v193
        v_or_b32 v193, v193, v9
        v_and_b32 v8, 0x7fffffff, v194
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v194, 24, v194
        v_and_b32 v194, 0x80, v194
        v_or_b32 v194, v194, v9
        v_and_b32 v8, 0x7fffffff, v195
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v195, 24, v195
        v_and_b32 v195, 0x80, v195
        v_or_b32 v195, v195, v9
        v_lshl_or_b32 v192, v193, 8, v192
        v_lshl_or_b32 v192, v194, 16, v192
        v_lshl_or_b32 v192, v195, 24, v192
        v_mov_b32 v20, v192
        v_and_b32 v8, 0x7fffffff, v196
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v196, 24, v196
        v_and_b32 v196, 0x80, v196
        v_or_b32 v196, v196, v9
        v_and_b32 v8, 0x7fffffff, v197
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v197, 24, v197
        v_and_b32 v197, 0x80, v197
        v_or_b32 v197, v197, v9
        v_and_b32 v8, 0x7fffffff, v198
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v198, 24, v198
        v_and_b32 v198, 0x80, v198
        v_or_b32 v198, v198, v9
        v_and_b32 v8, 0x7fffffff, v199
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v199, 24, v199
        v_and_b32 v199, 0x80, v199
        v_or_b32 v199, v199, v9
        v_lshl_or_b32 v196, v197, 8, v196
        v_lshl_or_b32 v196, v198, 16, v196
        v_lshl_or_b32 v196, v199, 24, v196
        v_mov_b32 v21, v196
        v_and_b32 v8, 0x7fffffff, v200
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v200, 24, v200
        v_and_b32 v200, 0x80, v200
        v_or_b32 v200, v200, v9
        v_and_b32 v8, 0x7fffffff, v201
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v201, 24, v201
        v_and_b32 v201, 0x80, v201
        v_or_b32 v201, v201, v9
        v_and_b32 v8, 0x7fffffff, v202
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v202, 24, v202
        v_and_b32 v202, 0x80, v202
        v_or_b32 v202, v202, v9
        v_and_b32 v8, 0x7fffffff, v203
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v203, 24, v203
        v_and_b32 v203, 0x80, v203
        v_or_b32 v203, v203, v9
        v_lshl_or_b32 v200, v201, 8, v200
        v_lshl_or_b32 v200, v202, 16, v200
        v_lshl_or_b32 v200, v203, 24, v200
        v_mov_b32 v22, v200
        v_and_b32 v8, 0x7fffffff, v204
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v204, 24, v204
        v_and_b32 v204, 0x80, v204
        v_or_b32 v204, v204, v9
        v_and_b32 v8, 0x7fffffff, v205
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v205, 24, v205
        v_and_b32 v205, 0x80, v205
        v_or_b32 v205, v205, v9
        v_and_b32 v8, 0x7fffffff, v206
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v206, 24, v206
        v_and_b32 v206, 0x80, v206
        v_or_b32 v206, v206, v9
        v_and_b32 v8, 0x7fffffff, v207
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v207, 24, v207
        v_and_b32 v207, 0x80, v207
        v_or_b32 v207, v207, v9
        v_lshl_or_b32 v204, v205, 8, v204
        v_lshl_or_b32 v204, v206, 16, v204
        v_lshl_or_b32 v204, v207, 24, v204
        v_mov_b32 v23, v204
        v_and_b32 v8, 0x7fffffff, v208
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v208, 24, v208
        v_and_b32 v208, 0x80, v208
        v_or_b32 v208, v208, v9
        v_and_b32 v8, 0x7fffffff, v209
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v209, 24, v209
        v_and_b32 v209, 0x80, v209
        v_or_b32 v209, v209, v9
        v_and_b32 v8, 0x7fffffff, v210
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v210, 24, v210
        v_and_b32 v210, 0x80, v210
        v_or_b32 v210, v210, v9
        v_and_b32 v8, 0x7fffffff, v211
        v_min_num_f32 v8, 0x43e00000, v8
        v_mul_f32 v10, 0x44000000, v8
        v_rndne_f32 v10, v10
        v_cvt_u32_f32 v10, v10
        v_cmp_gt_f32 vcc_lo, 0x3c800000, v8
        v_subrev_nc_u32 v8, 0x3c000000, v8
        v_bfe_u32 v9, v8, 20, 1
        v_add3_u32 v9, v9, v8, 0x7ffff
        v_lshrrev_b32 v9, 20, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v10, vcc_lo
        v_lshrrev_b32 v211, 24, v211
        v_and_b32 v211, 0x80, v211
        v_or_b32 v211, v211, v9
        v_lshl_or_b32 v208, v209, 8, v208
        v_lshl_or_b32 v208, v210, 16, v208
        v_lshl_or_b32 v208, v211, 24, v208
        v_mov_b32 v24, v208
        v_lshlrev_b32 v1, 3, v0
        v_lshlrev_b32 v2, 2, v0
        s_wait_kmcnt 0x0
        s_add_u32 s28, s24, s16
        s_addc_u32 s29, s25, 0
        s_add_u32 s30, s24, s17
        s_addc_u32 s31, s25, 0
        s_add_u32 s32, s26, s18
        s_addc_u32 s33, s27, 0
        global_store_dwordx2 v1, v[20:21], s[28:29]
        global_store_dwordx2 v1, v[22:23], s[30:31]
        global_store_dword v2, v24, s[32:33]
        s_endpgm
