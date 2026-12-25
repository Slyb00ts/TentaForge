// =============================================================================
// File: nano_tower_norm_rows_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: the RMS norm of sixteen rows of the stream behind an update, as FP32 rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_norm_rows_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        v_lshrrev_b32 v1, 5, v0
        v_and_b32 v0, 31, v0
        v_readfirstlane_b32 s16, v1
        s_mov_b32 s76, 0x76543210
        s_mov_b32 s77, 0xfedcba98
        s_mov_b32 s60, 0x4b400080
        v_mov_b32 v60, 0x46fefe00
        v_mov_b32 v61, 0
        // v1 the row, v2 the lane's half, v3 its columns, v4 its place in the stream; a row past the last reads row 0
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        s_lshl_b32 s17, ttmp9, 4
        v_or_b32 v1, s17, v1
        s_lshl_b32 s18, s16, 10
        v_lshlrev_b32 v3, 5, v2
        v_add_nc_u32 v3, s18, v3
        s_wait_kmcnt 0x0
        v_cmp_gt_u32 vcc_lo, s12, v1
        s_mov_b32 s20, vcc_lo
        v_cndmask_b32 v5, 0, v1, vcc_lo
        v_lshlrev_b32 v4, 13, v5
        v_add_nc_u32 v4, v4, v3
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
        global_load_dwordx4 v[128:131], v4, s[4:5] offset:512
        global_load_dwordx4 v[132:135], v4, s[4:5] offset:528
        global_load_dwordx4 v[136:139], v4, s[4:5] offset:576
        global_load_dwordx4 v[140:143], v4, s[4:5] offset:592
        global_load_dwordx4 v[144:147], v4, s[4:5] offset:640
        global_load_dwordx4 v[148:151], v4, s[4:5] offset:656
        global_load_dwordx4 v[152:155], v4, s[4:5] offset:704
        global_load_dwordx4 v[156:159], v4, s[4:5] offset:720
        global_load_dwordx4 v[160:163], v4, s[4:5] offset:768
        global_load_dwordx4 v[164:167], v4, s[4:5] offset:784
        global_load_dwordx4 v[168:171], v4, s[4:5] offset:832
        global_load_dwordx4 v[172:175], v4, s[4:5] offset:848
        global_load_dwordx4 v[176:179], v4, s[4:5] offset:896
        global_load_dwordx4 v[180:183], v4, s[4:5] offset:912
        global_load_dwordx4 v[184:187], v4, s[4:5] offset:960
        global_load_dwordx4 v[188:191], v4, s[4:5] offset:976
        s_cmp_eq_u64 s[6:7], 0
        s_cbranch_scc1 .Lalone
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:0
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:16
        global_load_dwordx4 v[200:203], v4, s[6:7] offset:64
        global_load_dwordx4 v[204:207], v4, s[6:7] offset:80
        global_load_dwordx4 v[208:211], v4, s[6:7] offset:128
        global_load_dwordx4 v[212:215], v4, s[6:7] offset:144
        global_load_dwordx4 v[216:219], v4, s[6:7] offset:192
        global_load_dwordx4 v[220:223], v4, s[6:7] offset:208
        global_load_dwordx4 v[224:227], v4, s[6:7] offset:256
        global_load_dwordx4 v[228:231], v4, s[6:7] offset:272
        global_load_dwordx4 v[232:235], v4, s[6:7] offset:320
        global_load_dwordx4 v[236:239], v4, s[6:7] offset:336
        global_load_dwordx4 v[240:243], v4, s[6:7] offset:384
        global_load_dwordx4 v[244:247], v4, s[6:7] offset:400
        global_load_dwordx4 v[248:251], v4, s[6:7] offset:448
        global_load_dwordx4 v[252:255], v4, s[6:7] offset:464
        s_wait_loadcnt 0x0
        v_add_f32 v64, v64, v192
        v_add_f32 v65, v65, v193
        v_add_f32 v66, v66, v194
        v_add_f32 v67, v67, v195
        v_add_f32 v68, v68, v196
        v_add_f32 v69, v69, v197
        v_add_f32 v70, v70, v198
        v_add_f32 v71, v71, v199
        v_add_f32 v72, v72, v200
        v_add_f32 v73, v73, v201
        v_add_f32 v74, v74, v202
        v_add_f32 v75, v75, v203
        v_add_f32 v76, v76, v204
        v_add_f32 v77, v77, v205
        v_add_f32 v78, v78, v206
        v_add_f32 v79, v79, v207
        v_add_f32 v80, v80, v208
        v_add_f32 v81, v81, v209
        v_add_f32 v82, v82, v210
        v_add_f32 v83, v83, v211
        v_add_f32 v84, v84, v212
        v_add_f32 v85, v85, v213
        v_add_f32 v86, v86, v214
        v_add_f32 v87, v87, v215
        v_add_f32 v88, v88, v216
        v_add_f32 v89, v89, v217
        v_add_f32 v90, v90, v218
        v_add_f32 v91, v91, v219
        v_add_f32 v92, v92, v220
        v_add_f32 v93, v93, v221
        v_add_f32 v94, v94, v222
        v_add_f32 v95, v95, v223
        v_add_f32 v96, v96, v224
        v_add_f32 v97, v97, v225
        v_add_f32 v98, v98, v226
        v_add_f32 v99, v99, v227
        v_add_f32 v100, v100, v228
        v_add_f32 v101, v101, v229
        v_add_f32 v102, v102, v230
        v_add_f32 v103, v103, v231
        v_add_f32 v104, v104, v232
        v_add_f32 v105, v105, v233
        v_add_f32 v106, v106, v234
        v_add_f32 v107, v107, v235
        v_add_f32 v108, v108, v236
        v_add_f32 v109, v109, v237
        v_add_f32 v110, v110, v238
        v_add_f32 v111, v111, v239
        v_add_f32 v112, v112, v240
        v_add_f32 v113, v113, v241
        v_add_f32 v114, v114, v242
        v_add_f32 v115, v115, v243
        v_add_f32 v116, v116, v244
        v_add_f32 v117, v117, v245
        v_add_f32 v118, v118, v246
        v_add_f32 v119, v119, v247
        v_add_f32 v120, v120, v248
        v_add_f32 v121, v121, v249
        v_add_f32 v122, v122, v250
        v_add_f32 v123, v123, v251
        v_add_f32 v124, v124, v252
        v_add_f32 v125, v125, v253
        v_add_f32 v126, v126, v254
        v_add_f32 v127, v127, v255
        global_load_dwordx4 v[192:195], v4, s[6:7] offset:512
        global_load_dwordx4 v[196:199], v4, s[6:7] offset:528
        global_load_dwordx4 v[200:203], v4, s[6:7] offset:576
        global_load_dwordx4 v[204:207], v4, s[6:7] offset:592
        global_load_dwordx4 v[208:211], v4, s[6:7] offset:640
        global_load_dwordx4 v[212:215], v4, s[6:7] offset:656
        global_load_dwordx4 v[216:219], v4, s[6:7] offset:704
        global_load_dwordx4 v[220:223], v4, s[6:7] offset:720
        global_load_dwordx4 v[224:227], v4, s[6:7] offset:768
        global_load_dwordx4 v[228:231], v4, s[6:7] offset:784
        global_load_dwordx4 v[232:235], v4, s[6:7] offset:832
        global_load_dwordx4 v[236:239], v4, s[6:7] offset:848
        global_load_dwordx4 v[240:243], v4, s[6:7] offset:896
        global_load_dwordx4 v[244:247], v4, s[6:7] offset:912
        global_load_dwordx4 v[248:251], v4, s[6:7] offset:960
        global_load_dwordx4 v[252:255], v4, s[6:7] offset:976
        s_wait_loadcnt 0x0
        v_add_f32 v128, v128, v192
        v_add_f32 v129, v129, v193
        v_add_f32 v130, v130, v194
        v_add_f32 v131, v131, v195
        v_add_f32 v132, v132, v196
        v_add_f32 v133, v133, v197
        v_add_f32 v134, v134, v198
        v_add_f32 v135, v135, v199
        v_add_f32 v136, v136, v200
        v_add_f32 v137, v137, v201
        v_add_f32 v138, v138, v202
        v_add_f32 v139, v139, v203
        v_add_f32 v140, v140, v204
        v_add_f32 v141, v141, v205
        v_add_f32 v142, v142, v206
        v_add_f32 v143, v143, v207
        v_add_f32 v144, v144, v208
        v_add_f32 v145, v145, v209
        v_add_f32 v146, v146, v210
        v_add_f32 v147, v147, v211
        v_add_f32 v148, v148, v212
        v_add_f32 v149, v149, v213
        v_add_f32 v150, v150, v214
        v_add_f32 v151, v151, v215
        v_add_f32 v152, v152, v216
        v_add_f32 v153, v153, v217
        v_add_f32 v154, v154, v218
        v_add_f32 v155, v155, v219
        v_add_f32 v156, v156, v220
        v_add_f32 v157, v157, v221
        v_add_f32 v158, v158, v222
        v_add_f32 v159, v159, v223
        v_add_f32 v160, v160, v224
        v_add_f32 v161, v161, v225
        v_add_f32 v162, v162, v226
        v_add_f32 v163, v163, v227
        v_add_f32 v164, v164, v228
        v_add_f32 v165, v165, v229
        v_add_f32 v166, v166, v230
        v_add_f32 v167, v167, v231
        v_add_f32 v168, v168, v232
        v_add_f32 v169, v169, v233
        v_add_f32 v170, v170, v234
        v_add_f32 v171, v171, v235
        v_add_f32 v172, v172, v236
        v_add_f32 v173, v173, v237
        v_add_f32 v174, v174, v238
        v_add_f32 v175, v175, v239
        v_add_f32 v176, v176, v240
        v_add_f32 v177, v177, v241
        v_add_f32 v178, v178, v242
        v_add_f32 v179, v179, v243
        v_add_f32 v180, v180, v244
        v_add_f32 v181, v181, v245
        v_add_f32 v182, v182, v246
        v_add_f32 v183, v183, v247
        v_add_f32 v184, v184, v248
        v_add_f32 v185, v185, v249
        v_add_f32 v186, v186, v250
        v_add_f32 v187, v187, v251
        v_add_f32 v188, v188, v252
        v_add_f32 v189, v189, v253
        v_add_f32 v190, v190, v254
        v_add_f32 v191, v191, v255
        s_mov_b32 exec_lo, s20
        global_store_dwordx4 v4, v[64:67], s[4:5] offset:0
        global_store_dwordx4 v4, v[68:71], s[4:5] offset:16
        global_store_dwordx4 v4, v[72:75], s[4:5] offset:64
        global_store_dwordx4 v4, v[76:79], s[4:5] offset:80
        global_store_dwordx4 v4, v[80:83], s[4:5] offset:128
        global_store_dwordx4 v4, v[84:87], s[4:5] offset:144
        global_store_dwordx4 v4, v[88:91], s[4:5] offset:192
        global_store_dwordx4 v4, v[92:95], s[4:5] offset:208
        global_store_dwordx4 v4, v[96:99], s[4:5] offset:256
        global_store_dwordx4 v4, v[100:103], s[4:5] offset:272
        global_store_dwordx4 v4, v[104:107], s[4:5] offset:320
        global_store_dwordx4 v4, v[108:111], s[4:5] offset:336
        global_store_dwordx4 v4, v[112:115], s[4:5] offset:384
        global_store_dwordx4 v4, v[116:119], s[4:5] offset:400
        global_store_dwordx4 v4, v[120:123], s[4:5] offset:448
        global_store_dwordx4 v4, v[124:127], s[4:5] offset:464
        global_store_dwordx4 v4, v[128:131], s[4:5] offset:512
        global_store_dwordx4 v4, v[132:135], s[4:5] offset:528
        global_store_dwordx4 v4, v[136:139], s[4:5] offset:576
        global_store_dwordx4 v4, v[140:143], s[4:5] offset:592
        global_store_dwordx4 v4, v[144:147], s[4:5] offset:640
        global_store_dwordx4 v4, v[148:151], s[4:5] offset:656
        global_store_dwordx4 v4, v[152:155], s[4:5] offset:704
        global_store_dwordx4 v4, v[156:159], s[4:5] offset:720
        global_store_dwordx4 v4, v[160:163], s[4:5] offset:768
        global_store_dwordx4 v4, v[164:167], s[4:5] offset:784
        global_store_dwordx4 v4, v[168:171], s[4:5] offset:832
        global_store_dwordx4 v4, v[172:175], s[4:5] offset:848
        global_store_dwordx4 v4, v[176:179], s[4:5] offset:896
        global_store_dwordx4 v4, v[180:183], s[4:5] offset:912
        global_store_dwordx4 v4, v[184:187], s[4:5] offset:960
        global_store_dwordx4 v4, v[188:191], s[4:5] offset:976
        s_mov_b32 exec_lo, -1
.Lalone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v5, v64, v64
        v_fmac_f32 v5, v65, v65
        v_fmac_f32 v5, v66, v66
        v_fmac_f32 v5, v67, v67
        v_fmac_f32 v5, v68, v68
        v_fmac_f32 v5, v69, v69
        v_fmac_f32 v5, v70, v70
        v_fmac_f32 v5, v71, v71
        v_fmac_f32 v5, v72, v72
        v_fmac_f32 v5, v73, v73
        v_fmac_f32 v5, v74, v74
        v_fmac_f32 v5, v75, v75
        v_fmac_f32 v5, v76, v76
        v_fmac_f32 v5, v77, v77
        v_fmac_f32 v5, v78, v78
        v_fmac_f32 v5, v79, v79
        v_fmac_f32 v5, v80, v80
        v_fmac_f32 v5, v81, v81
        v_fmac_f32 v5, v82, v82
        v_fmac_f32 v5, v83, v83
        v_fmac_f32 v5, v84, v84
        v_fmac_f32 v5, v85, v85
        v_fmac_f32 v5, v86, v86
        v_fmac_f32 v5, v87, v87
        v_fmac_f32 v5, v88, v88
        v_fmac_f32 v5, v89, v89
        v_fmac_f32 v5, v90, v90
        v_fmac_f32 v5, v91, v91
        v_fmac_f32 v5, v92, v92
        v_fmac_f32 v5, v93, v93
        v_fmac_f32 v5, v94, v94
        v_fmac_f32 v5, v95, v95
        v_fmac_f32 v5, v96, v96
        v_fmac_f32 v5, v97, v97
        v_fmac_f32 v5, v98, v98
        v_fmac_f32 v5, v99, v99
        v_fmac_f32 v5, v100, v100
        v_fmac_f32 v5, v101, v101
        v_fmac_f32 v5, v102, v102
        v_fmac_f32 v5, v103, v103
        v_fmac_f32 v5, v104, v104
        v_fmac_f32 v5, v105, v105
        v_fmac_f32 v5, v106, v106
        v_fmac_f32 v5, v107, v107
        v_fmac_f32 v5, v108, v108
        v_fmac_f32 v5, v109, v109
        v_fmac_f32 v5, v110, v110
        v_fmac_f32 v5, v111, v111
        v_fmac_f32 v5, v112, v112
        v_fmac_f32 v5, v113, v113
        v_fmac_f32 v5, v114, v114
        v_fmac_f32 v5, v115, v115
        v_fmac_f32 v5, v116, v116
        v_fmac_f32 v5, v117, v117
        v_fmac_f32 v5, v118, v118
        v_fmac_f32 v5, v119, v119
        v_fmac_f32 v5, v120, v120
        v_fmac_f32 v5, v121, v121
        v_fmac_f32 v5, v122, v122
        v_fmac_f32 v5, v123, v123
        v_fmac_f32 v5, v124, v124
        v_fmac_f32 v5, v125, v125
        v_fmac_f32 v5, v126, v126
        v_fmac_f32 v5, v127, v127
        v_fmac_f32 v5, v128, v128
        v_fmac_f32 v5, v129, v129
        v_fmac_f32 v5, v130, v130
        v_fmac_f32 v5, v131, v131
        v_fmac_f32 v5, v132, v132
        v_fmac_f32 v5, v133, v133
        v_fmac_f32 v5, v134, v134
        v_fmac_f32 v5, v135, v135
        v_fmac_f32 v5, v136, v136
        v_fmac_f32 v5, v137, v137
        v_fmac_f32 v5, v138, v138
        v_fmac_f32 v5, v139, v139
        v_fmac_f32 v5, v140, v140
        v_fmac_f32 v5, v141, v141
        v_fmac_f32 v5, v142, v142
        v_fmac_f32 v5, v143, v143
        v_fmac_f32 v5, v144, v144
        v_fmac_f32 v5, v145, v145
        v_fmac_f32 v5, v146, v146
        v_fmac_f32 v5, v147, v147
        v_fmac_f32 v5, v148, v148
        v_fmac_f32 v5, v149, v149
        v_fmac_f32 v5, v150, v150
        v_fmac_f32 v5, v151, v151
        v_fmac_f32 v5, v152, v152
        v_fmac_f32 v5, v153, v153
        v_fmac_f32 v5, v154, v154
        v_fmac_f32 v5, v155, v155
        v_fmac_f32 v5, v156, v156
        v_fmac_f32 v5, v157, v157
        v_fmac_f32 v5, v158, v158
        v_fmac_f32 v5, v159, v159
        v_fmac_f32 v5, v160, v160
        v_fmac_f32 v5, v161, v161
        v_fmac_f32 v5, v162, v162
        v_fmac_f32 v5, v163, v163
        v_fmac_f32 v5, v164, v164
        v_fmac_f32 v5, v165, v165
        v_fmac_f32 v5, v166, v166
        v_fmac_f32 v5, v167, v167
        v_fmac_f32 v5, v168, v168
        v_fmac_f32 v5, v169, v169
        v_fmac_f32 v5, v170, v170
        v_fmac_f32 v5, v171, v171
        v_fmac_f32 v5, v172, v172
        v_fmac_f32 v5, v173, v173
        v_fmac_f32 v5, v174, v174
        v_fmac_f32 v5, v175, v175
        v_fmac_f32 v5, v176, v176
        v_fmac_f32 v5, v177, v177
        v_fmac_f32 v5, v178, v178
        v_fmac_f32 v5, v179, v179
        v_fmac_f32 v5, v180, v180
        v_fmac_f32 v5, v181, v181
        v_fmac_f32 v5, v182, v182
        v_fmac_f32 v5, v183, v183
        v_fmac_f32 v5, v184, v184
        v_fmac_f32 v5, v185, v185
        v_fmac_f32 v5, v186, v186
        v_fmac_f32 v5, v187, v187
        v_fmac_f32 v5, v188, v188
        v_fmac_f32 v5, v189, v189
        v_fmac_f32 v5, v190, v190
        v_fmac_f32 v5, v191, v191
        v_permlanex16_b32 v8, v5, s76, s77
        v_add_f32 v5, v5, v8
        // the rows' sums of the group's waves, each at its wave and its row
        v_and_b32 v9, 15, v0
        v_lshlrev_b32 v9, 2, v9
        s_lshl_b32 s19, s16, 6
        s_wait_alu 0xfffe
        v_add_nc_u32 v10, s19, v9
        s_mov_b32 exec_lo, 0xffff
        ds_store_b32 v10, v5
        s_mov_b32 exec_lo, -1
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b32 v11, v9 offset:0
        ds_load_b32 v12, v9 offset:64
        ds_load_b32 v13, v9 offset:128
        ds_load_b32 v14, v9 offset:192
        ds_load_b32 v15, v9 offset:256
        ds_load_b32 v16, v9 offset:320
        ds_load_b32 v17, v9 offset:384
        ds_load_b32 v18, v9 offset:448
        s_wait_dscnt 0x0
        v_add_f32 v11, v11, v12
        v_add_f32 v11, v11, v13
        v_add_f32 v11, v11, v14
        v_add_f32 v11, v11, v15
        v_add_f32 v11, v11, v16
        v_add_f32 v11, v11, v17
        v_add_f32 v11, v11, v18
        v_mov_b32 v12, s13
        v_fmac_f32 v12, 0x3a000000, v11
        v_rsq_f32 v5, v12
        s_mov_b32 exec_lo, s20
        global_load_dwordx4 v[192:195], v3, s[8:9] offset:0
        global_load_dwordx4 v[196:199], v3, s[8:9] offset:16
        global_load_dwordx4 v[200:203], v3, s[8:9] offset:64
        global_load_dwordx4 v[204:207], v3, s[8:9] offset:80
        global_load_dwordx4 v[208:211], v3, s[8:9] offset:128
        global_load_dwordx4 v[212:215], v3, s[8:9] offset:144
        global_load_dwordx4 v[216:219], v3, s[8:9] offset:192
        global_load_dwordx4 v[220:223], v3, s[8:9] offset:208
        global_load_dwordx4 v[224:227], v3, s[8:9] offset:256
        global_load_dwordx4 v[228:231], v3, s[8:9] offset:272
        global_load_dwordx4 v[232:235], v3, s[8:9] offset:320
        global_load_dwordx4 v[236:239], v3, s[8:9] offset:336
        global_load_dwordx4 v[240:243], v3, s[8:9] offset:384
        global_load_dwordx4 v[244:247], v3, s[8:9] offset:400
        global_load_dwordx4 v[248:251], v3, s[8:9] offset:448
        global_load_dwordx4 v[252:255], v3, s[8:9] offset:464
        v_mul_f32 v64, v64, v5
        v_mul_f32 v65, v65, v5
        v_mul_f32 v66, v66, v5
        v_mul_f32 v67, v67, v5
        v_mul_f32 v68, v68, v5
        v_mul_f32 v69, v69, v5
        v_mul_f32 v70, v70, v5
        v_mul_f32 v71, v71, v5
        v_mul_f32 v72, v72, v5
        v_mul_f32 v73, v73, v5
        v_mul_f32 v74, v74, v5
        v_mul_f32 v75, v75, v5
        v_mul_f32 v76, v76, v5
        v_mul_f32 v77, v77, v5
        v_mul_f32 v78, v78, v5
        v_mul_f32 v79, v79, v5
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
        v_mul_f32 v96, v96, v5
        v_mul_f32 v97, v97, v5
        v_mul_f32 v98, v98, v5
        v_mul_f32 v99, v99, v5
        v_mul_f32 v100, v100, v5
        v_mul_f32 v101, v101, v5
        v_mul_f32 v102, v102, v5
        v_mul_f32 v103, v103, v5
        v_mul_f32 v104, v104, v5
        v_mul_f32 v105, v105, v5
        v_mul_f32 v106, v106, v5
        v_mul_f32 v107, v107, v5
        v_mul_f32 v108, v108, v5
        v_mul_f32 v109, v109, v5
        v_mul_f32 v110, v110, v5
        v_mul_f32 v111, v111, v5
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
        s_wait_loadcnt 0x0
        v_mul_f32 v64, v64, v192
        v_mul_f32 v65, v65, v193
        v_mul_f32 v66, v66, v194
        v_mul_f32 v67, v67, v195
        v_mul_f32 v68, v68, v196
        v_mul_f32 v69, v69, v197
        v_mul_f32 v70, v70, v198
        v_mul_f32 v71, v71, v199
        v_mul_f32 v72, v72, v200
        v_mul_f32 v73, v73, v201
        v_mul_f32 v74, v74, v202
        v_mul_f32 v75, v75, v203
        v_mul_f32 v76, v76, v204
        v_mul_f32 v77, v77, v205
        v_mul_f32 v78, v78, v206
        v_mul_f32 v79, v79, v207
        v_mul_f32 v80, v80, v208
        v_mul_f32 v81, v81, v209
        v_mul_f32 v82, v82, v210
        v_mul_f32 v83, v83, v211
        v_mul_f32 v84, v84, v212
        v_mul_f32 v85, v85, v213
        v_mul_f32 v86, v86, v214
        v_mul_f32 v87, v87, v215
        v_mul_f32 v88, v88, v216
        v_mul_f32 v89, v89, v217
        v_mul_f32 v90, v90, v218
        v_mul_f32 v91, v91, v219
        v_mul_f32 v92, v92, v220
        v_mul_f32 v93, v93, v221
        v_mul_f32 v94, v94, v222
        v_mul_f32 v95, v95, v223
        v_mul_f32 v96, v96, v224
        v_mul_f32 v97, v97, v225
        v_mul_f32 v98, v98, v226
        v_mul_f32 v99, v99, v227
        v_mul_f32 v100, v100, v228
        v_mul_f32 v101, v101, v229
        v_mul_f32 v102, v102, v230
        v_mul_f32 v103, v103, v231
        v_mul_f32 v104, v104, v232
        v_mul_f32 v105, v105, v233
        v_mul_f32 v106, v106, v234
        v_mul_f32 v107, v107, v235
        v_mul_f32 v108, v108, v236
        v_mul_f32 v109, v109, v237
        v_mul_f32 v110, v110, v238
        v_mul_f32 v111, v111, v239
        v_mul_f32 v112, v112, v240
        v_mul_f32 v113, v113, v241
        v_mul_f32 v114, v114, v242
        v_mul_f32 v115, v115, v243
        v_mul_f32 v116, v116, v244
        v_mul_f32 v117, v117, v245
        v_mul_f32 v118, v118, v246
        v_mul_f32 v119, v119, v247
        v_mul_f32 v120, v120, v248
        v_mul_f32 v121, v121, v249
        v_mul_f32 v122, v122, v250
        v_mul_f32 v123, v123, v251
        v_mul_f32 v124, v124, v252
        v_mul_f32 v125, v125, v253
        v_mul_f32 v126, v126, v254
        v_mul_f32 v127, v127, v255
        global_store_dwordx4 v4, v[64:67], s[10:11] offset:0
        global_store_dwordx4 v4, v[68:71], s[10:11] offset:16
        global_store_dwordx4 v4, v[72:75], s[10:11] offset:64
        global_store_dwordx4 v4, v[76:79], s[10:11] offset:80
        global_store_dwordx4 v4, v[80:83], s[10:11] offset:128
        global_store_dwordx4 v4, v[84:87], s[10:11] offset:144
        global_store_dwordx4 v4, v[88:91], s[10:11] offset:192
        global_store_dwordx4 v4, v[92:95], s[10:11] offset:208
        global_store_dwordx4 v4, v[96:99], s[10:11] offset:256
        global_store_dwordx4 v4, v[100:103], s[10:11] offset:272
        global_store_dwordx4 v4, v[104:107], s[10:11] offset:320
        global_store_dwordx4 v4, v[108:111], s[10:11] offset:336
        global_store_dwordx4 v4, v[112:115], s[10:11] offset:384
        global_store_dwordx4 v4, v[116:119], s[10:11] offset:400
        global_store_dwordx4 v4, v[120:123], s[10:11] offset:448
        global_store_dwordx4 v4, v[124:127], s[10:11] offset:464
        global_load_dwordx4 v[192:195], v3, s[8:9] offset:512
        global_load_dwordx4 v[196:199], v3, s[8:9] offset:528
        global_load_dwordx4 v[200:203], v3, s[8:9] offset:576
        global_load_dwordx4 v[204:207], v3, s[8:9] offset:592
        global_load_dwordx4 v[208:211], v3, s[8:9] offset:640
        global_load_dwordx4 v[212:215], v3, s[8:9] offset:656
        global_load_dwordx4 v[216:219], v3, s[8:9] offset:704
        global_load_dwordx4 v[220:223], v3, s[8:9] offset:720
        global_load_dwordx4 v[224:227], v3, s[8:9] offset:768
        global_load_dwordx4 v[228:231], v3, s[8:9] offset:784
        global_load_dwordx4 v[232:235], v3, s[8:9] offset:832
        global_load_dwordx4 v[236:239], v3, s[8:9] offset:848
        global_load_dwordx4 v[240:243], v3, s[8:9] offset:896
        global_load_dwordx4 v[244:247], v3, s[8:9] offset:912
        global_load_dwordx4 v[248:251], v3, s[8:9] offset:960
        global_load_dwordx4 v[252:255], v3, s[8:9] offset:976
        v_mul_f32 v128, v128, v5
        v_mul_f32 v129, v129, v5
        v_mul_f32 v130, v130, v5
        v_mul_f32 v131, v131, v5
        v_mul_f32 v132, v132, v5
        v_mul_f32 v133, v133, v5
        v_mul_f32 v134, v134, v5
        v_mul_f32 v135, v135, v5
        v_mul_f32 v136, v136, v5
        v_mul_f32 v137, v137, v5
        v_mul_f32 v138, v138, v5
        v_mul_f32 v139, v139, v5
        v_mul_f32 v140, v140, v5
        v_mul_f32 v141, v141, v5
        v_mul_f32 v142, v142, v5
        v_mul_f32 v143, v143, v5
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
        v_mul_f32 v160, v160, v5
        v_mul_f32 v161, v161, v5
        v_mul_f32 v162, v162, v5
        v_mul_f32 v163, v163, v5
        v_mul_f32 v164, v164, v5
        v_mul_f32 v165, v165, v5
        v_mul_f32 v166, v166, v5
        v_mul_f32 v167, v167, v5
        v_mul_f32 v168, v168, v5
        v_mul_f32 v169, v169, v5
        v_mul_f32 v170, v170, v5
        v_mul_f32 v171, v171, v5
        v_mul_f32 v172, v172, v5
        v_mul_f32 v173, v173, v5
        v_mul_f32 v174, v174, v5
        v_mul_f32 v175, v175, v5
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
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v128, v128, v192
        v_mul_f32 v129, v129, v193
        v_mul_f32 v130, v130, v194
        v_mul_f32 v131, v131, v195
        v_mul_f32 v132, v132, v196
        v_mul_f32 v133, v133, v197
        v_mul_f32 v134, v134, v198
        v_mul_f32 v135, v135, v199
        v_mul_f32 v136, v136, v200
        v_mul_f32 v137, v137, v201
        v_mul_f32 v138, v138, v202
        v_mul_f32 v139, v139, v203
        v_mul_f32 v140, v140, v204
        v_mul_f32 v141, v141, v205
        v_mul_f32 v142, v142, v206
        v_mul_f32 v143, v143, v207
        v_mul_f32 v144, v144, v208
        v_mul_f32 v145, v145, v209
        v_mul_f32 v146, v146, v210
        v_mul_f32 v147, v147, v211
        v_mul_f32 v148, v148, v212
        v_mul_f32 v149, v149, v213
        v_mul_f32 v150, v150, v214
        v_mul_f32 v151, v151, v215
        v_mul_f32 v152, v152, v216
        v_mul_f32 v153, v153, v217
        v_mul_f32 v154, v154, v218
        v_mul_f32 v155, v155, v219
        v_mul_f32 v156, v156, v220
        v_mul_f32 v157, v157, v221
        v_mul_f32 v158, v158, v222
        v_mul_f32 v159, v159, v223
        v_mul_f32 v160, v160, v224
        v_mul_f32 v161, v161, v225
        v_mul_f32 v162, v162, v226
        v_mul_f32 v163, v163, v227
        v_mul_f32 v164, v164, v228
        v_mul_f32 v165, v165, v229
        v_mul_f32 v166, v166, v230
        v_mul_f32 v167, v167, v231
        v_mul_f32 v168, v168, v232
        v_mul_f32 v169, v169, v233
        v_mul_f32 v170, v170, v234
        v_mul_f32 v171, v171, v235
        v_mul_f32 v172, v172, v236
        v_mul_f32 v173, v173, v237
        v_mul_f32 v174, v174, v238
        v_mul_f32 v175, v175, v239
        v_mul_f32 v176, v176, v240
        v_mul_f32 v177, v177, v241
        v_mul_f32 v178, v178, v242
        v_mul_f32 v179, v179, v243
        v_mul_f32 v180, v180, v244
        v_mul_f32 v181, v181, v245
        v_mul_f32 v182, v182, v246
        v_mul_f32 v183, v183, v247
        v_mul_f32 v184, v184, v248
        v_mul_f32 v185, v185, v249
        v_mul_f32 v186, v186, v250
        v_mul_f32 v187, v187, v251
        v_mul_f32 v188, v188, v252
        v_mul_f32 v189, v189, v253
        v_mul_f32 v190, v190, v254
        v_mul_f32 v191, v191, v255
        global_store_dwordx4 v4, v[128:131], s[10:11] offset:512
        global_store_dwordx4 v4, v[132:135], s[10:11] offset:528
        global_store_dwordx4 v4, v[136:139], s[10:11] offset:576
        global_store_dwordx4 v4, v[140:143], s[10:11] offset:592
        global_store_dwordx4 v4, v[144:147], s[10:11] offset:640
        global_store_dwordx4 v4, v[148:151], s[10:11] offset:656
        global_store_dwordx4 v4, v[152:155], s[10:11] offset:704
        global_store_dwordx4 v4, v[156:159], s[10:11] offset:720
        global_store_dwordx4 v4, v[160:163], s[10:11] offset:768
        global_store_dwordx4 v4, v[164:167], s[10:11] offset:784
        global_store_dwordx4 v4, v[168:171], s[10:11] offset:832
        global_store_dwordx4 v4, v[172:175], s[10:11] offset:848
        global_store_dwordx4 v4, v[176:179], s[10:11] offset:896
        global_store_dwordx4 v4, v[180:183], s[10:11] offset:912
        global_store_dwordx4 v4, v[184:187], s[10:11] offset:960
        global_store_dwordx4 v4, v[188:191], s[10:11] offset:976
        s_endpgm
