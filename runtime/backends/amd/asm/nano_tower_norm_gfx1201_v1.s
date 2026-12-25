// =============================================================================
// File: nano_tower_norm_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: the RMS norm of sixteen rows of the stream behind an update, as Q16B32 token tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_norm_gfx1201_v1.s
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
        // the wave's first block in its tile, then the lane's codes and its scale in a block
        s_mul_i32 s18, ttmp9, 69632
        s_mul_hi_u32 s19, ttmp9, 69632
        s_wait_alu 0xfffe
        s_add_u32 s10, s10, s18
        s_addc_u32 s11, s11, s19
        s_mul_i32 s18, s16, 8704
        s_wait_alu 0xfffe
        s_add_u32 s10, s10, s18
        s_addc_u32 s11, s11, 0
        v_lshlrev_b32 v6, 4, v0
        v_lshlrev_b32 v7, 2, v0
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
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:64
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:576
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:0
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
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:1152
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:1664
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:1088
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
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:2240
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:2752
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:2176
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
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:3328
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:3840
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:3264
        s_mov_b32 exec_lo, -1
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
        v_maximum3_f32 v8, |v128|, |v129|, |v130|
        v_maximum3_f32 v8, v8, |v131|, |v132|
        v_maximum3_f32 v8, v8, |v133|, |v134|
        v_maximum3_f32 v8, v8, |v135|, |v136|
        v_maximum3_f32 v8, v8, |v137|, |v138|
        v_maximum3_f32 v8, v8, |v139|, |v140|
        v_maximum3_f32 v8, v8, |v141|, |v142|
        v_maximum_f32 v8, v8, |v143|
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
        v_dual_mul_f32 v128, v128, v16 :: v_dual_mul_f32 v129, v129, v17
        v_dual_mul_f32 v130, v130, v16 :: v_dual_mul_f32 v131, v131, v17
        v_dual_mul_f32 v132, v132, v16 :: v_dual_mul_f32 v133, v133, v17
        v_dual_mul_f32 v134, v134, v16 :: v_dual_mul_f32 v135, v135, v17
        v_dual_mul_f32 v136, v136, v16 :: v_dual_mul_f32 v137, v137, v17
        v_dual_mul_f32 v138, v138, v16 :: v_dual_mul_f32 v139, v139, v17
        v_dual_mul_f32 v140, v140, v16 :: v_dual_mul_f32 v141, v141, v17
        v_dual_mul_f32 v142, v142, v16 :: v_dual_mul_f32 v143, v143, v17
        v_dual_add_f32 v128, s60, v128 :: v_dual_add_f32 v129, s60, v129
        v_dual_add_f32 v130, s60, v130 :: v_dual_add_f32 v131, s60, v131
        v_dual_add_f32 v132, s60, v132 :: v_dual_add_f32 v133, s60, v133
        v_dual_add_f32 v134, s60, v134 :: v_dual_add_f32 v135, s60, v135
        v_dual_add_f32 v136, s60, v136 :: v_dual_add_f32 v137, s60, v137
        v_dual_add_f32 v138, s60, v138 :: v_dual_add_f32 v139, s60, v139
        v_dual_add_f32 v140, s60, v140 :: v_dual_add_f32 v141, s60, v141
        v_dual_add_f32 v142, s60, v142 :: v_dual_add_f32 v143, s60, v143
        v_perm_b32 v28, v129, v128, 0x0c0c0501
        v_perm_b32 v29, v131, v130, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v133, v132, 0x0c0c0501
        v_perm_b32 v29, v135, v134, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v137, v136, 0x0c0c0501
        v_perm_b32 v29, v139, v138, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v141, v140, 0x0c0c0501
        v_perm_b32 v29, v143, v142, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v129, v128, 0x0c0c0400
        v_perm_b32 v29, v131, v130, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v133, v132, 0x0c0c0400
        v_perm_b32 v29, v135, v134, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v137, v136, 0x0c0c0400
        v_perm_b32 v29, v139, v138, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v141, v140, 0x0c0c0400
        v_perm_b32 v29, v143, v142, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:4416
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:4928
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:4352
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v144|, |v145|, |v146|
        v_maximum3_f32 v8, v8, |v147|, |v148|
        v_maximum3_f32 v8, v8, |v149|, |v150|
        v_maximum3_f32 v8, v8, |v151|, |v152|
        v_maximum3_f32 v8, v8, |v153|, |v154|
        v_maximum3_f32 v8, v8, |v155|, |v156|
        v_maximum3_f32 v8, v8, |v157|, |v158|
        v_maximum_f32 v8, v8, |v159|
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
        v_dual_mul_f32 v144, v144, v16 :: v_dual_mul_f32 v145, v145, v17
        v_dual_mul_f32 v146, v146, v16 :: v_dual_mul_f32 v147, v147, v17
        v_dual_mul_f32 v148, v148, v16 :: v_dual_mul_f32 v149, v149, v17
        v_dual_mul_f32 v150, v150, v16 :: v_dual_mul_f32 v151, v151, v17
        v_dual_mul_f32 v152, v152, v16 :: v_dual_mul_f32 v153, v153, v17
        v_dual_mul_f32 v154, v154, v16 :: v_dual_mul_f32 v155, v155, v17
        v_dual_mul_f32 v156, v156, v16 :: v_dual_mul_f32 v157, v157, v17
        v_dual_mul_f32 v158, v158, v16 :: v_dual_mul_f32 v159, v159, v17
        v_dual_add_f32 v144, s60, v144 :: v_dual_add_f32 v145, s60, v145
        v_dual_add_f32 v146, s60, v146 :: v_dual_add_f32 v147, s60, v147
        v_dual_add_f32 v148, s60, v148 :: v_dual_add_f32 v149, s60, v149
        v_dual_add_f32 v150, s60, v150 :: v_dual_add_f32 v151, s60, v151
        v_dual_add_f32 v152, s60, v152 :: v_dual_add_f32 v153, s60, v153
        v_dual_add_f32 v154, s60, v154 :: v_dual_add_f32 v155, s60, v155
        v_dual_add_f32 v156, s60, v156 :: v_dual_add_f32 v157, s60, v157
        v_dual_add_f32 v158, s60, v158 :: v_dual_add_f32 v159, s60, v159
        v_perm_b32 v28, v145, v144, 0x0c0c0501
        v_perm_b32 v29, v147, v146, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v149, v148, 0x0c0c0501
        v_perm_b32 v29, v151, v150, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v153, v152, 0x0c0c0501
        v_perm_b32 v29, v155, v154, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v157, v156, 0x0c0c0501
        v_perm_b32 v29, v159, v158, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v145, v144, 0x0c0c0400
        v_perm_b32 v29, v147, v146, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v149, v148, 0x0c0c0400
        v_perm_b32 v29, v151, v150, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v153, v152, 0x0c0c0400
        v_perm_b32 v29, v155, v154, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v157, v156, 0x0c0c0400
        v_perm_b32 v29, v159, v158, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:5504
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:6016
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:5440
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v160|, |v161|, |v162|
        v_maximum3_f32 v8, v8, |v163|, |v164|
        v_maximum3_f32 v8, v8, |v165|, |v166|
        v_maximum3_f32 v8, v8, |v167|, |v168|
        v_maximum3_f32 v8, v8, |v169|, |v170|
        v_maximum3_f32 v8, v8, |v171|, |v172|
        v_maximum3_f32 v8, v8, |v173|, |v174|
        v_maximum_f32 v8, v8, |v175|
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
        v_dual_mul_f32 v160, v160, v16 :: v_dual_mul_f32 v161, v161, v17
        v_dual_mul_f32 v162, v162, v16 :: v_dual_mul_f32 v163, v163, v17
        v_dual_mul_f32 v164, v164, v16 :: v_dual_mul_f32 v165, v165, v17
        v_dual_mul_f32 v166, v166, v16 :: v_dual_mul_f32 v167, v167, v17
        v_dual_mul_f32 v168, v168, v16 :: v_dual_mul_f32 v169, v169, v17
        v_dual_mul_f32 v170, v170, v16 :: v_dual_mul_f32 v171, v171, v17
        v_dual_mul_f32 v172, v172, v16 :: v_dual_mul_f32 v173, v173, v17
        v_dual_mul_f32 v174, v174, v16 :: v_dual_mul_f32 v175, v175, v17
        v_dual_add_f32 v160, s60, v160 :: v_dual_add_f32 v161, s60, v161
        v_dual_add_f32 v162, s60, v162 :: v_dual_add_f32 v163, s60, v163
        v_dual_add_f32 v164, s60, v164 :: v_dual_add_f32 v165, s60, v165
        v_dual_add_f32 v166, s60, v166 :: v_dual_add_f32 v167, s60, v167
        v_dual_add_f32 v168, s60, v168 :: v_dual_add_f32 v169, s60, v169
        v_dual_add_f32 v170, s60, v170 :: v_dual_add_f32 v171, s60, v171
        v_dual_add_f32 v172, s60, v172 :: v_dual_add_f32 v173, s60, v173
        v_dual_add_f32 v174, s60, v174 :: v_dual_add_f32 v175, s60, v175
        v_perm_b32 v28, v161, v160, 0x0c0c0501
        v_perm_b32 v29, v163, v162, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v165, v164, 0x0c0c0501
        v_perm_b32 v29, v167, v166, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v169, v168, 0x0c0c0501
        v_perm_b32 v29, v171, v170, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v173, v172, 0x0c0c0501
        v_perm_b32 v29, v175, v174, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v161, v160, 0x0c0c0400
        v_perm_b32 v29, v163, v162, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v165, v164, 0x0c0c0400
        v_perm_b32 v29, v167, v166, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v169, v168, 0x0c0c0400
        v_perm_b32 v29, v171, v170, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v173, v172, 0x0c0c0400
        v_perm_b32 v29, v175, v174, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:6592
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:7104
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:6528
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v176|, |v177|, |v178|
        v_maximum3_f32 v8, v8, |v179|, |v180|
        v_maximum3_f32 v8, v8, |v181|, |v182|
        v_maximum3_f32 v8, v8, |v183|, |v184|
        v_maximum3_f32 v8, v8, |v185|, |v186|
        v_maximum3_f32 v8, v8, |v187|, |v188|
        v_maximum3_f32 v8, v8, |v189|, |v190|
        v_maximum_f32 v8, v8, |v191|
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
        v_dual_mul_f32 v176, v176, v16 :: v_dual_mul_f32 v177, v177, v17
        v_dual_mul_f32 v178, v178, v16 :: v_dual_mul_f32 v179, v179, v17
        v_dual_mul_f32 v180, v180, v16 :: v_dual_mul_f32 v181, v181, v17
        v_dual_mul_f32 v182, v182, v16 :: v_dual_mul_f32 v183, v183, v17
        v_dual_mul_f32 v184, v184, v16 :: v_dual_mul_f32 v185, v185, v17
        v_dual_mul_f32 v186, v186, v16 :: v_dual_mul_f32 v187, v187, v17
        v_dual_mul_f32 v188, v188, v16 :: v_dual_mul_f32 v189, v189, v17
        v_dual_mul_f32 v190, v190, v16 :: v_dual_mul_f32 v191, v191, v17
        v_dual_add_f32 v176, s60, v176 :: v_dual_add_f32 v177, s60, v177
        v_dual_add_f32 v178, s60, v178 :: v_dual_add_f32 v179, s60, v179
        v_dual_add_f32 v180, s60, v180 :: v_dual_add_f32 v181, s60, v181
        v_dual_add_f32 v182, s60, v182 :: v_dual_add_f32 v183, s60, v183
        v_dual_add_f32 v184, s60, v184 :: v_dual_add_f32 v185, s60, v185
        v_dual_add_f32 v186, s60, v186 :: v_dual_add_f32 v187, s60, v187
        v_dual_add_f32 v188, s60, v188 :: v_dual_add_f32 v189, s60, v189
        v_dual_add_f32 v190, s60, v190 :: v_dual_add_f32 v191, s60, v191
        v_perm_b32 v28, v177, v176, 0x0c0c0501
        v_perm_b32 v29, v179, v178, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v181, v180, 0x0c0c0501
        v_perm_b32 v29, v183, v182, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v185, v184, 0x0c0c0501
        v_perm_b32 v29, v187, v186, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v189, v188, 0x0c0c0501
        v_perm_b32 v29, v191, v190, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v177, v176, 0x0c0c0400
        v_perm_b32 v29, v179, v178, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v181, v180, 0x0c0c0400
        v_perm_b32 v29, v183, v182, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v185, v184, 0x0c0c0400
        v_perm_b32 v29, v187, v186, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v189, v188, 0x0c0c0400
        v_perm_b32 v29, v191, v190, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:7680
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:8192
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:7616
        s_mov_b32 exec_lo, -1
        s_endpgm
