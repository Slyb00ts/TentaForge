// =============================================================================
// File: gemma4_attention_head_rows_full_q32_kv4_gfx1201_v1.s
// Description: Project-owned gfx1201 decode and verify attention of Gemma 4 31B's full layers over its half-precision cache over every seat of a wave in one dispatch: 16 heads of 512 over 1 key heads, unscaled scores, a pool row of 2048 half-precision elements through the seat's block table, on half-precision matrix instructions. A tile's sixteen rows are a key head's query heads over two tokens, so each key and value tile is read once a key head; every row's products, softmax and folds are the per-head program's, so a row answers the shared walk's bits.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_attention_head_rows_full_q32_kv4_gfx1201_v1.s
// =============================================================================

        .text
        // the seat's record: s[0:1] from here names it, as a dispatch of the seat alone
        s_load_dwordx2 s[12:13], s[0:1], 0x0
        // s[70:71] the spread region, the dispatch's second argument
        s_load_dwordx2 s[70:71], s[0:1], 0x8
        // s15 the slot's shift, the dispatch's third argument: the workgroups of a seat's slot, as
        // a shift, of the tiles of the wave's widest seat (`gemma4_slot_shift`); a tile past a seat's
        // tokens ends at once, so a slot is only as wide as the wave's rows need
        s_load_dword s15, s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_lshr_b32 s14, ttmp9, s15
        s_lshl_b32 s14, s14, 6
        s_add_u32 s0, s12, s14
        s_addc_u32 s1, s13, 0
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_load_dword s16, s[0:1], 0x38
        s_load_dwordx2 s[40:41], s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        // The head count is not a power of two here, so the tile of queries and the head come
        // out of a division rather than a shift and a mask.
        // the workgroup within its seat's slot
        s_bfm_b32 s19, s15, 0
        s_and_b32 s19, ttmp9, s19
        // s68 the workgroup of the head's spread walk, then the tile and the head
        s_and_b32 s68, s19, 7
        s_lshr_b32 s19, s19, 3
        // s30 the tile, s20 the first query head of the key head the tile's rows read
        s_lshr_b32 s30, s19, 0
        s_and_b32 s20, 0, s19
        s_lshl_b32 s20, s20, 4
        s_lshl_b32 s21, s30, 0
        // a tile of the seat's slot past its tokens has no row to answer
        s_cmp_lt_u32 s21, s16
        s_cbranch_scc1 .Lseat_tile
        s_endpgm
.Lseat_tile:
        // **a unit with no range of its tile ends at once**: its key tiles start past every row's last key, so
        // it would publish an empty sum that the fold leaves out of every row; the fold counts only the units
        // that hold a range (s58 the tile's walk end in tiles, as below; s59 the unit's first tile); a per-head
        // workgroup of the first two always runs, one past them (the deep walk's) is its first unit's
        s_add_u32 s58, s14, s21
        s_add_u32 s58, s58, 0
        s_add_u32 s59, s14, s16
        s_sub_u32 s59, s59, 1
        s_min_u32 s58, s58, s59
        s_lshr_b32 s58, s58, 4
        s_add_u32 s58, s58, 1
        s_mul_i32 s89, s68, 4
        s_cmp_lt_u32 s68, 2
        s_cbranch_scc1 .Lunit_holds
        s_mul_i32 s59, s89, 8
        s_cmp_ge_u32 s89, 8
        s_cselect_b32 s86, 64, 0
        s_add_u32 s59, s59, s86
        s_cmp_lt_u32 s59, s58
        s_cbranch_scc1 .Lunit_holds
        s_endpgm
.Lunit_holds:
        // the key head these query heads share
        s_lshr_b32 s31, s20, 4
        s_mul_i32 s22, s31, 512
        s_add_u32 s22, s18, s22
        s_mul_i32 s23, s20, 512
        v_lshrrev_b32 v5, 5, v0
        v_readfirstlane_b32 s47, v5
        s_nop 1
        // s48 the pair of waves, s45 and s47 the wave's half of the head
        s_lshr_b32 s48, s47, 1
        s_and_b32 s47, s47, 1
        s_mov_b32 s45, s47
        s_lshl_b32 s47, s47, 8
        s_add_u32 s22, s22, s47
        s_add_u32 s23, s23, s47
        // s69 the unit of the whole walk: the workgroup's units after the workgroups before it
        s_mul_i32 s69, s68, 4
        s_add_u32 s69, s69, s48
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v245, 3, v3
        v_lshrrev_b32 v246, 4, v2
        v_add_u32 v246, s21, v246
        v_add_u32 v246, s14, v246
        v_mov_b32 v247, 0xf149f2ca
        // the identity lane pattern, so the exchange swaps the two halves of the wave
        // rather than broadcasting one lane of them
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // A tile can run past the last token of the chunk. Its rows are held to the last token
        // there is, so nothing they read leaves the buffer, and their answers are not stored.
        s_sub_u32 s17, s16, 1
        v_lshrrev_b32 v248, 4, v2
        v_add_u32 v248, s21, v248
        v_min_u32 v249, s17, v248
        // query operand: loaded as single precision, converted once
        v_mul_u32_u24 v244, 8192, v249
        v_add_u32 v244, s23, v244
        v_and_b32 v248, 15, v2
        v_mad_u32_u24 v244, v248, 512, v244
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v244, v248, v244
        v_lshlrev_b32 v244, 2, v244
        // **the query in one round trip**: the lane's whole query in single precision lands in the output's
        // registers, idle until the walk, then each dimension tile is converted and packed as before
        global_load_dwordx4 v[72:75], v244, s[6:7] offset:0
        global_load_dwordx4 v[76:79], v244, s[6:7] offset:16
        global_load_dwordx4 v[80:83], v244, s[6:7] offset:64
        global_load_dwordx4 v[84:87], v244, s[6:7] offset:80
        global_load_dwordx4 v[88:91], v244, s[6:7] offset:128
        global_load_dwordx4 v[92:95], v244, s[6:7] offset:144
        global_load_dwordx4 v[96:99], v244, s[6:7] offset:192
        global_load_dwordx4 v[100:103], v244, s[6:7] offset:208
        global_load_dwordx4 v[104:107], v244, s[6:7] offset:256
        global_load_dwordx4 v[108:111], v244, s[6:7] offset:272
        global_load_dwordx4 v[112:115], v244, s[6:7] offset:320
        global_load_dwordx4 v[116:119], v244, s[6:7] offset:336
        global_load_dwordx4 v[120:123], v244, s[6:7] offset:384
        global_load_dwordx4 v[124:127], v244, s[6:7] offset:400
        global_load_dwordx4 v[128:131], v244, s[6:7] offset:448
        global_load_dwordx4 v[132:135], v244, s[6:7] offset:464
        global_load_dwordx4 v[136:139], v244, s[6:7] offset:512
        global_load_dwordx4 v[140:143], v244, s[6:7] offset:528
        global_load_dwordx4 v[144:147], v244, s[6:7] offset:576
        global_load_dwordx4 v[148:151], v244, s[6:7] offset:592
        global_load_dwordx4 v[152:155], v244, s[6:7] offset:640
        global_load_dwordx4 v[156:159], v244, s[6:7] offset:656
        global_load_dwordx4 v[160:163], v244, s[6:7] offset:704
        global_load_dwordx4 v[164:167], v244, s[6:7] offset:720
        global_load_dwordx4 v[168:171], v244, s[6:7] offset:768
        global_load_dwordx4 v[172:175], v244, s[6:7] offset:784
        global_load_dwordx4 v[176:179], v244, s[6:7] offset:832
        global_load_dwordx4 v[180:183], v244, s[6:7] offset:848
        global_load_dwordx4 v[184:187], v244, s[6:7] offset:896
        global_load_dwordx4 v[188:191], v244, s[6:7] offset:912
        global_load_dwordx4 v[192:195], v244, s[6:7] offset:960
        global_load_dwordx4 v[196:199], v244, s[6:7] offset:976
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f16_f32 v72, v72
        v_cvt_f16_f32 v73, v73
        v_cvt_f16_f32 v74, v74
        v_cvt_f16_f32 v75, v75
        v_cvt_f16_f32 v76, v76
        v_cvt_f16_f32 v77, v77
        v_cvt_f16_f32 v78, v78
        v_cvt_f16_f32 v79, v79
        v_pack_b32_f16 v8, v72, v73
        v_pack_b32_f16 v9, v74, v75
        v_pack_b32_f16 v10, v76, v77
        v_pack_b32_f16 v11, v78, v79
        v_cvt_f16_f32 v80, v80
        v_cvt_f16_f32 v81, v81
        v_cvt_f16_f32 v82, v82
        v_cvt_f16_f32 v83, v83
        v_cvt_f16_f32 v84, v84
        v_cvt_f16_f32 v85, v85
        v_cvt_f16_f32 v86, v86
        v_cvt_f16_f32 v87, v87
        v_pack_b32_f16 v12, v80, v81
        v_pack_b32_f16 v13, v82, v83
        v_pack_b32_f16 v14, v84, v85
        v_pack_b32_f16 v15, v86, v87
        v_cvt_f16_f32 v88, v88
        v_cvt_f16_f32 v89, v89
        v_cvt_f16_f32 v90, v90
        v_cvt_f16_f32 v91, v91
        v_cvt_f16_f32 v92, v92
        v_cvt_f16_f32 v93, v93
        v_cvt_f16_f32 v94, v94
        v_cvt_f16_f32 v95, v95
        v_pack_b32_f16 v16, v88, v89
        v_pack_b32_f16 v17, v90, v91
        v_pack_b32_f16 v18, v92, v93
        v_pack_b32_f16 v19, v94, v95
        v_cvt_f16_f32 v96, v96
        v_cvt_f16_f32 v97, v97
        v_cvt_f16_f32 v98, v98
        v_cvt_f16_f32 v99, v99
        v_cvt_f16_f32 v100, v100
        v_cvt_f16_f32 v101, v101
        v_cvt_f16_f32 v102, v102
        v_cvt_f16_f32 v103, v103
        v_pack_b32_f16 v20, v96, v97
        v_pack_b32_f16 v21, v98, v99
        v_pack_b32_f16 v22, v100, v101
        v_pack_b32_f16 v23, v102, v103
        v_cvt_f16_f32 v104, v104
        v_cvt_f16_f32 v105, v105
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_pack_b32_f16 v24, v104, v105
        v_pack_b32_f16 v25, v106, v107
        v_pack_b32_f16 v26, v108, v109
        v_pack_b32_f16 v27, v110, v111
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v28, v112, v113
        v_pack_b32_f16 v29, v114, v115
        v_pack_b32_f16 v30, v116, v117
        v_pack_b32_f16 v31, v118, v119
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v32, v120, v121
        v_pack_b32_f16 v33, v122, v123
        v_pack_b32_f16 v34, v124, v125
        v_pack_b32_f16 v35, v126, v127
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v36, v128, v129
        v_pack_b32_f16 v37, v130, v131
        v_pack_b32_f16 v38, v132, v133
        v_pack_b32_f16 v39, v134, v135
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_pack_b32_f16 v40, v136, v137
        v_pack_b32_f16 v41, v138, v139
        v_pack_b32_f16 v42, v140, v141
        v_pack_b32_f16 v43, v142, v143
        v_cvt_f16_f32 v144, v144
        v_cvt_f16_f32 v145, v145
        v_cvt_f16_f32 v146, v146
        v_cvt_f16_f32 v147, v147
        v_cvt_f16_f32 v148, v148
        v_cvt_f16_f32 v149, v149
        v_cvt_f16_f32 v150, v150
        v_cvt_f16_f32 v151, v151
        v_pack_b32_f16 v44, v144, v145
        v_pack_b32_f16 v45, v146, v147
        v_pack_b32_f16 v46, v148, v149
        v_pack_b32_f16 v47, v150, v151
        v_cvt_f16_f32 v152, v152
        v_cvt_f16_f32 v153, v153
        v_cvt_f16_f32 v154, v154
        v_cvt_f16_f32 v155, v155
        v_cvt_f16_f32 v156, v156
        v_cvt_f16_f32 v157, v157
        v_cvt_f16_f32 v158, v158
        v_cvt_f16_f32 v159, v159
        v_pack_b32_f16 v48, v152, v153
        v_pack_b32_f16 v49, v154, v155
        v_pack_b32_f16 v50, v156, v157
        v_pack_b32_f16 v51, v158, v159
        v_cvt_f16_f32 v160, v160
        v_cvt_f16_f32 v161, v161
        v_cvt_f16_f32 v162, v162
        v_cvt_f16_f32 v163, v163
        v_cvt_f16_f32 v164, v164
        v_cvt_f16_f32 v165, v165
        v_cvt_f16_f32 v166, v166
        v_cvt_f16_f32 v167, v167
        v_pack_b32_f16 v52, v160, v161
        v_pack_b32_f16 v53, v162, v163
        v_pack_b32_f16 v54, v164, v165
        v_pack_b32_f16 v55, v166, v167
        v_cvt_f16_f32 v168, v168
        v_cvt_f16_f32 v169, v169
        v_cvt_f16_f32 v170, v170
        v_cvt_f16_f32 v171, v171
        v_cvt_f16_f32 v172, v172
        v_cvt_f16_f32 v173, v173
        v_cvt_f16_f32 v174, v174
        v_cvt_f16_f32 v175, v175
        v_pack_b32_f16 v56, v168, v169
        v_pack_b32_f16 v57, v170, v171
        v_pack_b32_f16 v58, v172, v173
        v_pack_b32_f16 v59, v174, v175
        v_cvt_f16_f32 v176, v176
        v_cvt_f16_f32 v177, v177
        v_cvt_f16_f32 v178, v178
        v_cvt_f16_f32 v179, v179
        v_cvt_f16_f32 v180, v180
        v_cvt_f16_f32 v181, v181
        v_cvt_f16_f32 v182, v182
        v_cvt_f16_f32 v183, v183
        v_pack_b32_f16 v60, v176, v177
        v_pack_b32_f16 v61, v178, v179
        v_pack_b32_f16 v62, v180, v181
        v_pack_b32_f16 v63, v182, v183
        v_cvt_f16_f32 v184, v184
        v_cvt_f16_f32 v185, v185
        v_cvt_f16_f32 v186, v186
        v_cvt_f16_f32 v187, v187
        v_cvt_f16_f32 v188, v188
        v_cvt_f16_f32 v189, v189
        v_cvt_f16_f32 v190, v190
        v_cvt_f16_f32 v191, v191
        v_pack_b32_f16 v64, v184, v185
        v_pack_b32_f16 v65, v186, v187
        v_pack_b32_f16 v66, v188, v189
        v_pack_b32_f16 v67, v190, v191
        v_cvt_f16_f32 v192, v192
        v_cvt_f16_f32 v193, v193
        v_cvt_f16_f32 v194, v194
        v_cvt_f16_f32 v195, v195
        v_cvt_f16_f32 v196, v196
        v_cvt_f16_f32 v197, v197
        v_cvt_f16_f32 v198, v198
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v68, v192, v193
        v_pack_b32_f16 v69, v194, v195
        v_pack_b32_f16 v70, v196, v197
        v_pack_b32_f16 v71, v198, v199
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        v_mul_u32_u24 v254, 2048, v2
        v_add_u32 v254, s22, v254
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v254, v248, v254
        v_lshlrev_b32 v254, 1, v254
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and dimension 8*((D/8) mod 2)
        v_lshrrev_b32 v248, 4, v1
        v_lshlrev_b32 v248, 3, v248
        v_and_b32 v249, 7, v1
        v_add_u32 v248, v249, v248
        v_mul_u32_u24 v255, 2048, v248
        v_add_u32 v255, s22, v255
        v_lshrrev_b32 v248, 3, v1
        v_and_b32 v248, 1, v248
        v_lshlrev_b32 v248, 3, v248
        v_add_u32 v255, v248, v255
        v_lshlrev_b32 v255, 1, v255
        v_mov_b32 v240, v247
        v_mov_b32 v241, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_mov_b32 v144, 0
        v_mov_b32 v145, 0
        v_mov_b32 v146, 0
        v_mov_b32 v147, 0
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        v_mov_b32 v152, 0
        v_mov_b32 v153, 0
        v_mov_b32 v154, 0
        v_mov_b32 v155, 0
        v_mov_b32 v156, 0
        v_mov_b32 v157, 0
        v_mov_b32 v158, 0
        v_mov_b32 v159, 0
        v_mov_b32 v160, 0
        v_mov_b32 v161, 0
        v_mov_b32 v162, 0
        v_mov_b32 v163, 0
        v_mov_b32 v164, 0
        v_mov_b32 v165, 0
        v_mov_b32 v166, 0
        v_mov_b32 v167, 0
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_mov_b32 v176, 0
        v_mov_b32 v177, 0
        v_mov_b32 v178, 0
        v_mov_b32 v179, 0
        v_mov_b32 v180, 0
        v_mov_b32 v181, 0
        v_mov_b32 v182, 0
        v_mov_b32 v183, 0
        v_mov_b32 v184, 0
        v_mov_b32 v185, 0
        v_mov_b32 v186, 0
        v_mov_b32 v187, 0
        v_mov_b32 v188, 0
        v_mov_b32 v189, 0
        v_mov_b32 v190, 0
        v_mov_b32 v191, 0
        v_mov_b32 v192, 0
        v_mov_b32 v193, 0
        v_mov_b32 v194, 0
        v_mov_b32 v195, 0
        v_mov_b32 v196, 0
        v_mov_b32 v197, 0
        v_mov_b32 v198, 0
        v_mov_b32 v199, 0
        // key tiles this wave must walk: every position up to the last query of its tile
        // Counted from the tile's **last** query, not its first: a chunk that does not start on
        // a tile boundary would otherwise stop one tile short of what its last row can see.
        s_add_u32 s24, s14, s21
        s_add_u32 s25, s24, 0
        // a seat's last query is its last token's: its blocks are mapped that far and no
        // further, and the tiles past it are past every row of this tile
        s_add_u32 s46, s14, s16
        s_sub_u32 s46, s46, 1
        s_min_u32 s25, s25, s46
        s_lshr_b32 s25, s25, 4
        s_add_u32 s25, s25, 1
        // **The pair's ranges**: range k of the absolute key grid is pair k mod pairs'; this
        // pair starts at its first, s27 the tile and s26 its position. s56 is the iterations
        // every pair of the workgroup steps through, its first pair's tile count, s57 the iteration.
        s_mul_i32 s27, s69, 8
        s_cmp_ge_u32 s69, 8
        s_cselect_b32 s86, 64, 0
        s_add_u32 s27, s27, s86
        s_lshl_b32 s26, s27, 4
        // **the deep walk's count**: the first unit's tiles below the depth (none past the first units), then
        // its tiles of the cycles of the deep walk's units past it
        s_mul_i32 s72, s68, 32
        s_min_u32 s87, s25, 64
        s_lshr_b32 s56, s87, 6
        s_lshl_b32 s56, s56, 3
        s_and_b32 s57, s87, 63
        s_sub_i32 s57, s57, s72
        s_max_i32 s57, s57, 0
        s_min_u32 s57, s57, 8
        s_add_u32 s56, s56, s57
        s_cmp_ge_u32 s72, 64
        s_cselect_b32 s56, 0, s56
        s_sub_i32 s87, s25, 64
        s_max_i32 s87, s87, 0
        s_lshr_b32 s88, s87, 8
        s_lshl_b32 s88, s88, 3
        s_and_b32 s57, s87, 255
        s_sub_i32 s57, s57, s72
        s_max_i32 s57, s57, 0
        s_min_u32 s57, s57, 8
        s_add_u32 s56, s56, s88
        s_add_u32 s56, s56, s57
        s_mov_b32 s57, 0
        // the first tile's block entry, a tile ahead of its walk (s99)
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc0 .Lentry_first
        s_lshl_b32 s42, s27, 2
        s_load_dword s99, s[40:41], s42
.Lentry_first:
.Lkeytile:
        // a pair past its last range steps through the exchange's barriers alone
        s_cmp_ge_u32 s27, s25
        s_cbranch_scc1 .Lpad
        // **Where this tile is, from the block table.** A tile is sixteen positions and a block
        // is sixteen positions, and the walk starts at zero, so a tile is exactly one block and
        // one entry places it; the lane's own part is added to it and nothing is
        // advanced from tile to tile.
        // this tile's entry, read a tile ahead; the next tile's asked for now (s98 that tile)
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mov_b32 s43, s99
        s_add_u32 s98, s27, 1
        s_and_b32 s59, s98, 7
        s_cmp_eq_u32 s59, 0
        s_cselect_b32 s59, 56, 0
        // past the depth the deep walk's units step further (the first units' step lands on their first deep range)
        s_cmp_gt_u32 s98, 64
        s_cselect_b32 s86, 192, 0
        s_cmp_eq_u32 s59, 0
        s_cselect_b32 s86, 0, s86
        s_add_u32 s98, s98, s86
        s_add_u32 s98, s98, s59
        s_cmp_lt_u32 s98, s25
        s_cbranch_scc0 .Lentry_next
        s_lshl_b32 s42, s98, 2
        s_load_dword s99, s[40:41], s42
.Lentry_next:
        // **the block's bytes in 64 bits**: block · 16 · the row's bytes passes 2^32 past the
        // pool's first 2^32 bytes, so the tile's key and value bases are 64-bit sums of their
        // arenas' bases, s[36:37] and s[38:39], and the lane's part stays the 32-bit offset
        s_lshr_b32 s39, s43, 16
        s_lshl_b32 s38, s43, 16
        s_add_u32 s36, s8, s38
        s_addc_u32 s37, s9, s39
        s_add_u32 s38, s10, s38
        s_addc_u32 s39, s11, s39
        v_mov_b32 v242, v254
        v_mov_b32 v243, v255
        v_mov_b32 v200, 0
        v_mov_b32 v201, 0
        v_mov_b32 v202, 0
        v_mov_b32 v203, 0
        v_mov_b32 v204, 0
        v_mov_b32 v205, 0
        v_mov_b32 v206, 0
        v_mov_b32 v207, 0
        global_load_dwordx4 v[208:211], v242, s[36:37] offset:0
        global_load_dwordx4 v[212:215], v242, s[36:37] offset:32
        global_load_dwordx4 v[216:219], v242, s[36:37] offset:64
        global_load_dwordx4 v[220:223], v242, s[36:37] offset:96
        global_load_dwordx4 v[224:227], v242, s[36:37] offset:128
        global_load_dwordx4 v[228:231], v242, s[36:37] offset:160
        global_load_dwordx4 v[232:235], v242, s[36:37] offset:192
        global_load_dwordx4 v[236:239], v242, s[36:37] offset:224
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[8:11], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[12:15], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[16:19], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[20:23], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[224:227], v[24:27], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[228:231], v[28:31], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[232:235], v[32:35], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[236:239], v[36:39], v[200:207]
        global_load_dwordx4 v[208:211], v242, s[36:37] offset:256
        global_load_dwordx4 v[212:215], v242, s[36:37] offset:288
        global_load_dwordx4 v[216:219], v242, s[36:37] offset:320
        global_load_dwordx4 v[220:223], v242, s[36:37] offset:352
        global_load_dwordx4 v[224:227], v242, s[36:37] offset:384
        global_load_dwordx4 v[228:231], v242, s[36:37] offset:416
        global_load_dwordx4 v[232:235], v242, s[36:37] offset:448
        global_load_dwordx4 v[236:239], v242, s[36:37] offset:480
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[40:43], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[44:47], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[48:51], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[52:55], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[224:227], v[56:59], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[228:231], v[60:63], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[232:235], v[64:67], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[236:239], v[68:71], v[200:207]
        v_lshlrev_b32 v248, 5, v0
        ds_store_b128 v248, v[200:203]
        ds_store_b128 v248, v[204:207] offset:16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_xor_b32 v248, 1024, v248
        ds_load_b128 v[208:211], v248
        ds_load_b128 v[212:215], v248 offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_add_f32 v200, v200, v208
        v_add_f32 v201, v201, v209
        v_add_f32 v202, v202, v210
        v_add_f32 v203, v203, v211
        v_add_f32 v204, v204, v212
        v_add_f32 v205, v205, v213
        v_add_f32 v206, v206, v214
        v_add_f32 v207, v207, v215
        v_mul_f32 v200, 0x3f800000, v200
        v_mul_f32 v201, 0x3f800000, v201
        v_mul_f32 v202, 0x3f800000, v202
        v_mul_f32 v203, 0x3f800000, v203
        v_mul_f32 v204, 0x3f800000, v204
        v_mul_f32 v205, 0x3f800000, v205
        v_mul_f32 v206, 0x3f800000, v206
        v_mul_f32 v207, 0x3f800000, v207
        // causal bound without a branch: a key past this lane's query is pushed out of range
        s_wait_alu 0xfffe
        v_add_u32 v248, s26, v245
        v_cmp_class_f32_e64 s2, v200, 0x4
        v_cmp_class_f32_e64 s3, v201, 0x4
        v_cmp_class_f32_e64 s50, v202, 0x4
        v_cmp_class_f32_e64 s51, v203, 0x4
        v_cmp_class_f32_e64 s52, v204, 0x4
        v_cmp_class_f32_e64 s53, v205, 0x4
        v_cmp_class_f32_e64 s54, v206, 0x4
        v_cmp_class_f32_e64 s55, v207, 0x4
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v200, v200, 0x7fc00000, s2
        v_cndmask_b32_e64 v201, v201, 0x7fc00000, s3
        v_cndmask_b32_e64 v202, v202, 0x7fc00000, s50
        v_cndmask_b32_e64 v203, v203, 0x7fc00000, s51
        v_cndmask_b32_e64 v204, v204, 0x7fc00000, s52
        v_cndmask_b32_e64 v205, v205, 0x7fc00000, s53
        v_cndmask_b32_e64 v206, v206, 0x7fc00000, s54
        v_cndmask_b32_e64 v207, v207, 0x7fc00000, s55
        v_add_u32 v249, 0, v248
        v_cmp_le_u32_e64 s2, v249, v246
        v_add_u32 v249, 1, v248
        v_cmp_le_u32_e64 s3, v249, v246
        v_add_u32 v249, 2, v248
        v_cmp_le_u32_e64 s50, v249, v246
        v_add_u32 v249, 3, v248
        v_cmp_le_u32_e64 s51, v249, v246
        v_add_u32 v249, 4, v248
        v_cmp_le_u32_e64 s52, v249, v246
        v_add_u32 v249, 5, v248
        v_cmp_le_u32_e64 s53, v249, v246
        v_add_u32 v249, 6, v248
        v_cmp_le_u32_e64 s54, v249, v246
        v_add_u32 v249, 7, v248
        v_cmp_le_u32_e64 s55, v249, v246
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v200, 0xff800000, v200, s2
        v_cndmask_b32_e64 v201, 0xff800000, v201, s3
        v_cndmask_b32_e64 v202, 0xff800000, v202, s50
        v_cndmask_b32_e64 v203, 0xff800000, v203, s51
        v_cndmask_b32_e64 v204, 0xff800000, v204, s52
        v_cndmask_b32_e64 v205, 0xff800000, v205, s53
        v_cndmask_b32_e64 v206, 0xff800000, v206, s54
        v_cndmask_b32_e64 v207, 0xff800000, v207, s55
        // row maximum: eight registers of this lane, then the other half of the wave
        v_max3_f32 v248, v200, v201, v202
        v_max3_f32 v248, v248, v203, v204
        v_max3_f32 v248, v248, v205, v206
        v_max_f32 v248, v248, v207
        v_permlanex16_b32 v249, v248, s28, s29
        v_max_f32 v248, v248, v249
        v_max_f32 v250, v240, v248
        v_sub_f32 v251, v240, v250
        v_mul_f32 v251, 0x3fb8aa3b, v251
        v_exp_f32 v251, v251
        v_mov_b32 v240, v250
        // every exponential in one run: it pairs with vector arithmetic but not with a
        // matrix instruction
        v_sub_f32 v200, v200, v250
        v_sub_f32 v201, v201, v250
        v_sub_f32 v202, v202, v250
        v_sub_f32 v203, v203, v250
        v_sub_f32 v204, v204, v250
        v_sub_f32 v205, v205, v250
        v_sub_f32 v206, v206, v250
        v_sub_f32 v207, v207, v250
        v_mul_f32 v200, 0x3fb8aa3b, v200
        v_mul_f32 v201, 0x3fb8aa3b, v201
        v_mul_f32 v202, 0x3fb8aa3b, v202
        v_mul_f32 v203, 0x3fb8aa3b, v203
        v_mul_f32 v204, 0x3fb8aa3b, v204
        v_mul_f32 v205, 0x3fb8aa3b, v205
        v_mul_f32 v206, 0x3fb8aa3b, v206
        v_mul_f32 v207, 0x3fb8aa3b, v207
        v_exp_f32 v200, v200
        v_exp_f32 v201, v201
        v_exp_f32 v202, v202
        v_exp_f32 v203, v203
        v_exp_f32 v204, v204
        v_exp_f32 v205, v205
        v_exp_f32 v206, v206
        v_exp_f32 v207, v207
        v_add_f32 v252, v200, v201
        v_add_f32 v252, v252, v202
        v_add_f32 v252, v252, v203
        v_add_f32 v252, v252, v204
        v_add_f32 v252, v252, v205
        v_add_f32 v252, v252, v206
        v_add_f32 v252, v252, v207
        v_permlanex16_b32 v253, v252, s28, s29
        v_add_f32 v252, v252, v253
        v_mul_f32 v241, v241, v251
        v_add_f32 v241, v241, v252
        // the weights become the second product's operand where they already sit; the scratch
        // the key staged through is free by now and holds the conversion
        v_cvt_f16_f32 v208, v200
        v_cvt_f16_f32 v209, v201
        v_cvt_f16_f32 v210, v202
        v_cvt_f16_f32 v211, v203
        v_cvt_f16_f32 v212, v204
        v_cvt_f16_f32 v213, v205
        v_cvt_f16_f32 v214, v206
        v_cvt_f16_f32 v215, v207
        v_pack_b32_f16 v200, v208, v209
        v_pack_b32_f16 v201, v210, v211
        v_pack_b32_f16 v202, v212, v213
        v_pack_b32_f16 v203, v214, v215
        v_mul_f32 v72, v72, v251
        v_mul_f32 v73, v73, v251
        v_mul_f32 v74, v74, v251
        v_mul_f32 v75, v75, v251
        v_mul_f32 v76, v76, v251
        v_mul_f32 v77, v77, v251
        v_mul_f32 v78, v78, v251
        v_mul_f32 v79, v79, v251
        v_mul_f32 v80, v80, v251
        v_mul_f32 v81, v81, v251
        v_mul_f32 v82, v82, v251
        v_mul_f32 v83, v83, v251
        v_mul_f32 v84, v84, v251
        v_mul_f32 v85, v85, v251
        v_mul_f32 v86, v86, v251
        v_mul_f32 v87, v87, v251
        v_mul_f32 v88, v88, v251
        v_mul_f32 v89, v89, v251
        v_mul_f32 v90, v90, v251
        v_mul_f32 v91, v91, v251
        v_mul_f32 v92, v92, v251
        v_mul_f32 v93, v93, v251
        v_mul_f32 v94, v94, v251
        v_mul_f32 v95, v95, v251
        v_mul_f32 v96, v96, v251
        v_mul_f32 v97, v97, v251
        v_mul_f32 v98, v98, v251
        v_mul_f32 v99, v99, v251
        v_mul_f32 v100, v100, v251
        v_mul_f32 v101, v101, v251
        v_mul_f32 v102, v102, v251
        v_mul_f32 v103, v103, v251
        v_mul_f32 v104, v104, v251
        v_mul_f32 v105, v105, v251
        v_mul_f32 v106, v106, v251
        v_mul_f32 v107, v107, v251
        v_mul_f32 v108, v108, v251
        v_mul_f32 v109, v109, v251
        v_mul_f32 v110, v110, v251
        v_mul_f32 v111, v111, v251
        v_mul_f32 v112, v112, v251
        v_mul_f32 v113, v113, v251
        v_mul_f32 v114, v114, v251
        v_mul_f32 v115, v115, v251
        v_mul_f32 v116, v116, v251
        v_mul_f32 v117, v117, v251
        v_mul_f32 v118, v118, v251
        v_mul_f32 v119, v119, v251
        v_mul_f32 v120, v120, v251
        v_mul_f32 v121, v121, v251
        v_mul_f32 v122, v122, v251
        v_mul_f32 v123, v123, v251
        v_mul_f32 v124, v124, v251
        v_mul_f32 v125, v125, v251
        v_mul_f32 v126, v126, v251
        v_mul_f32 v127, v127, v251
        v_mul_f32 v128, v128, v251
        v_mul_f32 v129, v129, v251
        v_mul_f32 v130, v130, v251
        v_mul_f32 v131, v131, v251
        v_mul_f32 v132, v132, v251
        v_mul_f32 v133, v133, v251
        v_mul_f32 v134, v134, v251
        v_mul_f32 v135, v135, v251
        v_mul_f32 v136, v136, v251
        v_mul_f32 v137, v137, v251
        v_mul_f32 v138, v138, v251
        v_mul_f32 v139, v139, v251
        v_mul_f32 v140, v140, v251
        v_mul_f32 v141, v141, v251
        v_mul_f32 v142, v142, v251
        v_mul_f32 v143, v143, v251
        v_mul_f32 v144, v144, v251
        v_mul_f32 v145, v145, v251
        v_mul_f32 v146, v146, v251
        v_mul_f32 v147, v147, v251
        v_mul_f32 v148, v148, v251
        v_mul_f32 v149, v149, v251
        v_mul_f32 v150, v150, v251
        v_mul_f32 v151, v151, v251
        v_mul_f32 v152, v152, v251
        v_mul_f32 v153, v153, v251
        v_mul_f32 v154, v154, v251
        v_mul_f32 v155, v155, v251
        v_mul_f32 v156, v156, v251
        v_mul_f32 v157, v157, v251
        v_mul_f32 v158, v158, v251
        v_mul_f32 v159, v159, v251
        v_mul_f32 v160, v160, v251
        v_mul_f32 v161, v161, v251
        v_mul_f32 v162, v162, v251
        v_mul_f32 v163, v163, v251
        v_mul_f32 v164, v164, v251
        v_mul_f32 v165, v165, v251
        v_mul_f32 v166, v166, v251
        v_mul_f32 v167, v167, v251
        v_mul_f32 v168, v168, v251
        v_mul_f32 v169, v169, v251
        v_mul_f32 v170, v170, v251
        v_mul_f32 v171, v171, v251
        v_mul_f32 v172, v172, v251
        v_mul_f32 v173, v173, v251
        v_mul_f32 v174, v174, v251
        v_mul_f32 v175, v175, v251
        v_mul_f32 v176, v176, v251
        v_mul_f32 v177, v177, v251
        v_mul_f32 v178, v178, v251
        v_mul_f32 v179, v179, v251
        v_mul_f32 v180, v180, v251
        v_mul_f32 v181, v181, v251
        v_mul_f32 v182, v182, v251
        v_mul_f32 v183, v183, v251
        v_mul_f32 v184, v184, v251
        v_mul_f32 v185, v185, v251
        v_mul_f32 v186, v186, v251
        v_mul_f32 v187, v187, v251
        v_mul_f32 v188, v188, v251
        v_mul_f32 v189, v189, v251
        v_mul_f32 v190, v190, v251
        v_mul_f32 v191, v191, v251
        v_mul_f32 v192, v192, v251
        v_mul_f32 v193, v193, v251
        v_mul_f32 v194, v194, v251
        v_mul_f32 v195, v195, v251
        v_mul_f32 v196, v196, v251
        v_mul_f32 v197, v197, v251
        v_mul_f32 v198, v198, v251
        v_mul_f32 v199, v199, v251
        s_add_u32 s47, s26, 15
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s47, s46
        s_cselect_b32 s47, 1, 0
        s_cbranch_scc0 .Lvalues_whole
        v_add_u32 v252, s26, v245
        v_add_u32 v248, 0, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v248
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v248, 0, 0xffff, vcc_lo
        v_add_u32 v253, 1, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v253
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v253, 0, 0xffff0000, vcc_lo
        v_or_b32 v248, v248, v253
        v_add_u32 v249, 2, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v249
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v249, 0, 0xffff, vcc_lo
        v_add_u32 v253, 3, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v253
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v253, 0, 0xffff0000, vcc_lo
        v_or_b32 v249, v249, v253
        v_add_u32 v250, 4, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v250
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v250, 0, 0xffff, vcc_lo
        v_add_u32 v253, 5, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v253
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v253, 0, 0xffff0000, vcc_lo
        v_or_b32 v250, v250, v253
        v_add_u32 v251, 6, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v251
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v251, 0, 0xffff, vcc_lo
        v_add_u32 v253, 7, v252
        v_cmp_ge_u32_e32 vcc_lo, s46, v253
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v253, 0, 0xffff0000, vcc_lo
        v_or_b32 v251, v251, v253
.Lvalues_whole:
        global_load_tr_b128 v[208:211], v243, s[38:39] offset:0
        global_load_tr_b128 v[212:215], v243, s[38:39] offset:32
        global_load_tr_b128 v[216:219], v243, s[38:39] offset:64
        global_load_tr_b128 v[220:223], v243, s[38:39] offset:96
        global_load_tr_b128 v[224:227], v243, s[38:39] offset:128
        global_load_tr_b128 v[228:231], v243, s[38:39] offset:160
        global_load_tr_b128 v[232:235], v243, s[38:39] offset:192
        global_load_tr_b128 v[236:239], v243, s[38:39] offset:224
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s47, 0
        s_cbranch_scc1 .Lstage_whole0
        v_and_b32 v208, v248, v208
        v_and_b32 v209, v249, v209
        v_and_b32 v210, v250, v210
        v_and_b32 v211, v251, v211
        v_and_b32 v212, v248, v212
        v_and_b32 v213, v249, v213
        v_and_b32 v214, v250, v214
        v_and_b32 v215, v251, v215
        v_and_b32 v216, v248, v216
        v_and_b32 v217, v249, v217
        v_and_b32 v218, v250, v218
        v_and_b32 v219, v251, v219
        v_and_b32 v220, v248, v220
        v_and_b32 v221, v249, v221
        v_and_b32 v222, v250, v222
        v_and_b32 v223, v251, v223
        v_and_b32 v224, v248, v224
        v_and_b32 v225, v249, v225
        v_and_b32 v226, v250, v226
        v_and_b32 v227, v251, v227
        v_and_b32 v228, v248, v228
        v_and_b32 v229, v249, v229
        v_and_b32 v230, v250, v230
        v_and_b32 v231, v251, v231
        v_and_b32 v232, v248, v232
        v_and_b32 v233, v249, v233
        v_and_b32 v234, v250, v234
        v_and_b32 v235, v251, v235
        v_and_b32 v236, v248, v236
        v_and_b32 v237, v249, v237
        v_and_b32 v238, v250, v238
        v_and_b32 v239, v251, v239
.Lstage_whole0:
        v_wmma_f32_16x16x16_f16 v[72:79], v[208:211], v[200:203], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[212:215], v[200:203], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[216:219], v[200:203], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[220:223], v[200:203], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[224:227], v[200:203], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[228:231], v[200:203], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[232:235], v[200:203], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[236:239], v[200:203], v[128:135]
        global_load_tr_b128 v[208:211], v243, s[38:39] offset:256
        global_load_tr_b128 v[212:215], v243, s[38:39] offset:288
        global_load_tr_b128 v[216:219], v243, s[38:39] offset:320
        global_load_tr_b128 v[220:223], v243, s[38:39] offset:352
        global_load_tr_b128 v[224:227], v243, s[38:39] offset:384
        global_load_tr_b128 v[228:231], v243, s[38:39] offset:416
        global_load_tr_b128 v[232:235], v243, s[38:39] offset:448
        global_load_tr_b128 v[236:239], v243, s[38:39] offset:480
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_eq_u32 s47, 0
        s_cbranch_scc1 .Lstage_whole1
        v_and_b32 v208, v248, v208
        v_and_b32 v209, v249, v209
        v_and_b32 v210, v250, v210
        v_and_b32 v211, v251, v211
        v_and_b32 v212, v248, v212
        v_and_b32 v213, v249, v213
        v_and_b32 v214, v250, v214
        v_and_b32 v215, v251, v215
        v_and_b32 v216, v248, v216
        v_and_b32 v217, v249, v217
        v_and_b32 v218, v250, v218
        v_and_b32 v219, v251, v219
        v_and_b32 v220, v248, v220
        v_and_b32 v221, v249, v221
        v_and_b32 v222, v250, v222
        v_and_b32 v223, v251, v223
        v_and_b32 v224, v248, v224
        v_and_b32 v225, v249, v225
        v_and_b32 v226, v250, v226
        v_and_b32 v227, v251, v227
        v_and_b32 v228, v248, v228
        v_and_b32 v229, v249, v229
        v_and_b32 v230, v250, v230
        v_and_b32 v231, v251, v231
        v_and_b32 v232, v248, v232
        v_and_b32 v233, v249, v233
        v_and_b32 v234, v250, v234
        v_and_b32 v235, v251, v235
        v_and_b32 v236, v248, v236
        v_and_b32 v237, v249, v237
        v_and_b32 v238, v250, v238
        v_and_b32 v239, v251, v239
.Lstage_whole1:
        v_wmma_f32_16x16x16_f16 v[136:143], v[208:211], v[200:203], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[212:215], v[200:203], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[216:219], v[200:203], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[220:223], v[200:203], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[224:227], v[200:203], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[228:231], v[200:203], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[232:235], v[200:203], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[236:239], v[200:203], v[192:199]
        // the next tile, past the other pairs' ranges at the end of one of this pair's
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_and_b32 s59, s27, 7
        s_cmp_eq_u32 s59, 0
        s_cselect_b32 s59, 56, 0
        // past the depth the deep walk's units step further (the first units' step lands on their first deep range)
        s_cmp_gt_u32 s27, 64
        s_cselect_b32 s86, 192, 0
        s_cmp_eq_u32 s59, 0
        s_cselect_b32 s86, 0, s86
        s_add_u32 s27, s27, s86
        s_wait_alu 0xfffe
        s_add_u32 s27, s27, s59
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s27, 4
.Lnext:
        s_add_u32 s57, s57, 1
        s_cmp_lt_u32 s57, s56
        s_cbranch_scc1 .Lkeytile
        s_branch .Lwalk_done
.Lpad:
        // the two barriers of a tile's exchange of partial scores
        s_barrier_signal -1
        s_barrier_wait -1
        s_barrier_signal -1
        s_barrier_wait -1
        s_branch .Lnext
.Lwalk_done:
        // every wave's maximum and total, at [pair][half][lane]
        v_lshlrev_b32 v242, 3, v1
        s_lshl_b32 s49, s48, 1
        s_add_u32 s49, s49, s45
        s_lshl_b32 s49, s49, 8
        v_add_u32 v242, s49, v242
        ds_store_b64 v242, v[240:241]
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // this half's lane of the first pair's maxima, and of a pair's published partials
        v_lshlrev_b32 v242, 3, v1
        s_lshl_b32 s49, s45, 8
        s_wait_alu 0xfffe
        v_add_u32 v242, s49, v242
        v_lshlrev_b32 v243, 4, v1
        s_lshl_b32 s49, s45, 14
        s_wait_alu 0xfffe
        s_add_u32 s49, s49, 2048
        s_wait_alu 0xfffe
        v_add_u32 v243, s49, v243
        s_cmp_lg_u32 s48, 0
        s_cbranch_scc1 .Lgive
        // the first pair: the largest maximum of the pairs, in pair order
        v_mov_b32 v201, v240
        ds_load_b64 v[202:203], v242 offset:512
        s_wait_dscnt 0x0
        v_max_f32 v201, v201, v202
        ds_load_b64 v[202:203], v242 offset:1024
        s_wait_dscnt 0x0
        v_max_f32 v201, v201, v202
        ds_load_b64 v[202:203], v242 offset:1536
        s_wait_dscnt 0x0
        v_max_f32 v201, v201, v202
        v_sub_f32 v200, v240, v201
        v_mul_f32 v200, 0x3fb8aa3b, v200
        v_exp_f32 v200, v200
        s_nop 1
        v_mul_f32 v241, v241, v200
        v_mul_f32 v72, v72, v200
        v_mul_f32 v73, v73, v200
        v_mul_f32 v74, v74, v200
        v_mul_f32 v75, v75, v200
        v_mul_f32 v76, v76, v200
        v_mul_f32 v77, v77, v200
        v_mul_f32 v78, v78, v200
        v_mul_f32 v79, v79, v200
        v_mul_f32 v80, v80, v200
        v_mul_f32 v81, v81, v200
        v_mul_f32 v82, v82, v200
        v_mul_f32 v83, v83, v200
        v_mul_f32 v84, v84, v200
        v_mul_f32 v85, v85, v200
        v_mul_f32 v86, v86, v200
        v_mul_f32 v87, v87, v200
        v_mul_f32 v88, v88, v200
        v_mul_f32 v89, v89, v200
        v_mul_f32 v90, v90, v200
        v_mul_f32 v91, v91, v200
        v_mul_f32 v92, v92, v200
        v_mul_f32 v93, v93, v200
        v_mul_f32 v94, v94, v200
        v_mul_f32 v95, v95, v200
        v_mul_f32 v96, v96, v200
        v_mul_f32 v97, v97, v200
        v_mul_f32 v98, v98, v200
        v_mul_f32 v99, v99, v200
        v_mul_f32 v100, v100, v200
        v_mul_f32 v101, v101, v200
        v_mul_f32 v102, v102, v200
        v_mul_f32 v103, v103, v200
        v_mul_f32 v104, v104, v200
        v_mul_f32 v105, v105, v200
        v_mul_f32 v106, v106, v200
        v_mul_f32 v107, v107, v200
        v_mul_f32 v108, v108, v200
        v_mul_f32 v109, v109, v200
        v_mul_f32 v110, v110, v200
        v_mul_f32 v111, v111, v200
        v_mul_f32 v112, v112, v200
        v_mul_f32 v113, v113, v200
        v_mul_f32 v114, v114, v200
        v_mul_f32 v115, v115, v200
        v_mul_f32 v116, v116, v200
        v_mul_f32 v117, v117, v200
        v_mul_f32 v118, v118, v200
        v_mul_f32 v119, v119, v200
        v_mul_f32 v120, v120, v200
        v_mul_f32 v121, v121, v200
        v_mul_f32 v122, v122, v200
        v_mul_f32 v123, v123, v200
        v_mul_f32 v124, v124, v200
        v_mul_f32 v125, v125, v200
        v_mul_f32 v126, v126, v200
        v_mul_f32 v127, v127, v200
        v_mul_f32 v128, v128, v200
        v_mul_f32 v129, v129, v200
        v_mul_f32 v130, v130, v200
        v_mul_f32 v131, v131, v200
        v_mul_f32 v132, v132, v200
        v_mul_f32 v133, v133, v200
        v_mul_f32 v134, v134, v200
        v_mul_f32 v135, v135, v200
        v_mul_f32 v136, v136, v200
        v_mul_f32 v137, v137, v200
        v_mul_f32 v138, v138, v200
        v_mul_f32 v139, v139, v200
        v_mul_f32 v140, v140, v200
        v_mul_f32 v141, v141, v200
        v_mul_f32 v142, v142, v200
        v_mul_f32 v143, v143, v200
        v_mul_f32 v144, v144, v200
        v_mul_f32 v145, v145, v200
        v_mul_f32 v146, v146, v200
        v_mul_f32 v147, v147, v200
        v_mul_f32 v148, v148, v200
        v_mul_f32 v149, v149, v200
        v_mul_f32 v150, v150, v200
        v_mul_f32 v151, v151, v200
        v_mul_f32 v152, v152, v200
        v_mul_f32 v153, v153, v200
        v_mul_f32 v154, v154, v200
        v_mul_f32 v155, v155, v200
        v_mul_f32 v156, v156, v200
        v_mul_f32 v157, v157, v200
        v_mul_f32 v158, v158, v200
        v_mul_f32 v159, v159, v200
        v_mul_f32 v160, v160, v200
        v_mul_f32 v161, v161, v200
        v_mul_f32 v162, v162, v200
        v_mul_f32 v163, v163, v200
        v_mul_f32 v164, v164, v200
        v_mul_f32 v165, v165, v200
        v_mul_f32 v166, v166, v200
        v_mul_f32 v167, v167, v200
        v_mul_f32 v168, v168, v200
        v_mul_f32 v169, v169, v200
        v_mul_f32 v170, v170, v200
        v_mul_f32 v171, v171, v200
        v_mul_f32 v172, v172, v200
        v_mul_f32 v173, v173, v200
        v_mul_f32 v174, v174, v200
        v_mul_f32 v175, v175, v200
        v_mul_f32 v176, v176, v200
        v_mul_f32 v177, v177, v200
        v_mul_f32 v178, v178, v200
        v_mul_f32 v179, v179, v200
        v_mul_f32 v180, v180, v200
        v_mul_f32 v181, v181, v200
        v_mul_f32 v182, v182, v200
        v_mul_f32 v183, v183, v200
        v_mul_f32 v184, v184, v200
        v_mul_f32 v185, v185, v200
        v_mul_f32 v186, v186, v200
        v_mul_f32 v187, v187, v200
        v_mul_f32 v188, v188, v200
        v_mul_f32 v189, v189, v200
        v_mul_f32 v190, v190, v200
        v_mul_f32 v191, v191, v200
        v_mul_f32 v192, v192, v200
        v_mul_f32 v193, v193, v200
        v_mul_f32 v194, v194, v200
        v_mul_f32 v195, v195, v200
        v_mul_f32 v196, v196, v200
        v_mul_f32 v197, v197, v200
        v_mul_f32 v198, v198, v200
        v_mul_f32 v199, v199, v200
        // pair 1's sums, published
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[202:203], v242 offset:512
        s_wait_dscnt 0x0
        v_sub_f32 v200, v202, v201
        v_mul_f32 v200, 0x3fb8aa3b, v200
        v_exp_f32 v200, v200
        s_nop 1
        ds_load_b128 v[8:11], v243 offset:0
        ds_load_b128 v[12:15], v243 offset:512
        ds_load_b128 v[16:19], v243 offset:1024
        ds_load_b128 v[20:23], v243 offset:1536
        ds_load_b128 v[24:27], v243 offset:2048
        ds_load_b128 v[28:31], v243 offset:2560
        ds_load_b128 v[32:35], v243 offset:3072
        ds_load_b128 v[36:39], v243 offset:3584
        ds_load_b128 v[40:43], v243 offset:4096
        ds_load_b128 v[44:47], v243 offset:4608
        ds_load_b128 v[48:51], v243 offset:5120
        ds_load_b128 v[52:55], v243 offset:5632
        ds_load_b128 v[56:59], v243 offset:6144
        ds_load_b128 v[60:63], v243 offset:6656
        ds_load_b128 v[64:67], v243 offset:7168
        ds_load_b128 v[68:71], v243 offset:7680
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v202, v247
        v_cmp_neq_f32_e64 s34, 0, v203
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v203, v200
        v_fmac_f32 v72, v8, v200
        v_fmac_f32 v73, v9, v200
        v_fmac_f32 v74, v10, v200
        v_fmac_f32 v75, v11, v200
        v_fmac_f32 v76, v12, v200
        v_fmac_f32 v77, v13, v200
        v_fmac_f32 v78, v14, v200
        v_fmac_f32 v79, v15, v200
        v_fmac_f32 v80, v16, v200
        v_fmac_f32 v81, v17, v200
        v_fmac_f32 v82, v18, v200
        v_fmac_f32 v83, v19, v200
        v_fmac_f32 v84, v20, v200
        v_fmac_f32 v85, v21, v200
        v_fmac_f32 v86, v22, v200
        v_fmac_f32 v87, v23, v200
        v_fmac_f32 v88, v24, v200
        v_fmac_f32 v89, v25, v200
        v_fmac_f32 v90, v26, v200
        v_fmac_f32 v91, v27, v200
        v_fmac_f32 v92, v28, v200
        v_fmac_f32 v93, v29, v200
        v_fmac_f32 v94, v30, v200
        v_fmac_f32 v95, v31, v200
        v_fmac_f32 v96, v32, v200
        v_fmac_f32 v97, v33, v200
        v_fmac_f32 v98, v34, v200
        v_fmac_f32 v99, v35, v200
        v_fmac_f32 v100, v36, v200
        v_fmac_f32 v101, v37, v200
        v_fmac_f32 v102, v38, v200
        v_fmac_f32 v103, v39, v200
        v_fmac_f32 v104, v40, v200
        v_fmac_f32 v105, v41, v200
        v_fmac_f32 v106, v42, v200
        v_fmac_f32 v107, v43, v200
        v_fmac_f32 v108, v44, v200
        v_fmac_f32 v109, v45, v200
        v_fmac_f32 v110, v46, v200
        v_fmac_f32 v111, v47, v200
        v_fmac_f32 v112, v48, v200
        v_fmac_f32 v113, v49, v200
        v_fmac_f32 v114, v50, v200
        v_fmac_f32 v115, v51, v200
        v_fmac_f32 v116, v52, v200
        v_fmac_f32 v117, v53, v200
        v_fmac_f32 v118, v54, v200
        v_fmac_f32 v119, v55, v200
        v_fmac_f32 v120, v56, v200
        v_fmac_f32 v121, v57, v200
        v_fmac_f32 v122, v58, v200
        v_fmac_f32 v123, v59, v200
        v_fmac_f32 v124, v60, v200
        v_fmac_f32 v125, v61, v200
        v_fmac_f32 v126, v62, v200
        v_fmac_f32 v127, v63, v200
        v_fmac_f32 v128, v64, v200
        v_fmac_f32 v129, v65, v200
        v_fmac_f32 v130, v66, v200
        v_fmac_f32 v131, v67, v200
        v_fmac_f32 v132, v68, v200
        v_fmac_f32 v133, v69, v200
        v_fmac_f32 v134, v70, v200
        v_fmac_f32 v135, v71, v200
        s_mov_b32 exec_lo, s35
        ds_load_b128 v[8:11], v243 offset:8192
        ds_load_b128 v[12:15], v243 offset:8704
        ds_load_b128 v[16:19], v243 offset:9216
        ds_load_b128 v[20:23], v243 offset:9728
        ds_load_b128 v[24:27], v243 offset:10240
        ds_load_b128 v[28:31], v243 offset:10752
        ds_load_b128 v[32:35], v243 offset:11264
        ds_load_b128 v[36:39], v243 offset:11776
        ds_load_b128 v[40:43], v243 offset:12288
        ds_load_b128 v[44:47], v243 offset:12800
        ds_load_b128 v[48:51], v243 offset:13312
        ds_load_b128 v[52:55], v243 offset:13824
        ds_load_b128 v[56:59], v243 offset:14336
        ds_load_b128 v[60:63], v243 offset:14848
        ds_load_b128 v[64:67], v243 offset:15360
        ds_load_b128 v[68:71], v243 offset:15872
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v202, v247
        v_cmp_neq_f32_e64 s34, 0, v203
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v200
        v_fmac_f32 v137, v9, v200
        v_fmac_f32 v138, v10, v200
        v_fmac_f32 v139, v11, v200
        v_fmac_f32 v140, v12, v200
        v_fmac_f32 v141, v13, v200
        v_fmac_f32 v142, v14, v200
        v_fmac_f32 v143, v15, v200
        v_fmac_f32 v144, v16, v200
        v_fmac_f32 v145, v17, v200
        v_fmac_f32 v146, v18, v200
        v_fmac_f32 v147, v19, v200
        v_fmac_f32 v148, v20, v200
        v_fmac_f32 v149, v21, v200
        v_fmac_f32 v150, v22, v200
        v_fmac_f32 v151, v23, v200
        v_fmac_f32 v152, v24, v200
        v_fmac_f32 v153, v25, v200
        v_fmac_f32 v154, v26, v200
        v_fmac_f32 v155, v27, v200
        v_fmac_f32 v156, v28, v200
        v_fmac_f32 v157, v29, v200
        v_fmac_f32 v158, v30, v200
        v_fmac_f32 v159, v31, v200
        v_fmac_f32 v160, v32, v200
        v_fmac_f32 v161, v33, v200
        v_fmac_f32 v162, v34, v200
        v_fmac_f32 v163, v35, v200
        v_fmac_f32 v164, v36, v200
        v_fmac_f32 v165, v37, v200
        v_fmac_f32 v166, v38, v200
        v_fmac_f32 v167, v39, v200
        v_fmac_f32 v168, v40, v200
        v_fmac_f32 v169, v41, v200
        v_fmac_f32 v170, v42, v200
        v_fmac_f32 v171, v43, v200
        v_fmac_f32 v172, v44, v200
        v_fmac_f32 v173, v45, v200
        v_fmac_f32 v174, v46, v200
        v_fmac_f32 v175, v47, v200
        v_fmac_f32 v176, v48, v200
        v_fmac_f32 v177, v49, v200
        v_fmac_f32 v178, v50, v200
        v_fmac_f32 v179, v51, v200
        v_fmac_f32 v180, v52, v200
        v_fmac_f32 v181, v53, v200
        v_fmac_f32 v182, v54, v200
        v_fmac_f32 v183, v55, v200
        v_fmac_f32 v184, v56, v200
        v_fmac_f32 v185, v57, v200
        v_fmac_f32 v186, v58, v200
        v_fmac_f32 v187, v59, v200
        v_fmac_f32 v188, v60, v200
        v_fmac_f32 v189, v61, v200
        v_fmac_f32 v190, v62, v200
        v_fmac_f32 v191, v63, v200
        v_fmac_f32 v192, v64, v200
        v_fmac_f32 v193, v65, v200
        v_fmac_f32 v194, v66, v200
        v_fmac_f32 v195, v67, v200
        v_fmac_f32 v196, v68, v200
        v_fmac_f32 v197, v69, v200
        v_fmac_f32 v198, v70, v200
        v_fmac_f32 v199, v71, v200
        s_mov_b32 exec_lo, s35
        s_barrier_signal -1
        s_barrier_wait -1
        // pair 2's sums, published
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[202:203], v242 offset:1024
        s_wait_dscnt 0x0
        v_sub_f32 v200, v202, v201
        v_mul_f32 v200, 0x3fb8aa3b, v200
        v_exp_f32 v200, v200
        s_nop 1
        ds_load_b128 v[8:11], v243 offset:0
        ds_load_b128 v[12:15], v243 offset:512
        ds_load_b128 v[16:19], v243 offset:1024
        ds_load_b128 v[20:23], v243 offset:1536
        ds_load_b128 v[24:27], v243 offset:2048
        ds_load_b128 v[28:31], v243 offset:2560
        ds_load_b128 v[32:35], v243 offset:3072
        ds_load_b128 v[36:39], v243 offset:3584
        ds_load_b128 v[40:43], v243 offset:4096
        ds_load_b128 v[44:47], v243 offset:4608
        ds_load_b128 v[48:51], v243 offset:5120
        ds_load_b128 v[52:55], v243 offset:5632
        ds_load_b128 v[56:59], v243 offset:6144
        ds_load_b128 v[60:63], v243 offset:6656
        ds_load_b128 v[64:67], v243 offset:7168
        ds_load_b128 v[68:71], v243 offset:7680
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v202, v247
        v_cmp_neq_f32_e64 s34, 0, v203
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v203, v200
        v_fmac_f32 v72, v8, v200
        v_fmac_f32 v73, v9, v200
        v_fmac_f32 v74, v10, v200
        v_fmac_f32 v75, v11, v200
        v_fmac_f32 v76, v12, v200
        v_fmac_f32 v77, v13, v200
        v_fmac_f32 v78, v14, v200
        v_fmac_f32 v79, v15, v200
        v_fmac_f32 v80, v16, v200
        v_fmac_f32 v81, v17, v200
        v_fmac_f32 v82, v18, v200
        v_fmac_f32 v83, v19, v200
        v_fmac_f32 v84, v20, v200
        v_fmac_f32 v85, v21, v200
        v_fmac_f32 v86, v22, v200
        v_fmac_f32 v87, v23, v200
        v_fmac_f32 v88, v24, v200
        v_fmac_f32 v89, v25, v200
        v_fmac_f32 v90, v26, v200
        v_fmac_f32 v91, v27, v200
        v_fmac_f32 v92, v28, v200
        v_fmac_f32 v93, v29, v200
        v_fmac_f32 v94, v30, v200
        v_fmac_f32 v95, v31, v200
        v_fmac_f32 v96, v32, v200
        v_fmac_f32 v97, v33, v200
        v_fmac_f32 v98, v34, v200
        v_fmac_f32 v99, v35, v200
        v_fmac_f32 v100, v36, v200
        v_fmac_f32 v101, v37, v200
        v_fmac_f32 v102, v38, v200
        v_fmac_f32 v103, v39, v200
        v_fmac_f32 v104, v40, v200
        v_fmac_f32 v105, v41, v200
        v_fmac_f32 v106, v42, v200
        v_fmac_f32 v107, v43, v200
        v_fmac_f32 v108, v44, v200
        v_fmac_f32 v109, v45, v200
        v_fmac_f32 v110, v46, v200
        v_fmac_f32 v111, v47, v200
        v_fmac_f32 v112, v48, v200
        v_fmac_f32 v113, v49, v200
        v_fmac_f32 v114, v50, v200
        v_fmac_f32 v115, v51, v200
        v_fmac_f32 v116, v52, v200
        v_fmac_f32 v117, v53, v200
        v_fmac_f32 v118, v54, v200
        v_fmac_f32 v119, v55, v200
        v_fmac_f32 v120, v56, v200
        v_fmac_f32 v121, v57, v200
        v_fmac_f32 v122, v58, v200
        v_fmac_f32 v123, v59, v200
        v_fmac_f32 v124, v60, v200
        v_fmac_f32 v125, v61, v200
        v_fmac_f32 v126, v62, v200
        v_fmac_f32 v127, v63, v200
        v_fmac_f32 v128, v64, v200
        v_fmac_f32 v129, v65, v200
        v_fmac_f32 v130, v66, v200
        v_fmac_f32 v131, v67, v200
        v_fmac_f32 v132, v68, v200
        v_fmac_f32 v133, v69, v200
        v_fmac_f32 v134, v70, v200
        v_fmac_f32 v135, v71, v200
        s_mov_b32 exec_lo, s35
        ds_load_b128 v[8:11], v243 offset:8192
        ds_load_b128 v[12:15], v243 offset:8704
        ds_load_b128 v[16:19], v243 offset:9216
        ds_load_b128 v[20:23], v243 offset:9728
        ds_load_b128 v[24:27], v243 offset:10240
        ds_load_b128 v[28:31], v243 offset:10752
        ds_load_b128 v[32:35], v243 offset:11264
        ds_load_b128 v[36:39], v243 offset:11776
        ds_load_b128 v[40:43], v243 offset:12288
        ds_load_b128 v[44:47], v243 offset:12800
        ds_load_b128 v[48:51], v243 offset:13312
        ds_load_b128 v[52:55], v243 offset:13824
        ds_load_b128 v[56:59], v243 offset:14336
        ds_load_b128 v[60:63], v243 offset:14848
        ds_load_b128 v[64:67], v243 offset:15360
        ds_load_b128 v[68:71], v243 offset:15872
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v202, v247
        v_cmp_neq_f32_e64 s34, 0, v203
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v200
        v_fmac_f32 v137, v9, v200
        v_fmac_f32 v138, v10, v200
        v_fmac_f32 v139, v11, v200
        v_fmac_f32 v140, v12, v200
        v_fmac_f32 v141, v13, v200
        v_fmac_f32 v142, v14, v200
        v_fmac_f32 v143, v15, v200
        v_fmac_f32 v144, v16, v200
        v_fmac_f32 v145, v17, v200
        v_fmac_f32 v146, v18, v200
        v_fmac_f32 v147, v19, v200
        v_fmac_f32 v148, v20, v200
        v_fmac_f32 v149, v21, v200
        v_fmac_f32 v150, v22, v200
        v_fmac_f32 v151, v23, v200
        v_fmac_f32 v152, v24, v200
        v_fmac_f32 v153, v25, v200
        v_fmac_f32 v154, v26, v200
        v_fmac_f32 v155, v27, v200
        v_fmac_f32 v156, v28, v200
        v_fmac_f32 v157, v29, v200
        v_fmac_f32 v158, v30, v200
        v_fmac_f32 v159, v31, v200
        v_fmac_f32 v160, v32, v200
        v_fmac_f32 v161, v33, v200
        v_fmac_f32 v162, v34, v200
        v_fmac_f32 v163, v35, v200
        v_fmac_f32 v164, v36, v200
        v_fmac_f32 v165, v37, v200
        v_fmac_f32 v166, v38, v200
        v_fmac_f32 v167, v39, v200
        v_fmac_f32 v168, v40, v200
        v_fmac_f32 v169, v41, v200
        v_fmac_f32 v170, v42, v200
        v_fmac_f32 v171, v43, v200
        v_fmac_f32 v172, v44, v200
        v_fmac_f32 v173, v45, v200
        v_fmac_f32 v174, v46, v200
        v_fmac_f32 v175, v47, v200
        v_fmac_f32 v176, v48, v200
        v_fmac_f32 v177, v49, v200
        v_fmac_f32 v178, v50, v200
        v_fmac_f32 v179, v51, v200
        v_fmac_f32 v180, v52, v200
        v_fmac_f32 v181, v53, v200
        v_fmac_f32 v182, v54, v200
        v_fmac_f32 v183, v55, v200
        v_fmac_f32 v184, v56, v200
        v_fmac_f32 v185, v57, v200
        v_fmac_f32 v186, v58, v200
        v_fmac_f32 v187, v59, v200
        v_fmac_f32 v188, v60, v200
        v_fmac_f32 v189, v61, v200
        v_fmac_f32 v190, v62, v200
        v_fmac_f32 v191, v63, v200
        v_fmac_f32 v192, v64, v200
        v_fmac_f32 v193, v65, v200
        v_fmac_f32 v194, v66, v200
        v_fmac_f32 v195, v67, v200
        v_fmac_f32 v196, v68, v200
        v_fmac_f32 v197, v69, v200
        v_fmac_f32 v198, v70, v200
        v_fmac_f32 v199, v71, v200
        s_mov_b32 exec_lo, s35
        s_barrier_signal -1
        s_barrier_wait -1
        // pair 3's sums, published
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[202:203], v242 offset:1536
        s_wait_dscnt 0x0
        v_sub_f32 v200, v202, v201
        v_mul_f32 v200, 0x3fb8aa3b, v200
        v_exp_f32 v200, v200
        s_nop 1
        ds_load_b128 v[8:11], v243 offset:0
        ds_load_b128 v[12:15], v243 offset:512
        ds_load_b128 v[16:19], v243 offset:1024
        ds_load_b128 v[20:23], v243 offset:1536
        ds_load_b128 v[24:27], v243 offset:2048
        ds_load_b128 v[28:31], v243 offset:2560
        ds_load_b128 v[32:35], v243 offset:3072
        ds_load_b128 v[36:39], v243 offset:3584
        ds_load_b128 v[40:43], v243 offset:4096
        ds_load_b128 v[44:47], v243 offset:4608
        ds_load_b128 v[48:51], v243 offset:5120
        ds_load_b128 v[52:55], v243 offset:5632
        ds_load_b128 v[56:59], v243 offset:6144
        ds_load_b128 v[60:63], v243 offset:6656
        ds_load_b128 v[64:67], v243 offset:7168
        ds_load_b128 v[68:71], v243 offset:7680
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v202, v247
        v_cmp_neq_f32_e64 s34, 0, v203
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v203, v200
        v_fmac_f32 v72, v8, v200
        v_fmac_f32 v73, v9, v200
        v_fmac_f32 v74, v10, v200
        v_fmac_f32 v75, v11, v200
        v_fmac_f32 v76, v12, v200
        v_fmac_f32 v77, v13, v200
        v_fmac_f32 v78, v14, v200
        v_fmac_f32 v79, v15, v200
        v_fmac_f32 v80, v16, v200
        v_fmac_f32 v81, v17, v200
        v_fmac_f32 v82, v18, v200
        v_fmac_f32 v83, v19, v200
        v_fmac_f32 v84, v20, v200
        v_fmac_f32 v85, v21, v200
        v_fmac_f32 v86, v22, v200
        v_fmac_f32 v87, v23, v200
        v_fmac_f32 v88, v24, v200
        v_fmac_f32 v89, v25, v200
        v_fmac_f32 v90, v26, v200
        v_fmac_f32 v91, v27, v200
        v_fmac_f32 v92, v28, v200
        v_fmac_f32 v93, v29, v200
        v_fmac_f32 v94, v30, v200
        v_fmac_f32 v95, v31, v200
        v_fmac_f32 v96, v32, v200
        v_fmac_f32 v97, v33, v200
        v_fmac_f32 v98, v34, v200
        v_fmac_f32 v99, v35, v200
        v_fmac_f32 v100, v36, v200
        v_fmac_f32 v101, v37, v200
        v_fmac_f32 v102, v38, v200
        v_fmac_f32 v103, v39, v200
        v_fmac_f32 v104, v40, v200
        v_fmac_f32 v105, v41, v200
        v_fmac_f32 v106, v42, v200
        v_fmac_f32 v107, v43, v200
        v_fmac_f32 v108, v44, v200
        v_fmac_f32 v109, v45, v200
        v_fmac_f32 v110, v46, v200
        v_fmac_f32 v111, v47, v200
        v_fmac_f32 v112, v48, v200
        v_fmac_f32 v113, v49, v200
        v_fmac_f32 v114, v50, v200
        v_fmac_f32 v115, v51, v200
        v_fmac_f32 v116, v52, v200
        v_fmac_f32 v117, v53, v200
        v_fmac_f32 v118, v54, v200
        v_fmac_f32 v119, v55, v200
        v_fmac_f32 v120, v56, v200
        v_fmac_f32 v121, v57, v200
        v_fmac_f32 v122, v58, v200
        v_fmac_f32 v123, v59, v200
        v_fmac_f32 v124, v60, v200
        v_fmac_f32 v125, v61, v200
        v_fmac_f32 v126, v62, v200
        v_fmac_f32 v127, v63, v200
        v_fmac_f32 v128, v64, v200
        v_fmac_f32 v129, v65, v200
        v_fmac_f32 v130, v66, v200
        v_fmac_f32 v131, v67, v200
        v_fmac_f32 v132, v68, v200
        v_fmac_f32 v133, v69, v200
        v_fmac_f32 v134, v70, v200
        v_fmac_f32 v135, v71, v200
        s_mov_b32 exec_lo, s35
        ds_load_b128 v[8:11], v243 offset:8192
        ds_load_b128 v[12:15], v243 offset:8704
        ds_load_b128 v[16:19], v243 offset:9216
        ds_load_b128 v[20:23], v243 offset:9728
        ds_load_b128 v[24:27], v243 offset:10240
        ds_load_b128 v[28:31], v243 offset:10752
        ds_load_b128 v[32:35], v243 offset:11264
        ds_load_b128 v[36:39], v243 offset:11776
        ds_load_b128 v[40:43], v243 offset:12288
        ds_load_b128 v[44:47], v243 offset:12800
        ds_load_b128 v[48:51], v243 offset:13312
        ds_load_b128 v[52:55], v243 offset:13824
        ds_load_b128 v[56:59], v243 offset:14336
        ds_load_b128 v[60:63], v243 offset:14848
        ds_load_b128 v[64:67], v243 offset:15360
        ds_load_b128 v[68:71], v243 offset:15872
        s_wait_dscnt 0x0
        // a row this pair saw no key of is left out
        v_cmp_ne_u32_e32 vcc_lo, v202, v247
        v_cmp_neq_f32_e64 s34, 0, v203
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v200
        v_fmac_f32 v137, v9, v200
        v_fmac_f32 v138, v10, v200
        v_fmac_f32 v139, v11, v200
        v_fmac_f32 v140, v12, v200
        v_fmac_f32 v141, v13, v200
        v_fmac_f32 v142, v14, v200
        v_fmac_f32 v143, v15, v200
        v_fmac_f32 v144, v16, v200
        v_fmac_f32 v145, v17, v200
        v_fmac_f32 v146, v18, v200
        v_fmac_f32 v147, v19, v200
        v_fmac_f32 v148, v20, v200
        v_fmac_f32 v149, v21, v200
        v_fmac_f32 v150, v22, v200
        v_fmac_f32 v151, v23, v200
        v_fmac_f32 v152, v24, v200
        v_fmac_f32 v153, v25, v200
        v_fmac_f32 v154, v26, v200
        v_fmac_f32 v155, v27, v200
        v_fmac_f32 v156, v28, v200
        v_fmac_f32 v157, v29, v200
        v_fmac_f32 v158, v30, v200
        v_fmac_f32 v159, v31, v200
        v_fmac_f32 v160, v32, v200
        v_fmac_f32 v161, v33, v200
        v_fmac_f32 v162, v34, v200
        v_fmac_f32 v163, v35, v200
        v_fmac_f32 v164, v36, v200
        v_fmac_f32 v165, v37, v200
        v_fmac_f32 v166, v38, v200
        v_fmac_f32 v167, v39, v200
        v_fmac_f32 v168, v40, v200
        v_fmac_f32 v169, v41, v200
        v_fmac_f32 v170, v42, v200
        v_fmac_f32 v171, v43, v200
        v_fmac_f32 v172, v44, v200
        v_fmac_f32 v173, v45, v200
        v_fmac_f32 v174, v46, v200
        v_fmac_f32 v175, v47, v200
        v_fmac_f32 v176, v48, v200
        v_fmac_f32 v177, v49, v200
        v_fmac_f32 v178, v50, v200
        v_fmac_f32 v179, v51, v200
        v_fmac_f32 v180, v52, v200
        v_fmac_f32 v181, v53, v200
        v_fmac_f32 v182, v54, v200
        v_fmac_f32 v183, v55, v200
        v_fmac_f32 v184, v56, v200
        v_fmac_f32 v185, v57, v200
        v_fmac_f32 v186, v58, v200
        v_fmac_f32 v187, v59, v200
        v_fmac_f32 v188, v60, v200
        v_fmac_f32 v189, v61, v200
        v_fmac_f32 v190, v62, v200
        v_fmac_f32 v191, v63, v200
        v_fmac_f32 v192, v64, v200
        v_fmac_f32 v193, v65, v200
        v_fmac_f32 v194, v66, v200
        v_fmac_f32 v195, v67, v200
        v_fmac_f32 v196, v68, v200
        v_fmac_f32 v197, v69, v200
        v_fmac_f32 v198, v70, v200
        v_fmac_f32 v199, v71, v200
        s_mov_b32 exec_lo, s35
        s_barrier_signal -1
        s_barrier_wait -1
        s_branch .Lfolded
.Lgive:
        s_cmp_lg_u32 s48, 1
        s_cbranch_scc1 .Lgiven1
        ds_store_b128 v243, v[72:75] offset:0
        ds_store_b128 v243, v[76:79] offset:512
        ds_store_b128 v243, v[80:83] offset:1024
        ds_store_b128 v243, v[84:87] offset:1536
        ds_store_b128 v243, v[88:91] offset:2048
        ds_store_b128 v243, v[92:95] offset:2560
        ds_store_b128 v243, v[96:99] offset:3072
        ds_store_b128 v243, v[100:103] offset:3584
        ds_store_b128 v243, v[104:107] offset:4096
        ds_store_b128 v243, v[108:111] offset:4608
        ds_store_b128 v243, v[112:115] offset:5120
        ds_store_b128 v243, v[116:119] offset:5632
        ds_store_b128 v243, v[120:123] offset:6144
        ds_store_b128 v243, v[124:127] offset:6656
        ds_store_b128 v243, v[128:131] offset:7168
        ds_store_b128 v243, v[132:135] offset:7680
        ds_store_b128 v243, v[136:139] offset:8192
        ds_store_b128 v243, v[140:143] offset:8704
        ds_store_b128 v243, v[144:147] offset:9216
        ds_store_b128 v243, v[148:151] offset:9728
        ds_store_b128 v243, v[152:155] offset:10240
        ds_store_b128 v243, v[156:159] offset:10752
        ds_store_b128 v243, v[160:163] offset:11264
        ds_store_b128 v243, v[164:167] offset:11776
        ds_store_b128 v243, v[168:171] offset:12288
        ds_store_b128 v243, v[172:175] offset:12800
        ds_store_b128 v243, v[176:179] offset:13312
        ds_store_b128 v243, v[180:183] offset:13824
        ds_store_b128 v243, v[184:187] offset:14336
        ds_store_b128 v243, v[188:191] offset:14848
        ds_store_b128 v243, v[192:195] offset:15360
        ds_store_b128 v243, v[196:199] offset:15872
        s_wait_dscnt 0x0
.Lgiven1:
        s_barrier_signal -1
        s_barrier_wait -1
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lg_u32 s48, 2
        s_cbranch_scc1 .Lgiven2
        ds_store_b128 v243, v[72:75] offset:0
        ds_store_b128 v243, v[76:79] offset:512
        ds_store_b128 v243, v[80:83] offset:1024
        ds_store_b128 v243, v[84:87] offset:1536
        ds_store_b128 v243, v[88:91] offset:2048
        ds_store_b128 v243, v[92:95] offset:2560
        ds_store_b128 v243, v[96:99] offset:3072
        ds_store_b128 v243, v[100:103] offset:3584
        ds_store_b128 v243, v[104:107] offset:4096
        ds_store_b128 v243, v[108:111] offset:4608
        ds_store_b128 v243, v[112:115] offset:5120
        ds_store_b128 v243, v[116:119] offset:5632
        ds_store_b128 v243, v[120:123] offset:6144
        ds_store_b128 v243, v[124:127] offset:6656
        ds_store_b128 v243, v[128:131] offset:7168
        ds_store_b128 v243, v[132:135] offset:7680
        ds_store_b128 v243, v[136:139] offset:8192
        ds_store_b128 v243, v[140:143] offset:8704
        ds_store_b128 v243, v[144:147] offset:9216
        ds_store_b128 v243, v[148:151] offset:9728
        ds_store_b128 v243, v[152:155] offset:10240
        ds_store_b128 v243, v[156:159] offset:10752
        ds_store_b128 v243, v[160:163] offset:11264
        ds_store_b128 v243, v[164:167] offset:11776
        ds_store_b128 v243, v[168:171] offset:12288
        ds_store_b128 v243, v[172:175] offset:12800
        ds_store_b128 v243, v[176:179] offset:13312
        ds_store_b128 v243, v[180:183] offset:13824
        ds_store_b128 v243, v[184:187] offset:14336
        ds_store_b128 v243, v[188:191] offset:14848
        ds_store_b128 v243, v[192:195] offset:15360
        ds_store_b128 v243, v[196:199] offset:15872
        s_wait_dscnt 0x0
.Lgiven2:
        s_barrier_signal -1
        s_barrier_wait -1
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lg_u32 s48, 3
        s_cbranch_scc1 .Lgiven3
        ds_store_b128 v243, v[72:75] offset:0
        ds_store_b128 v243, v[76:79] offset:512
        ds_store_b128 v243, v[80:83] offset:1024
        ds_store_b128 v243, v[84:87] offset:1536
        ds_store_b128 v243, v[88:91] offset:2048
        ds_store_b128 v243, v[92:95] offset:2560
        ds_store_b128 v243, v[96:99] offset:3072
        ds_store_b128 v243, v[100:103] offset:3584
        ds_store_b128 v243, v[104:107] offset:4096
        ds_store_b128 v243, v[108:111] offset:4608
        ds_store_b128 v243, v[112:115] offset:5120
        ds_store_b128 v243, v[116:119] offset:5632
        ds_store_b128 v243, v[120:123] offset:6144
        ds_store_b128 v243, v[124:127] offset:6656
        ds_store_b128 v243, v[128:131] offset:7168
        ds_store_b128 v243, v[132:135] offset:7680
        ds_store_b128 v243, v[136:139] offset:8192
        ds_store_b128 v243, v[140:143] offset:8704
        ds_store_b128 v243, v[144:147] offset:9216
        ds_store_b128 v243, v[148:151] offset:9728
        ds_store_b128 v243, v[152:155] offset:10240
        ds_store_b128 v243, v[156:159] offset:10752
        ds_store_b128 v243, v[160:163] offset:11264
        ds_store_b128 v243, v[164:167] offset:11776
        ds_store_b128 v243, v[168:171] offset:12288
        ds_store_b128 v243, v[172:175] offset:12800
        ds_store_b128 v243, v[176:179] offset:13312
        ds_store_b128 v243, v[180:183] offset:13824
        ds_store_b128 v243, v[184:187] offset:14336
        ds_store_b128 v243, v[188:191] offset:14848
        ds_store_b128 v243, v[192:195] offset:15360
        ds_store_b128 v243, v[196:199] offset:15872
        s_wait_dscnt 0x0
.Lgiven3:
        s_barrier_signal -1
        s_barrier_wait -1
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfolded:
        // the workgroup's fold scaled its sums to the largest maximum of its units, which it left in the
        // top register and not in the maximum's: that is the maximum it publishes
        v_mov_b32 v240, v201
        // **the spread walk's fold**: s66 the seat's first wave row, the lane's wave row (its seat's
        // last where the lane's row is past the seat's tokens)
        s_load_dword s66, s[0:1], 0x3c
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_lshrrev_b32 v248, 4, v2
        v_add_u32 v248, s21, v248
        s_sub_u32 s73, s16, 1
        v_min_u32 v249, s73, v248
        v_add_u32 v249, s66, v249
        // the lane's sums at its wave row: the output's place in the row-major slot
        v_mul_u32_u24 v242, 8192, v249
        v_add_u32 v242, s23, v242
        v_and_b32 v243, 15, v2
        v_mad_u32_u24 v242, v243, 512, v242
        v_lshlrev_b32 v243, 3, v3
        v_add_u32 v242, v243, v242
        v_lshlrev_b32 v242, 2, v242
        // the row's maximum and total: ((wave row · heads + head) · 2 + half) · 8
        v_mul_u32_u24 v243, 32, v249
        s_lshl_b32 s77, s20, 1
        s_add_u32 s77, s77, s45
        v_add_u32 v243, s77, v243
        v_and_b32 v202, 15, v2
        v_mad_u32_u24 v243, v202, 2, v243
        v_lshlrev_b32 v243, 3, v243
        v_add_u32 v243, 32768, v243
        // the tile's counter: ((tile's first wave row · heads + head) · 2 + half) · 4
        s_add_u32 s79, s66, s21
        s_mul_i32 s79, s79, 32
        s_add_u32 s79, s79, s77
        s_lshl_b32 s79, s79, 2
        v_mov_b32 v249, s79
        // **a unit of the deep walk holds a range of the tile** (s84 the units that do): every workgroup that holds
        // one publishes its fold, and the last of them folds them all (below)
        s_add_u32 s88, s25, 7
        s_lshr_b32 s88, s88, 3
        s_min_u32 s84, s88, 8
        s_sub_i32 s87, s88, 8
        s_max_i32 s87, s87, 8
        s_min_u32 s87, s87, 32
        s_cmp_gt_u32 s88, 8
        s_cselect_b32 s84, s87, s84
        s_cmp_gt_u32 s84, 8
        s_cbranch_scc1 .Lspread_deep
        // **arrival first**: the first of the two workgroups publishes, the second folds
        v_mov_b32 v202, 1
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s80, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v203, v249, v202, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s80
        v_readfirstlane_b32 s81, v203
        s_cmp_lg_u32 s81, 0
        s_cbranch_scc1 .Lspread_second
        // the first: its sums at its wave rows of its workgroup's slot, by the lanes of the seat's rows,
        // the maximum and total once a row
        s_mul_i32 s75, s68, 8388608
        s_add_u32 s75, s75, 557056
        s_mul_i32 s76, s68, 65536
        s_mov_b32 s78, exec_lo
        v_cmp_gt_u32_e32 vcc_lo, s16, v248
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_add_u32 v248, s75, v242
        global_store_dwordx4 v248, v[72:75], s[70:71] offset:0 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[76:79], s[70:71] offset:16 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[80:83], s[70:71] offset:64 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[84:87], s[70:71] offset:80 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[88:91], s[70:71] offset:128 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[92:95], s[70:71] offset:144 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[96:99], s[70:71] offset:192 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[100:103], s[70:71] offset:208 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[104:107], s[70:71] offset:256 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[108:111], s[70:71] offset:272 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[112:115], s[70:71] offset:320 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[116:119], s[70:71] offset:336 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[120:123], s[70:71] offset:384 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[124:127], s[70:71] offset:400 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[128:131], s[70:71] offset:448 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[132:135], s[70:71] offset:464 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[136:139], s[70:71] offset:512 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[140:143], s[70:71] offset:528 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[144:147], s[70:71] offset:576 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[148:151], s[70:71] offset:592 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[152:155], s[70:71] offset:640 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[156:159], s[70:71] offset:656 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[160:163], s[70:71] offset:704 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[164:167], s[70:71] offset:720 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[168:171], s[70:71] offset:768 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[172:175], s[70:71] offset:784 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[176:179], s[70:71] offset:832 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[180:183], s[70:71] offset:848 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[184:187], s[70:71] offset:896 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[188:191], s[70:71] offset:912 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[192:195], s[70:71] offset:960 scope:SCOPE_DEV
        global_store_dwordx4 v248, v[196:199], s[70:71] offset:976 scope:SCOPE_DEV
        v_cmp_eq_u32_e32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_wait_alu 0xfffe
        v_add_u32 v248, s76, v243
        global_store_dwordx2 v248, v[240:241], s[70:71] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s78
        // published before announced: a release at device scope, then the counter's second step
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v249, v202, s[70:71] scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_endpgm
.Lspread_second:
        // the second: it waits for the first's announcement (three arrivals' worth: the first's, its own,
        // the first's publication); the first has arrived, so it is running and gets there
        s_cmp_eq_u32 s81, 2
        s_cbranch_scc1 .Lspread_published
        v_mov_b32 v202, 0
.Lspread_wait:
        s_sleep 1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v203, v249, v202, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s80
        v_readfirstlane_b32 s81, v203
        s_cmp_lg_u32 s81, 3
        s_cbranch_scc1 .Lspread_wait
.Lspread_published:
        // an acquire at device scope: what the first published, not a cached copy; the counter back to
        // zero for the next dispatch, both workgroups have passed it
        global_inv scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mov_b32 v202, 0
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v249, v202, s[70:71] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s80
        // the other workgroup's slot: s75 its sums, s76 its maxima and totals
        s_sub_u32 s74, 1, s68
        s_mul_i32 s75, s74, 8388608
        s_add_u32 s75, s75, 557056
        s_mul_i32 s76, s74, 65536
        v_add_u32 v248, s75, v242
        s_wait_alu 0xfffe
        v_add_u32 v243, s76, v243
        global_load_dwordx2 v[208:209], v243, s[70:71] scope:SCOPE_DEV
        global_load_dwordx4 v[8:11], v248, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v248, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v248, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v248, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v248, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v248, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v248, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v248, s[70:71] offset:208 scope:SCOPE_DEV
        global_load_dwordx4 v[40:43], v248, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[44:47], v248, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[48:51], v248, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[52:55], v248, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[56:59], v248, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[60:63], v248, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[64:67], v248, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[68:71], v248, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x10
        s_cmp_lg_u32 s68, 0
        s_cbranch_scc1 .Lspread_own1
        // this workgroup is workgroup 0
        v_mov_b32 v201, 0xff800000
        v_max_f32 v201, v201, v240
        v_max_f32 v201, v201, v208
        v_sub_f32 v210, v240, v201
        v_mul_f32 v210, 0x3fb8aa3b, v210
        v_exp_f32 v210, v210
        v_sub_f32 v211, v208, v201
        v_mul_f32 v211, 0x3fb8aa3b, v211
        v_exp_f32 v211, v211
        s_nop 1
        v_mul_f32 v241, v241, v210
        v_fmac_f32 v241, v209, v211
        s_wait_loadcnt 0x8
        v_mul_f32 v72, v72, v210
        v_fmac_f32 v72, v8, v211
        v_mul_f32 v73, v73, v210
        v_fmac_f32 v73, v9, v211
        v_mul_f32 v74, v74, v210
        v_fmac_f32 v74, v10, v211
        v_mul_f32 v75, v75, v210
        v_fmac_f32 v75, v11, v211
        v_mul_f32 v76, v76, v210
        v_fmac_f32 v76, v12, v211
        v_mul_f32 v77, v77, v210
        v_fmac_f32 v77, v13, v211
        v_mul_f32 v78, v78, v210
        v_fmac_f32 v78, v14, v211
        v_mul_f32 v79, v79, v210
        v_fmac_f32 v79, v15, v211
        v_mul_f32 v80, v80, v210
        v_fmac_f32 v80, v16, v211
        v_mul_f32 v81, v81, v210
        v_fmac_f32 v81, v17, v211
        v_mul_f32 v82, v82, v210
        v_fmac_f32 v82, v18, v211
        v_mul_f32 v83, v83, v210
        v_fmac_f32 v83, v19, v211
        v_mul_f32 v84, v84, v210
        v_fmac_f32 v84, v20, v211
        v_mul_f32 v85, v85, v210
        v_fmac_f32 v85, v21, v211
        v_mul_f32 v86, v86, v210
        v_fmac_f32 v86, v22, v211
        v_mul_f32 v87, v87, v210
        v_fmac_f32 v87, v23, v211
        v_mul_f32 v88, v88, v210
        v_fmac_f32 v88, v24, v211
        v_mul_f32 v89, v89, v210
        v_fmac_f32 v89, v25, v211
        v_mul_f32 v90, v90, v210
        v_fmac_f32 v90, v26, v211
        v_mul_f32 v91, v91, v210
        v_fmac_f32 v91, v27, v211
        v_mul_f32 v92, v92, v210
        v_fmac_f32 v92, v28, v211
        v_mul_f32 v93, v93, v210
        v_fmac_f32 v93, v29, v211
        v_mul_f32 v94, v94, v210
        v_fmac_f32 v94, v30, v211
        v_mul_f32 v95, v95, v210
        v_fmac_f32 v95, v31, v211
        v_mul_f32 v96, v96, v210
        v_fmac_f32 v96, v32, v211
        v_mul_f32 v97, v97, v210
        v_fmac_f32 v97, v33, v211
        v_mul_f32 v98, v98, v210
        v_fmac_f32 v98, v34, v211
        v_mul_f32 v99, v99, v210
        v_fmac_f32 v99, v35, v211
        v_mul_f32 v100, v100, v210
        v_fmac_f32 v100, v36, v211
        v_mul_f32 v101, v101, v210
        v_fmac_f32 v101, v37, v211
        v_mul_f32 v102, v102, v210
        v_fmac_f32 v102, v38, v211
        v_mul_f32 v103, v103, v210
        v_fmac_f32 v103, v39, v211
        global_load_dwordx4 v[8:11], v248, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v248, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v248, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v248, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v248, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v248, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v248, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v248, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x8
        v_mul_f32 v104, v104, v210
        v_fmac_f32 v104, v40, v211
        v_mul_f32 v105, v105, v210
        v_fmac_f32 v105, v41, v211
        v_mul_f32 v106, v106, v210
        v_fmac_f32 v106, v42, v211
        v_mul_f32 v107, v107, v210
        v_fmac_f32 v107, v43, v211
        v_mul_f32 v108, v108, v210
        v_fmac_f32 v108, v44, v211
        v_mul_f32 v109, v109, v210
        v_fmac_f32 v109, v45, v211
        v_mul_f32 v110, v110, v210
        v_fmac_f32 v110, v46, v211
        v_mul_f32 v111, v111, v210
        v_fmac_f32 v111, v47, v211
        v_mul_f32 v112, v112, v210
        v_fmac_f32 v112, v48, v211
        v_mul_f32 v113, v113, v210
        v_fmac_f32 v113, v49, v211
        v_mul_f32 v114, v114, v210
        v_fmac_f32 v114, v50, v211
        v_mul_f32 v115, v115, v210
        v_fmac_f32 v115, v51, v211
        v_mul_f32 v116, v116, v210
        v_fmac_f32 v116, v52, v211
        v_mul_f32 v117, v117, v210
        v_fmac_f32 v117, v53, v211
        v_mul_f32 v118, v118, v210
        v_fmac_f32 v118, v54, v211
        v_mul_f32 v119, v119, v210
        v_fmac_f32 v119, v55, v211
        v_mul_f32 v120, v120, v210
        v_fmac_f32 v120, v56, v211
        v_mul_f32 v121, v121, v210
        v_fmac_f32 v121, v57, v211
        v_mul_f32 v122, v122, v210
        v_fmac_f32 v122, v58, v211
        v_mul_f32 v123, v123, v210
        v_fmac_f32 v123, v59, v211
        v_mul_f32 v124, v124, v210
        v_fmac_f32 v124, v60, v211
        v_mul_f32 v125, v125, v210
        v_fmac_f32 v125, v61, v211
        v_mul_f32 v126, v126, v210
        v_fmac_f32 v126, v62, v211
        v_mul_f32 v127, v127, v210
        v_fmac_f32 v127, v63, v211
        v_mul_f32 v128, v128, v210
        v_fmac_f32 v128, v64, v211
        v_mul_f32 v129, v129, v210
        v_fmac_f32 v129, v65, v211
        v_mul_f32 v130, v130, v210
        v_fmac_f32 v130, v66, v211
        v_mul_f32 v131, v131, v210
        v_fmac_f32 v131, v67, v211
        v_mul_f32 v132, v132, v210
        v_fmac_f32 v132, v68, v211
        v_mul_f32 v133, v133, v210
        v_fmac_f32 v133, v69, v211
        v_mul_f32 v134, v134, v210
        v_fmac_f32 v134, v70, v211
        v_mul_f32 v135, v135, v210
        v_fmac_f32 v135, v71, v211
        global_load_dwordx4 v[40:43], v248, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[44:47], v248, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[48:51], v248, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[52:55], v248, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[56:59], v248, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[60:63], v248, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[64:67], v248, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[68:71], v248, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x8
        v_mul_f32 v136, v136, v210
        v_fmac_f32 v136, v8, v211
        v_mul_f32 v137, v137, v210
        v_fmac_f32 v137, v9, v211
        v_mul_f32 v138, v138, v210
        v_fmac_f32 v138, v10, v211
        v_mul_f32 v139, v139, v210
        v_fmac_f32 v139, v11, v211
        v_mul_f32 v140, v140, v210
        v_fmac_f32 v140, v12, v211
        v_mul_f32 v141, v141, v210
        v_fmac_f32 v141, v13, v211
        v_mul_f32 v142, v142, v210
        v_fmac_f32 v142, v14, v211
        v_mul_f32 v143, v143, v210
        v_fmac_f32 v143, v15, v211
        v_mul_f32 v144, v144, v210
        v_fmac_f32 v144, v16, v211
        v_mul_f32 v145, v145, v210
        v_fmac_f32 v145, v17, v211
        v_mul_f32 v146, v146, v210
        v_fmac_f32 v146, v18, v211
        v_mul_f32 v147, v147, v210
        v_fmac_f32 v147, v19, v211
        v_mul_f32 v148, v148, v210
        v_fmac_f32 v148, v20, v211
        v_mul_f32 v149, v149, v210
        v_fmac_f32 v149, v21, v211
        v_mul_f32 v150, v150, v210
        v_fmac_f32 v150, v22, v211
        v_mul_f32 v151, v151, v210
        v_fmac_f32 v151, v23, v211
        v_mul_f32 v152, v152, v210
        v_fmac_f32 v152, v24, v211
        v_mul_f32 v153, v153, v210
        v_fmac_f32 v153, v25, v211
        v_mul_f32 v154, v154, v210
        v_fmac_f32 v154, v26, v211
        v_mul_f32 v155, v155, v210
        v_fmac_f32 v155, v27, v211
        v_mul_f32 v156, v156, v210
        v_fmac_f32 v156, v28, v211
        v_mul_f32 v157, v157, v210
        v_fmac_f32 v157, v29, v211
        v_mul_f32 v158, v158, v210
        v_fmac_f32 v158, v30, v211
        v_mul_f32 v159, v159, v210
        v_fmac_f32 v159, v31, v211
        v_mul_f32 v160, v160, v210
        v_fmac_f32 v160, v32, v211
        v_mul_f32 v161, v161, v210
        v_fmac_f32 v161, v33, v211
        v_mul_f32 v162, v162, v210
        v_fmac_f32 v162, v34, v211
        v_mul_f32 v163, v163, v210
        v_fmac_f32 v163, v35, v211
        v_mul_f32 v164, v164, v210
        v_fmac_f32 v164, v36, v211
        v_mul_f32 v165, v165, v210
        v_fmac_f32 v165, v37, v211
        v_mul_f32 v166, v166, v210
        v_fmac_f32 v166, v38, v211
        v_mul_f32 v167, v167, v210
        v_fmac_f32 v167, v39, v211
        s_wait_loadcnt 0x0
        v_mul_f32 v168, v168, v210
        v_fmac_f32 v168, v40, v211
        v_mul_f32 v169, v169, v210
        v_fmac_f32 v169, v41, v211
        v_mul_f32 v170, v170, v210
        v_fmac_f32 v170, v42, v211
        v_mul_f32 v171, v171, v210
        v_fmac_f32 v171, v43, v211
        v_mul_f32 v172, v172, v210
        v_fmac_f32 v172, v44, v211
        v_mul_f32 v173, v173, v210
        v_fmac_f32 v173, v45, v211
        v_mul_f32 v174, v174, v210
        v_fmac_f32 v174, v46, v211
        v_mul_f32 v175, v175, v210
        v_fmac_f32 v175, v47, v211
        v_mul_f32 v176, v176, v210
        v_fmac_f32 v176, v48, v211
        v_mul_f32 v177, v177, v210
        v_fmac_f32 v177, v49, v211
        v_mul_f32 v178, v178, v210
        v_fmac_f32 v178, v50, v211
        v_mul_f32 v179, v179, v210
        v_fmac_f32 v179, v51, v211
        v_mul_f32 v180, v180, v210
        v_fmac_f32 v180, v52, v211
        v_mul_f32 v181, v181, v210
        v_fmac_f32 v181, v53, v211
        v_mul_f32 v182, v182, v210
        v_fmac_f32 v182, v54, v211
        v_mul_f32 v183, v183, v210
        v_fmac_f32 v183, v55, v211
        v_mul_f32 v184, v184, v210
        v_fmac_f32 v184, v56, v211
        v_mul_f32 v185, v185, v210
        v_fmac_f32 v185, v57, v211
        v_mul_f32 v186, v186, v210
        v_fmac_f32 v186, v58, v211
        v_mul_f32 v187, v187, v210
        v_fmac_f32 v187, v59, v211
        v_mul_f32 v188, v188, v210
        v_fmac_f32 v188, v60, v211
        v_mul_f32 v189, v189, v210
        v_fmac_f32 v189, v61, v211
        v_mul_f32 v190, v190, v210
        v_fmac_f32 v190, v62, v211
        v_mul_f32 v191, v191, v210
        v_fmac_f32 v191, v63, v211
        v_mul_f32 v192, v192, v210
        v_fmac_f32 v192, v64, v211
        v_mul_f32 v193, v193, v210
        v_fmac_f32 v193, v65, v211
        v_mul_f32 v194, v194, v210
        v_fmac_f32 v194, v66, v211
        v_mul_f32 v195, v195, v210
        v_fmac_f32 v195, v67, v211
        v_mul_f32 v196, v196, v210
        v_fmac_f32 v196, v68, v211
        v_mul_f32 v197, v197, v210
        v_fmac_f32 v197, v69, v211
        v_mul_f32 v198, v198, v210
        v_fmac_f32 v198, v70, v211
        v_mul_f32 v199, v199, v210
        v_fmac_f32 v199, v71, v211
        v_mov_b32 v240, v201
        s_branch .Lspread_folded
.Lspread_own1:
        // this workgroup is workgroup 1
        v_mov_b32 v201, 0xff800000
        v_max_f32 v201, v201, v208
        v_max_f32 v201, v201, v240
        v_sub_f32 v210, v208, v201
        v_mul_f32 v210, 0x3fb8aa3b, v210
        v_exp_f32 v210, v210
        v_sub_f32 v211, v240, v201
        v_mul_f32 v211, 0x3fb8aa3b, v211
        v_exp_f32 v211, v211
        s_nop 1
        v_mov_b32 v212, v209
        v_mul_f32 v212, v212, v210
        v_fma_f32 v241, v241, v211, v212
        s_wait_loadcnt 0x8
        v_mul_f32 v8, v8, v210
        v_fma_f32 v72, v72, v211, v8
        v_mul_f32 v9, v9, v210
        v_fma_f32 v73, v73, v211, v9
        v_mul_f32 v10, v10, v210
        v_fma_f32 v74, v74, v211, v10
        v_mul_f32 v11, v11, v210
        v_fma_f32 v75, v75, v211, v11
        v_mul_f32 v12, v12, v210
        v_fma_f32 v76, v76, v211, v12
        v_mul_f32 v13, v13, v210
        v_fma_f32 v77, v77, v211, v13
        v_mul_f32 v14, v14, v210
        v_fma_f32 v78, v78, v211, v14
        v_mul_f32 v15, v15, v210
        v_fma_f32 v79, v79, v211, v15
        v_mul_f32 v16, v16, v210
        v_fma_f32 v80, v80, v211, v16
        v_mul_f32 v17, v17, v210
        v_fma_f32 v81, v81, v211, v17
        v_mul_f32 v18, v18, v210
        v_fma_f32 v82, v82, v211, v18
        v_mul_f32 v19, v19, v210
        v_fma_f32 v83, v83, v211, v19
        v_mul_f32 v20, v20, v210
        v_fma_f32 v84, v84, v211, v20
        v_mul_f32 v21, v21, v210
        v_fma_f32 v85, v85, v211, v21
        v_mul_f32 v22, v22, v210
        v_fma_f32 v86, v86, v211, v22
        v_mul_f32 v23, v23, v210
        v_fma_f32 v87, v87, v211, v23
        v_mul_f32 v24, v24, v210
        v_fma_f32 v88, v88, v211, v24
        v_mul_f32 v25, v25, v210
        v_fma_f32 v89, v89, v211, v25
        v_mul_f32 v26, v26, v210
        v_fma_f32 v90, v90, v211, v26
        v_mul_f32 v27, v27, v210
        v_fma_f32 v91, v91, v211, v27
        v_mul_f32 v28, v28, v210
        v_fma_f32 v92, v92, v211, v28
        v_mul_f32 v29, v29, v210
        v_fma_f32 v93, v93, v211, v29
        v_mul_f32 v30, v30, v210
        v_fma_f32 v94, v94, v211, v30
        v_mul_f32 v31, v31, v210
        v_fma_f32 v95, v95, v211, v31
        v_mul_f32 v32, v32, v210
        v_fma_f32 v96, v96, v211, v32
        v_mul_f32 v33, v33, v210
        v_fma_f32 v97, v97, v211, v33
        v_mul_f32 v34, v34, v210
        v_fma_f32 v98, v98, v211, v34
        v_mul_f32 v35, v35, v210
        v_fma_f32 v99, v99, v211, v35
        v_mul_f32 v36, v36, v210
        v_fma_f32 v100, v100, v211, v36
        v_mul_f32 v37, v37, v210
        v_fma_f32 v101, v101, v211, v37
        v_mul_f32 v38, v38, v210
        v_fma_f32 v102, v102, v211, v38
        v_mul_f32 v39, v39, v210
        v_fma_f32 v103, v103, v211, v39
        global_load_dwordx4 v[8:11], v248, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v248, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v248, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v248, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v248, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v248, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v248, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v248, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x8
        v_mul_f32 v40, v40, v210
        v_fma_f32 v104, v104, v211, v40
        v_mul_f32 v41, v41, v210
        v_fma_f32 v105, v105, v211, v41
        v_mul_f32 v42, v42, v210
        v_fma_f32 v106, v106, v211, v42
        v_mul_f32 v43, v43, v210
        v_fma_f32 v107, v107, v211, v43
        v_mul_f32 v44, v44, v210
        v_fma_f32 v108, v108, v211, v44
        v_mul_f32 v45, v45, v210
        v_fma_f32 v109, v109, v211, v45
        v_mul_f32 v46, v46, v210
        v_fma_f32 v110, v110, v211, v46
        v_mul_f32 v47, v47, v210
        v_fma_f32 v111, v111, v211, v47
        v_mul_f32 v48, v48, v210
        v_fma_f32 v112, v112, v211, v48
        v_mul_f32 v49, v49, v210
        v_fma_f32 v113, v113, v211, v49
        v_mul_f32 v50, v50, v210
        v_fma_f32 v114, v114, v211, v50
        v_mul_f32 v51, v51, v210
        v_fma_f32 v115, v115, v211, v51
        v_mul_f32 v52, v52, v210
        v_fma_f32 v116, v116, v211, v52
        v_mul_f32 v53, v53, v210
        v_fma_f32 v117, v117, v211, v53
        v_mul_f32 v54, v54, v210
        v_fma_f32 v118, v118, v211, v54
        v_mul_f32 v55, v55, v210
        v_fma_f32 v119, v119, v211, v55
        v_mul_f32 v56, v56, v210
        v_fma_f32 v120, v120, v211, v56
        v_mul_f32 v57, v57, v210
        v_fma_f32 v121, v121, v211, v57
        v_mul_f32 v58, v58, v210
        v_fma_f32 v122, v122, v211, v58
        v_mul_f32 v59, v59, v210
        v_fma_f32 v123, v123, v211, v59
        v_mul_f32 v60, v60, v210
        v_fma_f32 v124, v124, v211, v60
        v_mul_f32 v61, v61, v210
        v_fma_f32 v125, v125, v211, v61
        v_mul_f32 v62, v62, v210
        v_fma_f32 v126, v126, v211, v62
        v_mul_f32 v63, v63, v210
        v_fma_f32 v127, v127, v211, v63
        v_mul_f32 v64, v64, v210
        v_fma_f32 v128, v128, v211, v64
        v_mul_f32 v65, v65, v210
        v_fma_f32 v129, v129, v211, v65
        v_mul_f32 v66, v66, v210
        v_fma_f32 v130, v130, v211, v66
        v_mul_f32 v67, v67, v210
        v_fma_f32 v131, v131, v211, v67
        v_mul_f32 v68, v68, v210
        v_fma_f32 v132, v132, v211, v68
        v_mul_f32 v69, v69, v210
        v_fma_f32 v133, v133, v211, v69
        v_mul_f32 v70, v70, v210
        v_fma_f32 v134, v134, v211, v70
        v_mul_f32 v71, v71, v210
        v_fma_f32 v135, v135, v211, v71
        global_load_dwordx4 v[40:43], v248, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[44:47], v248, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[48:51], v248, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[52:55], v248, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[56:59], v248, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[60:63], v248, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[64:67], v248, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[68:71], v248, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x8
        v_mul_f32 v8, v8, v210
        v_fma_f32 v136, v136, v211, v8
        v_mul_f32 v9, v9, v210
        v_fma_f32 v137, v137, v211, v9
        v_mul_f32 v10, v10, v210
        v_fma_f32 v138, v138, v211, v10
        v_mul_f32 v11, v11, v210
        v_fma_f32 v139, v139, v211, v11
        v_mul_f32 v12, v12, v210
        v_fma_f32 v140, v140, v211, v12
        v_mul_f32 v13, v13, v210
        v_fma_f32 v141, v141, v211, v13
        v_mul_f32 v14, v14, v210
        v_fma_f32 v142, v142, v211, v14
        v_mul_f32 v15, v15, v210
        v_fma_f32 v143, v143, v211, v15
        v_mul_f32 v16, v16, v210
        v_fma_f32 v144, v144, v211, v16
        v_mul_f32 v17, v17, v210
        v_fma_f32 v145, v145, v211, v17
        v_mul_f32 v18, v18, v210
        v_fma_f32 v146, v146, v211, v18
        v_mul_f32 v19, v19, v210
        v_fma_f32 v147, v147, v211, v19
        v_mul_f32 v20, v20, v210
        v_fma_f32 v148, v148, v211, v20
        v_mul_f32 v21, v21, v210
        v_fma_f32 v149, v149, v211, v21
        v_mul_f32 v22, v22, v210
        v_fma_f32 v150, v150, v211, v22
        v_mul_f32 v23, v23, v210
        v_fma_f32 v151, v151, v211, v23
        v_mul_f32 v24, v24, v210
        v_fma_f32 v152, v152, v211, v24
        v_mul_f32 v25, v25, v210
        v_fma_f32 v153, v153, v211, v25
        v_mul_f32 v26, v26, v210
        v_fma_f32 v154, v154, v211, v26
        v_mul_f32 v27, v27, v210
        v_fma_f32 v155, v155, v211, v27
        v_mul_f32 v28, v28, v210
        v_fma_f32 v156, v156, v211, v28
        v_mul_f32 v29, v29, v210
        v_fma_f32 v157, v157, v211, v29
        v_mul_f32 v30, v30, v210
        v_fma_f32 v158, v158, v211, v30
        v_mul_f32 v31, v31, v210
        v_fma_f32 v159, v159, v211, v31
        v_mul_f32 v32, v32, v210
        v_fma_f32 v160, v160, v211, v32
        v_mul_f32 v33, v33, v210
        v_fma_f32 v161, v161, v211, v33
        v_mul_f32 v34, v34, v210
        v_fma_f32 v162, v162, v211, v34
        v_mul_f32 v35, v35, v210
        v_fma_f32 v163, v163, v211, v35
        v_mul_f32 v36, v36, v210
        v_fma_f32 v164, v164, v211, v36
        v_mul_f32 v37, v37, v210
        v_fma_f32 v165, v165, v211, v37
        v_mul_f32 v38, v38, v210
        v_fma_f32 v166, v166, v211, v38
        v_mul_f32 v39, v39, v210
        v_fma_f32 v167, v167, v211, v39
        s_wait_loadcnt 0x0
        v_mul_f32 v40, v40, v210
        v_fma_f32 v168, v168, v211, v40
        v_mul_f32 v41, v41, v210
        v_fma_f32 v169, v169, v211, v41
        v_mul_f32 v42, v42, v210
        v_fma_f32 v170, v170, v211, v42
        v_mul_f32 v43, v43, v210
        v_fma_f32 v171, v171, v211, v43
        v_mul_f32 v44, v44, v210
        v_fma_f32 v172, v172, v211, v44
        v_mul_f32 v45, v45, v210
        v_fma_f32 v173, v173, v211, v45
        v_mul_f32 v46, v46, v210
        v_fma_f32 v174, v174, v211, v46
        v_mul_f32 v47, v47, v210
        v_fma_f32 v175, v175, v211, v47
        v_mul_f32 v48, v48, v210
        v_fma_f32 v176, v176, v211, v48
        v_mul_f32 v49, v49, v210
        v_fma_f32 v177, v177, v211, v49
        v_mul_f32 v50, v50, v210
        v_fma_f32 v178, v178, v211, v50
        v_mul_f32 v51, v51, v210
        v_fma_f32 v179, v179, v211, v51
        v_mul_f32 v52, v52, v210
        v_fma_f32 v180, v180, v211, v52
        v_mul_f32 v53, v53, v210
        v_fma_f32 v181, v181, v211, v53
        v_mul_f32 v54, v54, v210
        v_fma_f32 v182, v182, v211, v54
        v_mul_f32 v55, v55, v210
        v_fma_f32 v183, v183, v211, v55
        v_mul_f32 v56, v56, v210
        v_fma_f32 v184, v184, v211, v56
        v_mul_f32 v57, v57, v210
        v_fma_f32 v185, v185, v211, v57
        v_mul_f32 v58, v58, v210
        v_fma_f32 v186, v186, v211, v58
        v_mul_f32 v59, v59, v210
        v_fma_f32 v187, v187, v211, v59
        v_mul_f32 v60, v60, v210
        v_fma_f32 v188, v188, v211, v60
        v_mul_f32 v61, v61, v210
        v_fma_f32 v189, v189, v211, v61
        v_mul_f32 v62, v62, v210
        v_fma_f32 v190, v190, v211, v62
        v_mul_f32 v63, v63, v210
        v_fma_f32 v191, v191, v211, v63
        v_mul_f32 v64, v64, v210
        v_fma_f32 v192, v192, v211, v64
        v_mul_f32 v65, v65, v210
        v_fma_f32 v193, v193, v211, v65
        v_mul_f32 v66, v66, v210
        v_fma_f32 v194, v194, v211, v66
        v_mul_f32 v67, v67, v210
        v_fma_f32 v195, v195, v211, v67
        v_mul_f32 v68, v68, v210
        v_fma_f32 v196, v196, v211, v68
        v_mul_f32 v69, v69, v210
        v_fma_f32 v197, v197, v211, v69
        v_mul_f32 v70, v70, v210
        v_fma_f32 v198, v198, v211, v70
        v_mul_f32 v71, v71, v210
        v_fma_f32 v199, v199, v211, v71
        v_mov_b32 v240, v201
        s_branch .Lspread_folded
.Lspread_deep:
        // **past the depth**: this workgroup's fold published, then its arrival; the last of the workgroups that
        // hold a range of the tile (s84 over the pairs a workgroup, rounded up) folds them all
        v_mov_b32 v250, v248
        s_mul_i32 s75, s68, 8388608
        s_add_u32 s75, s75, 557056
        s_mul_i32 s76, s68, 65536
        s_mov_b32 s78, exec_lo
        v_cmp_gt_u32_e32 vcc_lo, s16, v250
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_add_u32 v250, s75, v242
        global_store_dwordx4 v250, v[72:75], s[70:71] offset:0 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[76:79], s[70:71] offset:16 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[80:83], s[70:71] offset:64 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[84:87], s[70:71] offset:80 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[88:91], s[70:71] offset:128 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[92:95], s[70:71] offset:144 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[96:99], s[70:71] offset:192 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[100:103], s[70:71] offset:208 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[104:107], s[70:71] offset:256 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[108:111], s[70:71] offset:272 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[112:115], s[70:71] offset:320 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[116:119], s[70:71] offset:336 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[120:123], s[70:71] offset:384 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[124:127], s[70:71] offset:400 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[128:131], s[70:71] offset:448 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[132:135], s[70:71] offset:464 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[136:139], s[70:71] offset:512 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[140:143], s[70:71] offset:528 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[144:147], s[70:71] offset:576 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[148:151], s[70:71] offset:592 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[152:155], s[70:71] offset:640 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[156:159], s[70:71] offset:656 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[160:163], s[70:71] offset:704 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[164:167], s[70:71] offset:720 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[168:171], s[70:71] offset:768 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[172:175], s[70:71] offset:784 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[176:179], s[70:71] offset:832 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[180:183], s[70:71] offset:848 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[184:187], s[70:71] offset:896 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[188:191], s[70:71] offset:912 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[192:195], s[70:71] offset:960 scope:SCOPE_DEV
        global_store_dwordx4 v250, v[196:199], s[70:71] offset:976 scope:SCOPE_DEV
        v_cmp_eq_u32_e32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_wait_alu 0xfffe
        v_add_u32 v250, s76, v243
        global_store_dwordx2 v250, v[240:241], s[70:71] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s78
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        v_mov_b32 v202, 1
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s80, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v203, v249, v202, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s80
        v_readfirstlane_b32 s81, v203
        s_add_u32 s85, s84, 3
        s_lshr_b32 s85, s85, 2
        s_sub_u32 s85, s85, 1
        s_cmp_eq_u32 s81, s85
        s_cbranch_scc1 .Lspread_deep_last
        s_endpgm
.Lspread_deep_last:
        // an acquire at device scope: what every workgroup published; the counter back to zero
        global_inv scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mov_b32 v202, 0
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v249, v202, s[70:71] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s80
        // **the workgroups' fold from their folds set aside**: every maximum and total, then the largest maximum
        global_load_dwordx2 v[208:209], v243, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx2 v[210:211], v243, s[70:71] offset:65536 scope:SCOPE_DEV
        s_cmp_le_u32 s84, 8
        s_cbranch_scc1 .Lslot_pair2
        global_load_dwordx2 v[212:213], v243, s[70:71] offset:131072 scope:SCOPE_DEV
.Lslot_pair2:
        s_cmp_le_u32 s84, 12
        s_cbranch_scc1 .Lslot_pair3
        global_load_dwordx2 v[214:215], v243, s[70:71] offset:196608 scope:SCOPE_DEV
.Lslot_pair3:
        s_cmp_le_u32 s84, 16
        s_cbranch_scc1 .Lslot_pair4
        global_load_dwordx2 v[216:217], v243, s[70:71] offset:262144 scope:SCOPE_DEV
.Lslot_pair4:
        s_cmp_le_u32 s84, 20
        s_cbranch_scc1 .Lslot_pair5
        global_load_dwordx2 v[218:219], v243, s[70:71] offset:327680 scope:SCOPE_DEV
.Lslot_pair5:
        s_cmp_le_u32 s84, 24
        s_cbranch_scc1 .Lslot_pair6
        global_load_dwordx2 v[220:221], v243, s[70:71] offset:393216 scope:SCOPE_DEV
.Lslot_pair6:
        s_cmp_le_u32 s84, 28
        s_cbranch_scc1 .Lslot_pair7
        global_load_dwordx2 v[222:223], v243, s[70:71] offset:458752 scope:SCOPE_DEV
.Lslot_pair7:
        s_wait_loadcnt 0x0
        v_mov_b32 v201, 0xff800000
        v_max_f32 v201, v201, v208
        v_max_f32 v201, v201, v210
        s_cmp_le_u32 s84, 8
        s_cbranch_scc1 .Lslot_top2
        v_max_f32 v201, v201, v212
.Lslot_top2:
        s_cmp_le_u32 s84, 12
        s_cbranch_scc1 .Lslot_top3
        v_max_f32 v201, v201, v214
.Lslot_top3:
        s_cmp_le_u32 s84, 16
        s_cbranch_scc1 .Lslot_top4
        v_max_f32 v201, v201, v216
.Lslot_top4:
        s_cmp_le_u32 s84, 20
        s_cbranch_scc1 .Lslot_top5
        v_max_f32 v201, v201, v218
.Lslot_top5:
        s_cmp_le_u32 s84, 24
        s_cbranch_scc1 .Lslot_top6
        v_max_f32 v201, v201, v220
.Lslot_top6:
        s_cmp_le_u32 s84, 28
        s_cbranch_scc1 .Lslot_top7
        v_max_f32 v201, v201, v222
.Lslot_top7:
        v_sub_f32 v224, v208, v201
        v_mul_f32 v224, 0x3fb8aa3b, v224
        v_exp_f32 v224, v224
        v_sub_f32 v225, v210, v201
        v_mul_f32 v225, 0x3fb8aa3b, v225
        v_exp_f32 v225, v225
        v_sub_f32 v226, v212, v201
        v_mul_f32 v226, 0x3fb8aa3b, v226
        v_exp_f32 v226, v226
        v_sub_f32 v227, v214, v201
        v_mul_f32 v227, 0x3fb8aa3b, v227
        v_exp_f32 v227, v227
        v_sub_f32 v228, v216, v201
        v_mul_f32 v228, 0x3fb8aa3b, v228
        v_exp_f32 v228, v228
        v_sub_f32 v229, v218, v201
        v_mul_f32 v229, 0x3fb8aa3b, v229
        v_exp_f32 v229, v229
        v_sub_f32 v230, v220, v201
        v_mul_f32 v230, 0x3fb8aa3b, v230
        v_exp_f32 v230, v230
        v_sub_f32 v231, v222, v201
        v_mul_f32 v231, 0x3fb8aa3b, v231
        v_exp_f32 v231, v231
        s_nop 1
        // the total: workgroup 0's scaled, each later one's added in one rounding
        v_mul_f32 v241, v209, v224
        v_fmac_f32 v241, v211, v225
        s_cmp_le_u32 s84, 8
        s_cbranch_scc1 .Lslot_total2
        v_cmp_ne_u32_e32 vcc_lo, v212, v247
        v_cmp_neq_f32_e64 s34, 0, v213
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v213, v226
        s_mov_b32 exec_lo, s35
.Lslot_total2:
        s_cmp_le_u32 s84, 12
        s_cbranch_scc1 .Lslot_total3
        v_cmp_ne_u32_e32 vcc_lo, v214, v247
        v_cmp_neq_f32_e64 s34, 0, v215
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v215, v227
        s_mov_b32 exec_lo, s35
.Lslot_total3:
        s_cmp_le_u32 s84, 16
        s_cbranch_scc1 .Lslot_total4
        v_cmp_ne_u32_e32 vcc_lo, v216, v247
        v_cmp_neq_f32_e64 s34, 0, v217
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v217, v228
        s_mov_b32 exec_lo, s35
.Lslot_total4:
        s_cmp_le_u32 s84, 20
        s_cbranch_scc1 .Lslot_total5
        v_cmp_ne_u32_e32 vcc_lo, v218, v247
        v_cmp_neq_f32_e64 s34, 0, v219
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v219, v229
        s_mov_b32 exec_lo, s35
.Lslot_total5:
        s_cmp_le_u32 s84, 24
        s_cbranch_scc1 .Lslot_total6
        v_cmp_ne_u32_e32 vcc_lo, v220, v247
        v_cmp_neq_f32_e64 s34, 0, v221
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v221, v230
        s_mov_b32 exec_lo, s35
.Lslot_total6:
        s_cmp_le_u32 s84, 28
        s_cbranch_scc1 .Lslot_total7
        v_cmp_ne_u32_e32 vcc_lo, v222, v247
        v_cmp_neq_f32_e64 s34, 0, v223
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v241, v223, v231
        s_mov_b32 exec_lo, s35
.Lslot_total7:
        // the sums' chunk 0
        v_add_u32 v250, 557056, v242
        global_load_dwordx4 v[72:75], v250, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[76:79], v250, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[80:83], v250, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[84:87], v250, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[88:91], v250, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[92:95], v250, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[96:99], v250, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[100:103], v250, s[70:71] offset:208 scope:SCOPE_DEV
        v_add_u32 v251, 8945664, v242
        global_load_dwordx4 v[8:11], v251, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v251, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v251, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v251, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v251, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v251, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v251, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v251, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v72, v72, v224
        v_fmac_f32 v72, v8, v225
        v_mul_f32 v73, v73, v224
        v_fmac_f32 v73, v9, v225
        v_mul_f32 v74, v74, v224
        v_fmac_f32 v74, v10, v225
        v_mul_f32 v75, v75, v224
        v_fmac_f32 v75, v11, v225
        v_mul_f32 v76, v76, v224
        v_fmac_f32 v76, v12, v225
        v_mul_f32 v77, v77, v224
        v_fmac_f32 v77, v13, v225
        v_mul_f32 v78, v78, v224
        v_fmac_f32 v78, v14, v225
        v_mul_f32 v79, v79, v224
        v_fmac_f32 v79, v15, v225
        v_mul_f32 v80, v80, v224
        v_fmac_f32 v80, v16, v225
        v_mul_f32 v81, v81, v224
        v_fmac_f32 v81, v17, v225
        v_mul_f32 v82, v82, v224
        v_fmac_f32 v82, v18, v225
        v_mul_f32 v83, v83, v224
        v_fmac_f32 v83, v19, v225
        v_mul_f32 v84, v84, v224
        v_fmac_f32 v84, v20, v225
        v_mul_f32 v85, v85, v224
        v_fmac_f32 v85, v21, v225
        v_mul_f32 v86, v86, v224
        v_fmac_f32 v86, v22, v225
        v_mul_f32 v87, v87, v224
        v_fmac_f32 v87, v23, v225
        v_mul_f32 v88, v88, v224
        v_fmac_f32 v88, v24, v225
        v_mul_f32 v89, v89, v224
        v_fmac_f32 v89, v25, v225
        v_mul_f32 v90, v90, v224
        v_fmac_f32 v90, v26, v225
        v_mul_f32 v91, v91, v224
        v_fmac_f32 v91, v27, v225
        v_mul_f32 v92, v92, v224
        v_fmac_f32 v92, v28, v225
        v_mul_f32 v93, v93, v224
        v_fmac_f32 v93, v29, v225
        v_mul_f32 v94, v94, v224
        v_fmac_f32 v94, v30, v225
        v_mul_f32 v95, v95, v224
        v_fmac_f32 v95, v31, v225
        v_mul_f32 v96, v96, v224
        v_fmac_f32 v96, v32, v225
        v_mul_f32 v97, v97, v224
        v_fmac_f32 v97, v33, v225
        v_mul_f32 v98, v98, v224
        v_fmac_f32 v98, v34, v225
        v_mul_f32 v99, v99, v224
        v_fmac_f32 v99, v35, v225
        v_mul_f32 v100, v100, v224
        v_fmac_f32 v100, v36, v225
        v_mul_f32 v101, v101, v224
        v_fmac_f32 v101, v37, v225
        v_mul_f32 v102, v102, v224
        v_fmac_f32 v102, v38, v225
        v_mul_f32 v103, v103, v224
        v_fmac_f32 v103, v39, v225
        s_cmp_le_u32 s84, 8
        s_cbranch_scc1 .Lslot_sums2_0
        v_add_u32 v250, 17334272, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v212, v247
        v_cmp_neq_f32_e64 s34, 0, v213
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v226
        v_fmac_f32 v73, v9, v226
        v_fmac_f32 v74, v10, v226
        v_fmac_f32 v75, v11, v226
        v_fmac_f32 v76, v12, v226
        v_fmac_f32 v77, v13, v226
        v_fmac_f32 v78, v14, v226
        v_fmac_f32 v79, v15, v226
        v_fmac_f32 v80, v16, v226
        v_fmac_f32 v81, v17, v226
        v_fmac_f32 v82, v18, v226
        v_fmac_f32 v83, v19, v226
        v_fmac_f32 v84, v20, v226
        v_fmac_f32 v85, v21, v226
        v_fmac_f32 v86, v22, v226
        v_fmac_f32 v87, v23, v226
        v_fmac_f32 v88, v24, v226
        v_fmac_f32 v89, v25, v226
        v_fmac_f32 v90, v26, v226
        v_fmac_f32 v91, v27, v226
        v_fmac_f32 v92, v28, v226
        v_fmac_f32 v93, v29, v226
        v_fmac_f32 v94, v30, v226
        v_fmac_f32 v95, v31, v226
        v_fmac_f32 v96, v32, v226
        v_fmac_f32 v97, v33, v226
        v_fmac_f32 v98, v34, v226
        v_fmac_f32 v99, v35, v226
        v_fmac_f32 v100, v36, v226
        v_fmac_f32 v101, v37, v226
        v_fmac_f32 v102, v38, v226
        v_fmac_f32 v103, v39, v226
        s_mov_b32 exec_lo, s35
.Lslot_sums2_0:
        s_cmp_le_u32 s84, 12
        s_cbranch_scc1 .Lslot_sums3_0
        v_add_u32 v250, 25722880, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v214, v247
        v_cmp_neq_f32_e64 s34, 0, v215
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v227
        v_fmac_f32 v73, v9, v227
        v_fmac_f32 v74, v10, v227
        v_fmac_f32 v75, v11, v227
        v_fmac_f32 v76, v12, v227
        v_fmac_f32 v77, v13, v227
        v_fmac_f32 v78, v14, v227
        v_fmac_f32 v79, v15, v227
        v_fmac_f32 v80, v16, v227
        v_fmac_f32 v81, v17, v227
        v_fmac_f32 v82, v18, v227
        v_fmac_f32 v83, v19, v227
        v_fmac_f32 v84, v20, v227
        v_fmac_f32 v85, v21, v227
        v_fmac_f32 v86, v22, v227
        v_fmac_f32 v87, v23, v227
        v_fmac_f32 v88, v24, v227
        v_fmac_f32 v89, v25, v227
        v_fmac_f32 v90, v26, v227
        v_fmac_f32 v91, v27, v227
        v_fmac_f32 v92, v28, v227
        v_fmac_f32 v93, v29, v227
        v_fmac_f32 v94, v30, v227
        v_fmac_f32 v95, v31, v227
        v_fmac_f32 v96, v32, v227
        v_fmac_f32 v97, v33, v227
        v_fmac_f32 v98, v34, v227
        v_fmac_f32 v99, v35, v227
        v_fmac_f32 v100, v36, v227
        v_fmac_f32 v101, v37, v227
        v_fmac_f32 v102, v38, v227
        v_fmac_f32 v103, v39, v227
        s_mov_b32 exec_lo, s35
.Lslot_sums3_0:
        s_cmp_le_u32 s84, 16
        s_cbranch_scc1 .Lslot_sums4_0
        v_add_u32 v250, 34111488, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v216, v247
        v_cmp_neq_f32_e64 s34, 0, v217
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v228
        v_fmac_f32 v73, v9, v228
        v_fmac_f32 v74, v10, v228
        v_fmac_f32 v75, v11, v228
        v_fmac_f32 v76, v12, v228
        v_fmac_f32 v77, v13, v228
        v_fmac_f32 v78, v14, v228
        v_fmac_f32 v79, v15, v228
        v_fmac_f32 v80, v16, v228
        v_fmac_f32 v81, v17, v228
        v_fmac_f32 v82, v18, v228
        v_fmac_f32 v83, v19, v228
        v_fmac_f32 v84, v20, v228
        v_fmac_f32 v85, v21, v228
        v_fmac_f32 v86, v22, v228
        v_fmac_f32 v87, v23, v228
        v_fmac_f32 v88, v24, v228
        v_fmac_f32 v89, v25, v228
        v_fmac_f32 v90, v26, v228
        v_fmac_f32 v91, v27, v228
        v_fmac_f32 v92, v28, v228
        v_fmac_f32 v93, v29, v228
        v_fmac_f32 v94, v30, v228
        v_fmac_f32 v95, v31, v228
        v_fmac_f32 v96, v32, v228
        v_fmac_f32 v97, v33, v228
        v_fmac_f32 v98, v34, v228
        v_fmac_f32 v99, v35, v228
        v_fmac_f32 v100, v36, v228
        v_fmac_f32 v101, v37, v228
        v_fmac_f32 v102, v38, v228
        v_fmac_f32 v103, v39, v228
        s_mov_b32 exec_lo, s35
.Lslot_sums4_0:
        s_cmp_le_u32 s84, 20
        s_cbranch_scc1 .Lslot_sums5_0
        v_add_u32 v250, 42500096, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v218, v247
        v_cmp_neq_f32_e64 s34, 0, v219
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v229
        v_fmac_f32 v73, v9, v229
        v_fmac_f32 v74, v10, v229
        v_fmac_f32 v75, v11, v229
        v_fmac_f32 v76, v12, v229
        v_fmac_f32 v77, v13, v229
        v_fmac_f32 v78, v14, v229
        v_fmac_f32 v79, v15, v229
        v_fmac_f32 v80, v16, v229
        v_fmac_f32 v81, v17, v229
        v_fmac_f32 v82, v18, v229
        v_fmac_f32 v83, v19, v229
        v_fmac_f32 v84, v20, v229
        v_fmac_f32 v85, v21, v229
        v_fmac_f32 v86, v22, v229
        v_fmac_f32 v87, v23, v229
        v_fmac_f32 v88, v24, v229
        v_fmac_f32 v89, v25, v229
        v_fmac_f32 v90, v26, v229
        v_fmac_f32 v91, v27, v229
        v_fmac_f32 v92, v28, v229
        v_fmac_f32 v93, v29, v229
        v_fmac_f32 v94, v30, v229
        v_fmac_f32 v95, v31, v229
        v_fmac_f32 v96, v32, v229
        v_fmac_f32 v97, v33, v229
        v_fmac_f32 v98, v34, v229
        v_fmac_f32 v99, v35, v229
        v_fmac_f32 v100, v36, v229
        v_fmac_f32 v101, v37, v229
        v_fmac_f32 v102, v38, v229
        v_fmac_f32 v103, v39, v229
        s_mov_b32 exec_lo, s35
.Lslot_sums5_0:
        s_cmp_le_u32 s84, 24
        s_cbranch_scc1 .Lslot_sums6_0
        v_add_u32 v250, 50888704, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v220, v247
        v_cmp_neq_f32_e64 s34, 0, v221
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v230
        v_fmac_f32 v73, v9, v230
        v_fmac_f32 v74, v10, v230
        v_fmac_f32 v75, v11, v230
        v_fmac_f32 v76, v12, v230
        v_fmac_f32 v77, v13, v230
        v_fmac_f32 v78, v14, v230
        v_fmac_f32 v79, v15, v230
        v_fmac_f32 v80, v16, v230
        v_fmac_f32 v81, v17, v230
        v_fmac_f32 v82, v18, v230
        v_fmac_f32 v83, v19, v230
        v_fmac_f32 v84, v20, v230
        v_fmac_f32 v85, v21, v230
        v_fmac_f32 v86, v22, v230
        v_fmac_f32 v87, v23, v230
        v_fmac_f32 v88, v24, v230
        v_fmac_f32 v89, v25, v230
        v_fmac_f32 v90, v26, v230
        v_fmac_f32 v91, v27, v230
        v_fmac_f32 v92, v28, v230
        v_fmac_f32 v93, v29, v230
        v_fmac_f32 v94, v30, v230
        v_fmac_f32 v95, v31, v230
        v_fmac_f32 v96, v32, v230
        v_fmac_f32 v97, v33, v230
        v_fmac_f32 v98, v34, v230
        v_fmac_f32 v99, v35, v230
        v_fmac_f32 v100, v36, v230
        v_fmac_f32 v101, v37, v230
        v_fmac_f32 v102, v38, v230
        v_fmac_f32 v103, v39, v230
        s_mov_b32 exec_lo, s35
.Lslot_sums6_0:
        s_cmp_le_u32 s84, 28
        s_cbranch_scc1 .Lslot_sums7_0
        v_add_u32 v250, 59277312, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:128 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:144 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:192 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:208 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v222, v247
        v_cmp_neq_f32_e64 s34, 0, v223
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v72, v8, v231
        v_fmac_f32 v73, v9, v231
        v_fmac_f32 v74, v10, v231
        v_fmac_f32 v75, v11, v231
        v_fmac_f32 v76, v12, v231
        v_fmac_f32 v77, v13, v231
        v_fmac_f32 v78, v14, v231
        v_fmac_f32 v79, v15, v231
        v_fmac_f32 v80, v16, v231
        v_fmac_f32 v81, v17, v231
        v_fmac_f32 v82, v18, v231
        v_fmac_f32 v83, v19, v231
        v_fmac_f32 v84, v20, v231
        v_fmac_f32 v85, v21, v231
        v_fmac_f32 v86, v22, v231
        v_fmac_f32 v87, v23, v231
        v_fmac_f32 v88, v24, v231
        v_fmac_f32 v89, v25, v231
        v_fmac_f32 v90, v26, v231
        v_fmac_f32 v91, v27, v231
        v_fmac_f32 v92, v28, v231
        v_fmac_f32 v93, v29, v231
        v_fmac_f32 v94, v30, v231
        v_fmac_f32 v95, v31, v231
        v_fmac_f32 v96, v32, v231
        v_fmac_f32 v97, v33, v231
        v_fmac_f32 v98, v34, v231
        v_fmac_f32 v99, v35, v231
        v_fmac_f32 v100, v36, v231
        v_fmac_f32 v101, v37, v231
        v_fmac_f32 v102, v38, v231
        v_fmac_f32 v103, v39, v231
        s_mov_b32 exec_lo, s35
.Lslot_sums7_0:
        // the sums' chunk 1
        v_add_u32 v250, 557056, v242
        global_load_dwordx4 v[104:107], v250, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[108:111], v250, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[112:115], v250, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[116:119], v250, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[120:123], v250, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[124:127], v250, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[128:131], v250, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[132:135], v250, s[70:71] offset:464 scope:SCOPE_DEV
        v_add_u32 v251, 8945664, v242
        global_load_dwordx4 v[8:11], v251, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v251, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v251, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v251, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v251, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v251, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v251, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v251, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v104, v104, v224
        v_fmac_f32 v104, v8, v225
        v_mul_f32 v105, v105, v224
        v_fmac_f32 v105, v9, v225
        v_mul_f32 v106, v106, v224
        v_fmac_f32 v106, v10, v225
        v_mul_f32 v107, v107, v224
        v_fmac_f32 v107, v11, v225
        v_mul_f32 v108, v108, v224
        v_fmac_f32 v108, v12, v225
        v_mul_f32 v109, v109, v224
        v_fmac_f32 v109, v13, v225
        v_mul_f32 v110, v110, v224
        v_fmac_f32 v110, v14, v225
        v_mul_f32 v111, v111, v224
        v_fmac_f32 v111, v15, v225
        v_mul_f32 v112, v112, v224
        v_fmac_f32 v112, v16, v225
        v_mul_f32 v113, v113, v224
        v_fmac_f32 v113, v17, v225
        v_mul_f32 v114, v114, v224
        v_fmac_f32 v114, v18, v225
        v_mul_f32 v115, v115, v224
        v_fmac_f32 v115, v19, v225
        v_mul_f32 v116, v116, v224
        v_fmac_f32 v116, v20, v225
        v_mul_f32 v117, v117, v224
        v_fmac_f32 v117, v21, v225
        v_mul_f32 v118, v118, v224
        v_fmac_f32 v118, v22, v225
        v_mul_f32 v119, v119, v224
        v_fmac_f32 v119, v23, v225
        v_mul_f32 v120, v120, v224
        v_fmac_f32 v120, v24, v225
        v_mul_f32 v121, v121, v224
        v_fmac_f32 v121, v25, v225
        v_mul_f32 v122, v122, v224
        v_fmac_f32 v122, v26, v225
        v_mul_f32 v123, v123, v224
        v_fmac_f32 v123, v27, v225
        v_mul_f32 v124, v124, v224
        v_fmac_f32 v124, v28, v225
        v_mul_f32 v125, v125, v224
        v_fmac_f32 v125, v29, v225
        v_mul_f32 v126, v126, v224
        v_fmac_f32 v126, v30, v225
        v_mul_f32 v127, v127, v224
        v_fmac_f32 v127, v31, v225
        v_mul_f32 v128, v128, v224
        v_fmac_f32 v128, v32, v225
        v_mul_f32 v129, v129, v224
        v_fmac_f32 v129, v33, v225
        v_mul_f32 v130, v130, v224
        v_fmac_f32 v130, v34, v225
        v_mul_f32 v131, v131, v224
        v_fmac_f32 v131, v35, v225
        v_mul_f32 v132, v132, v224
        v_fmac_f32 v132, v36, v225
        v_mul_f32 v133, v133, v224
        v_fmac_f32 v133, v37, v225
        v_mul_f32 v134, v134, v224
        v_fmac_f32 v134, v38, v225
        v_mul_f32 v135, v135, v224
        v_fmac_f32 v135, v39, v225
        s_cmp_le_u32 s84, 8
        s_cbranch_scc1 .Lslot_sums2_1
        v_add_u32 v250, 17334272, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v212, v247
        v_cmp_neq_f32_e64 s34, 0, v213
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v104, v8, v226
        v_fmac_f32 v105, v9, v226
        v_fmac_f32 v106, v10, v226
        v_fmac_f32 v107, v11, v226
        v_fmac_f32 v108, v12, v226
        v_fmac_f32 v109, v13, v226
        v_fmac_f32 v110, v14, v226
        v_fmac_f32 v111, v15, v226
        v_fmac_f32 v112, v16, v226
        v_fmac_f32 v113, v17, v226
        v_fmac_f32 v114, v18, v226
        v_fmac_f32 v115, v19, v226
        v_fmac_f32 v116, v20, v226
        v_fmac_f32 v117, v21, v226
        v_fmac_f32 v118, v22, v226
        v_fmac_f32 v119, v23, v226
        v_fmac_f32 v120, v24, v226
        v_fmac_f32 v121, v25, v226
        v_fmac_f32 v122, v26, v226
        v_fmac_f32 v123, v27, v226
        v_fmac_f32 v124, v28, v226
        v_fmac_f32 v125, v29, v226
        v_fmac_f32 v126, v30, v226
        v_fmac_f32 v127, v31, v226
        v_fmac_f32 v128, v32, v226
        v_fmac_f32 v129, v33, v226
        v_fmac_f32 v130, v34, v226
        v_fmac_f32 v131, v35, v226
        v_fmac_f32 v132, v36, v226
        v_fmac_f32 v133, v37, v226
        v_fmac_f32 v134, v38, v226
        v_fmac_f32 v135, v39, v226
        s_mov_b32 exec_lo, s35
.Lslot_sums2_1:
        s_cmp_le_u32 s84, 12
        s_cbranch_scc1 .Lslot_sums3_1
        v_add_u32 v250, 25722880, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v214, v247
        v_cmp_neq_f32_e64 s34, 0, v215
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v104, v8, v227
        v_fmac_f32 v105, v9, v227
        v_fmac_f32 v106, v10, v227
        v_fmac_f32 v107, v11, v227
        v_fmac_f32 v108, v12, v227
        v_fmac_f32 v109, v13, v227
        v_fmac_f32 v110, v14, v227
        v_fmac_f32 v111, v15, v227
        v_fmac_f32 v112, v16, v227
        v_fmac_f32 v113, v17, v227
        v_fmac_f32 v114, v18, v227
        v_fmac_f32 v115, v19, v227
        v_fmac_f32 v116, v20, v227
        v_fmac_f32 v117, v21, v227
        v_fmac_f32 v118, v22, v227
        v_fmac_f32 v119, v23, v227
        v_fmac_f32 v120, v24, v227
        v_fmac_f32 v121, v25, v227
        v_fmac_f32 v122, v26, v227
        v_fmac_f32 v123, v27, v227
        v_fmac_f32 v124, v28, v227
        v_fmac_f32 v125, v29, v227
        v_fmac_f32 v126, v30, v227
        v_fmac_f32 v127, v31, v227
        v_fmac_f32 v128, v32, v227
        v_fmac_f32 v129, v33, v227
        v_fmac_f32 v130, v34, v227
        v_fmac_f32 v131, v35, v227
        v_fmac_f32 v132, v36, v227
        v_fmac_f32 v133, v37, v227
        v_fmac_f32 v134, v38, v227
        v_fmac_f32 v135, v39, v227
        s_mov_b32 exec_lo, s35
.Lslot_sums3_1:
        s_cmp_le_u32 s84, 16
        s_cbranch_scc1 .Lslot_sums4_1
        v_add_u32 v250, 34111488, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v216, v247
        v_cmp_neq_f32_e64 s34, 0, v217
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v104, v8, v228
        v_fmac_f32 v105, v9, v228
        v_fmac_f32 v106, v10, v228
        v_fmac_f32 v107, v11, v228
        v_fmac_f32 v108, v12, v228
        v_fmac_f32 v109, v13, v228
        v_fmac_f32 v110, v14, v228
        v_fmac_f32 v111, v15, v228
        v_fmac_f32 v112, v16, v228
        v_fmac_f32 v113, v17, v228
        v_fmac_f32 v114, v18, v228
        v_fmac_f32 v115, v19, v228
        v_fmac_f32 v116, v20, v228
        v_fmac_f32 v117, v21, v228
        v_fmac_f32 v118, v22, v228
        v_fmac_f32 v119, v23, v228
        v_fmac_f32 v120, v24, v228
        v_fmac_f32 v121, v25, v228
        v_fmac_f32 v122, v26, v228
        v_fmac_f32 v123, v27, v228
        v_fmac_f32 v124, v28, v228
        v_fmac_f32 v125, v29, v228
        v_fmac_f32 v126, v30, v228
        v_fmac_f32 v127, v31, v228
        v_fmac_f32 v128, v32, v228
        v_fmac_f32 v129, v33, v228
        v_fmac_f32 v130, v34, v228
        v_fmac_f32 v131, v35, v228
        v_fmac_f32 v132, v36, v228
        v_fmac_f32 v133, v37, v228
        v_fmac_f32 v134, v38, v228
        v_fmac_f32 v135, v39, v228
        s_mov_b32 exec_lo, s35
.Lslot_sums4_1:
        s_cmp_le_u32 s84, 20
        s_cbranch_scc1 .Lslot_sums5_1
        v_add_u32 v250, 42500096, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v218, v247
        v_cmp_neq_f32_e64 s34, 0, v219
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v104, v8, v229
        v_fmac_f32 v105, v9, v229
        v_fmac_f32 v106, v10, v229
        v_fmac_f32 v107, v11, v229
        v_fmac_f32 v108, v12, v229
        v_fmac_f32 v109, v13, v229
        v_fmac_f32 v110, v14, v229
        v_fmac_f32 v111, v15, v229
        v_fmac_f32 v112, v16, v229
        v_fmac_f32 v113, v17, v229
        v_fmac_f32 v114, v18, v229
        v_fmac_f32 v115, v19, v229
        v_fmac_f32 v116, v20, v229
        v_fmac_f32 v117, v21, v229
        v_fmac_f32 v118, v22, v229
        v_fmac_f32 v119, v23, v229
        v_fmac_f32 v120, v24, v229
        v_fmac_f32 v121, v25, v229
        v_fmac_f32 v122, v26, v229
        v_fmac_f32 v123, v27, v229
        v_fmac_f32 v124, v28, v229
        v_fmac_f32 v125, v29, v229
        v_fmac_f32 v126, v30, v229
        v_fmac_f32 v127, v31, v229
        v_fmac_f32 v128, v32, v229
        v_fmac_f32 v129, v33, v229
        v_fmac_f32 v130, v34, v229
        v_fmac_f32 v131, v35, v229
        v_fmac_f32 v132, v36, v229
        v_fmac_f32 v133, v37, v229
        v_fmac_f32 v134, v38, v229
        v_fmac_f32 v135, v39, v229
        s_mov_b32 exec_lo, s35
.Lslot_sums5_1:
        s_cmp_le_u32 s84, 24
        s_cbranch_scc1 .Lslot_sums6_1
        v_add_u32 v250, 50888704, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v220, v247
        v_cmp_neq_f32_e64 s34, 0, v221
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v104, v8, v230
        v_fmac_f32 v105, v9, v230
        v_fmac_f32 v106, v10, v230
        v_fmac_f32 v107, v11, v230
        v_fmac_f32 v108, v12, v230
        v_fmac_f32 v109, v13, v230
        v_fmac_f32 v110, v14, v230
        v_fmac_f32 v111, v15, v230
        v_fmac_f32 v112, v16, v230
        v_fmac_f32 v113, v17, v230
        v_fmac_f32 v114, v18, v230
        v_fmac_f32 v115, v19, v230
        v_fmac_f32 v116, v20, v230
        v_fmac_f32 v117, v21, v230
        v_fmac_f32 v118, v22, v230
        v_fmac_f32 v119, v23, v230
        v_fmac_f32 v120, v24, v230
        v_fmac_f32 v121, v25, v230
        v_fmac_f32 v122, v26, v230
        v_fmac_f32 v123, v27, v230
        v_fmac_f32 v124, v28, v230
        v_fmac_f32 v125, v29, v230
        v_fmac_f32 v126, v30, v230
        v_fmac_f32 v127, v31, v230
        v_fmac_f32 v128, v32, v230
        v_fmac_f32 v129, v33, v230
        v_fmac_f32 v130, v34, v230
        v_fmac_f32 v131, v35, v230
        v_fmac_f32 v132, v36, v230
        v_fmac_f32 v133, v37, v230
        v_fmac_f32 v134, v38, v230
        v_fmac_f32 v135, v39, v230
        s_mov_b32 exec_lo, s35
.Lslot_sums6_1:
        s_cmp_le_u32 s84, 28
        s_cbranch_scc1 .Lslot_sums7_1
        v_add_u32 v250, 59277312, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:256 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:272 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:320 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:336 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:384 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:400 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:448 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:464 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v222, v247
        v_cmp_neq_f32_e64 s34, 0, v223
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v104, v8, v231
        v_fmac_f32 v105, v9, v231
        v_fmac_f32 v106, v10, v231
        v_fmac_f32 v107, v11, v231
        v_fmac_f32 v108, v12, v231
        v_fmac_f32 v109, v13, v231
        v_fmac_f32 v110, v14, v231
        v_fmac_f32 v111, v15, v231
        v_fmac_f32 v112, v16, v231
        v_fmac_f32 v113, v17, v231
        v_fmac_f32 v114, v18, v231
        v_fmac_f32 v115, v19, v231
        v_fmac_f32 v116, v20, v231
        v_fmac_f32 v117, v21, v231
        v_fmac_f32 v118, v22, v231
        v_fmac_f32 v119, v23, v231
        v_fmac_f32 v120, v24, v231
        v_fmac_f32 v121, v25, v231
        v_fmac_f32 v122, v26, v231
        v_fmac_f32 v123, v27, v231
        v_fmac_f32 v124, v28, v231
        v_fmac_f32 v125, v29, v231
        v_fmac_f32 v126, v30, v231
        v_fmac_f32 v127, v31, v231
        v_fmac_f32 v128, v32, v231
        v_fmac_f32 v129, v33, v231
        v_fmac_f32 v130, v34, v231
        v_fmac_f32 v131, v35, v231
        v_fmac_f32 v132, v36, v231
        v_fmac_f32 v133, v37, v231
        v_fmac_f32 v134, v38, v231
        v_fmac_f32 v135, v39, v231
        s_mov_b32 exec_lo, s35
.Lslot_sums7_1:
        // the sums' chunk 2
        v_add_u32 v250, 557056, v242
        global_load_dwordx4 v[136:139], v250, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v250, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v250, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v250, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v250, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v250, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v250, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v250, s[70:71] offset:720 scope:SCOPE_DEV
        v_add_u32 v251, 8945664, v242
        global_load_dwordx4 v[8:11], v251, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v251, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v251, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v251, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v251, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v251, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v251, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v251, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v136, v136, v224
        v_fmac_f32 v136, v8, v225
        v_mul_f32 v137, v137, v224
        v_fmac_f32 v137, v9, v225
        v_mul_f32 v138, v138, v224
        v_fmac_f32 v138, v10, v225
        v_mul_f32 v139, v139, v224
        v_fmac_f32 v139, v11, v225
        v_mul_f32 v140, v140, v224
        v_fmac_f32 v140, v12, v225
        v_mul_f32 v141, v141, v224
        v_fmac_f32 v141, v13, v225
        v_mul_f32 v142, v142, v224
        v_fmac_f32 v142, v14, v225
        v_mul_f32 v143, v143, v224
        v_fmac_f32 v143, v15, v225
        v_mul_f32 v144, v144, v224
        v_fmac_f32 v144, v16, v225
        v_mul_f32 v145, v145, v224
        v_fmac_f32 v145, v17, v225
        v_mul_f32 v146, v146, v224
        v_fmac_f32 v146, v18, v225
        v_mul_f32 v147, v147, v224
        v_fmac_f32 v147, v19, v225
        v_mul_f32 v148, v148, v224
        v_fmac_f32 v148, v20, v225
        v_mul_f32 v149, v149, v224
        v_fmac_f32 v149, v21, v225
        v_mul_f32 v150, v150, v224
        v_fmac_f32 v150, v22, v225
        v_mul_f32 v151, v151, v224
        v_fmac_f32 v151, v23, v225
        v_mul_f32 v152, v152, v224
        v_fmac_f32 v152, v24, v225
        v_mul_f32 v153, v153, v224
        v_fmac_f32 v153, v25, v225
        v_mul_f32 v154, v154, v224
        v_fmac_f32 v154, v26, v225
        v_mul_f32 v155, v155, v224
        v_fmac_f32 v155, v27, v225
        v_mul_f32 v156, v156, v224
        v_fmac_f32 v156, v28, v225
        v_mul_f32 v157, v157, v224
        v_fmac_f32 v157, v29, v225
        v_mul_f32 v158, v158, v224
        v_fmac_f32 v158, v30, v225
        v_mul_f32 v159, v159, v224
        v_fmac_f32 v159, v31, v225
        v_mul_f32 v160, v160, v224
        v_fmac_f32 v160, v32, v225
        v_mul_f32 v161, v161, v224
        v_fmac_f32 v161, v33, v225
        v_mul_f32 v162, v162, v224
        v_fmac_f32 v162, v34, v225
        v_mul_f32 v163, v163, v224
        v_fmac_f32 v163, v35, v225
        v_mul_f32 v164, v164, v224
        v_fmac_f32 v164, v36, v225
        v_mul_f32 v165, v165, v224
        v_fmac_f32 v165, v37, v225
        v_mul_f32 v166, v166, v224
        v_fmac_f32 v166, v38, v225
        v_mul_f32 v167, v167, v224
        v_fmac_f32 v167, v39, v225
        s_cmp_le_u32 s84, 8
        s_cbranch_scc1 .Lslot_sums2_2
        v_add_u32 v250, 17334272, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v212, v247
        v_cmp_neq_f32_e64 s34, 0, v213
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v226
        v_fmac_f32 v137, v9, v226
        v_fmac_f32 v138, v10, v226
        v_fmac_f32 v139, v11, v226
        v_fmac_f32 v140, v12, v226
        v_fmac_f32 v141, v13, v226
        v_fmac_f32 v142, v14, v226
        v_fmac_f32 v143, v15, v226
        v_fmac_f32 v144, v16, v226
        v_fmac_f32 v145, v17, v226
        v_fmac_f32 v146, v18, v226
        v_fmac_f32 v147, v19, v226
        v_fmac_f32 v148, v20, v226
        v_fmac_f32 v149, v21, v226
        v_fmac_f32 v150, v22, v226
        v_fmac_f32 v151, v23, v226
        v_fmac_f32 v152, v24, v226
        v_fmac_f32 v153, v25, v226
        v_fmac_f32 v154, v26, v226
        v_fmac_f32 v155, v27, v226
        v_fmac_f32 v156, v28, v226
        v_fmac_f32 v157, v29, v226
        v_fmac_f32 v158, v30, v226
        v_fmac_f32 v159, v31, v226
        v_fmac_f32 v160, v32, v226
        v_fmac_f32 v161, v33, v226
        v_fmac_f32 v162, v34, v226
        v_fmac_f32 v163, v35, v226
        v_fmac_f32 v164, v36, v226
        v_fmac_f32 v165, v37, v226
        v_fmac_f32 v166, v38, v226
        v_fmac_f32 v167, v39, v226
        s_mov_b32 exec_lo, s35
.Lslot_sums2_2:
        s_cmp_le_u32 s84, 12
        s_cbranch_scc1 .Lslot_sums3_2
        v_add_u32 v250, 25722880, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v214, v247
        v_cmp_neq_f32_e64 s34, 0, v215
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v227
        v_fmac_f32 v137, v9, v227
        v_fmac_f32 v138, v10, v227
        v_fmac_f32 v139, v11, v227
        v_fmac_f32 v140, v12, v227
        v_fmac_f32 v141, v13, v227
        v_fmac_f32 v142, v14, v227
        v_fmac_f32 v143, v15, v227
        v_fmac_f32 v144, v16, v227
        v_fmac_f32 v145, v17, v227
        v_fmac_f32 v146, v18, v227
        v_fmac_f32 v147, v19, v227
        v_fmac_f32 v148, v20, v227
        v_fmac_f32 v149, v21, v227
        v_fmac_f32 v150, v22, v227
        v_fmac_f32 v151, v23, v227
        v_fmac_f32 v152, v24, v227
        v_fmac_f32 v153, v25, v227
        v_fmac_f32 v154, v26, v227
        v_fmac_f32 v155, v27, v227
        v_fmac_f32 v156, v28, v227
        v_fmac_f32 v157, v29, v227
        v_fmac_f32 v158, v30, v227
        v_fmac_f32 v159, v31, v227
        v_fmac_f32 v160, v32, v227
        v_fmac_f32 v161, v33, v227
        v_fmac_f32 v162, v34, v227
        v_fmac_f32 v163, v35, v227
        v_fmac_f32 v164, v36, v227
        v_fmac_f32 v165, v37, v227
        v_fmac_f32 v166, v38, v227
        v_fmac_f32 v167, v39, v227
        s_mov_b32 exec_lo, s35
.Lslot_sums3_2:
        s_cmp_le_u32 s84, 16
        s_cbranch_scc1 .Lslot_sums4_2
        v_add_u32 v250, 34111488, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v216, v247
        v_cmp_neq_f32_e64 s34, 0, v217
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v228
        v_fmac_f32 v137, v9, v228
        v_fmac_f32 v138, v10, v228
        v_fmac_f32 v139, v11, v228
        v_fmac_f32 v140, v12, v228
        v_fmac_f32 v141, v13, v228
        v_fmac_f32 v142, v14, v228
        v_fmac_f32 v143, v15, v228
        v_fmac_f32 v144, v16, v228
        v_fmac_f32 v145, v17, v228
        v_fmac_f32 v146, v18, v228
        v_fmac_f32 v147, v19, v228
        v_fmac_f32 v148, v20, v228
        v_fmac_f32 v149, v21, v228
        v_fmac_f32 v150, v22, v228
        v_fmac_f32 v151, v23, v228
        v_fmac_f32 v152, v24, v228
        v_fmac_f32 v153, v25, v228
        v_fmac_f32 v154, v26, v228
        v_fmac_f32 v155, v27, v228
        v_fmac_f32 v156, v28, v228
        v_fmac_f32 v157, v29, v228
        v_fmac_f32 v158, v30, v228
        v_fmac_f32 v159, v31, v228
        v_fmac_f32 v160, v32, v228
        v_fmac_f32 v161, v33, v228
        v_fmac_f32 v162, v34, v228
        v_fmac_f32 v163, v35, v228
        v_fmac_f32 v164, v36, v228
        v_fmac_f32 v165, v37, v228
        v_fmac_f32 v166, v38, v228
        v_fmac_f32 v167, v39, v228
        s_mov_b32 exec_lo, s35
.Lslot_sums4_2:
        s_cmp_le_u32 s84, 20
        s_cbranch_scc1 .Lslot_sums5_2
        v_add_u32 v250, 42500096, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v218, v247
        v_cmp_neq_f32_e64 s34, 0, v219
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v229
        v_fmac_f32 v137, v9, v229
        v_fmac_f32 v138, v10, v229
        v_fmac_f32 v139, v11, v229
        v_fmac_f32 v140, v12, v229
        v_fmac_f32 v141, v13, v229
        v_fmac_f32 v142, v14, v229
        v_fmac_f32 v143, v15, v229
        v_fmac_f32 v144, v16, v229
        v_fmac_f32 v145, v17, v229
        v_fmac_f32 v146, v18, v229
        v_fmac_f32 v147, v19, v229
        v_fmac_f32 v148, v20, v229
        v_fmac_f32 v149, v21, v229
        v_fmac_f32 v150, v22, v229
        v_fmac_f32 v151, v23, v229
        v_fmac_f32 v152, v24, v229
        v_fmac_f32 v153, v25, v229
        v_fmac_f32 v154, v26, v229
        v_fmac_f32 v155, v27, v229
        v_fmac_f32 v156, v28, v229
        v_fmac_f32 v157, v29, v229
        v_fmac_f32 v158, v30, v229
        v_fmac_f32 v159, v31, v229
        v_fmac_f32 v160, v32, v229
        v_fmac_f32 v161, v33, v229
        v_fmac_f32 v162, v34, v229
        v_fmac_f32 v163, v35, v229
        v_fmac_f32 v164, v36, v229
        v_fmac_f32 v165, v37, v229
        v_fmac_f32 v166, v38, v229
        v_fmac_f32 v167, v39, v229
        s_mov_b32 exec_lo, s35
.Lslot_sums5_2:
        s_cmp_le_u32 s84, 24
        s_cbranch_scc1 .Lslot_sums6_2
        v_add_u32 v250, 50888704, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v220, v247
        v_cmp_neq_f32_e64 s34, 0, v221
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v230
        v_fmac_f32 v137, v9, v230
        v_fmac_f32 v138, v10, v230
        v_fmac_f32 v139, v11, v230
        v_fmac_f32 v140, v12, v230
        v_fmac_f32 v141, v13, v230
        v_fmac_f32 v142, v14, v230
        v_fmac_f32 v143, v15, v230
        v_fmac_f32 v144, v16, v230
        v_fmac_f32 v145, v17, v230
        v_fmac_f32 v146, v18, v230
        v_fmac_f32 v147, v19, v230
        v_fmac_f32 v148, v20, v230
        v_fmac_f32 v149, v21, v230
        v_fmac_f32 v150, v22, v230
        v_fmac_f32 v151, v23, v230
        v_fmac_f32 v152, v24, v230
        v_fmac_f32 v153, v25, v230
        v_fmac_f32 v154, v26, v230
        v_fmac_f32 v155, v27, v230
        v_fmac_f32 v156, v28, v230
        v_fmac_f32 v157, v29, v230
        v_fmac_f32 v158, v30, v230
        v_fmac_f32 v159, v31, v230
        v_fmac_f32 v160, v32, v230
        v_fmac_f32 v161, v33, v230
        v_fmac_f32 v162, v34, v230
        v_fmac_f32 v163, v35, v230
        v_fmac_f32 v164, v36, v230
        v_fmac_f32 v165, v37, v230
        v_fmac_f32 v166, v38, v230
        v_fmac_f32 v167, v39, v230
        s_mov_b32 exec_lo, s35
.Lslot_sums6_2:
        s_cmp_le_u32 s84, 28
        s_cbranch_scc1 .Lslot_sums7_2
        v_add_u32 v250, 59277312, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:528 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:576 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:592 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:640 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:656 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:704 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:720 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v222, v247
        v_cmp_neq_f32_e64 s34, 0, v223
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v136, v8, v231
        v_fmac_f32 v137, v9, v231
        v_fmac_f32 v138, v10, v231
        v_fmac_f32 v139, v11, v231
        v_fmac_f32 v140, v12, v231
        v_fmac_f32 v141, v13, v231
        v_fmac_f32 v142, v14, v231
        v_fmac_f32 v143, v15, v231
        v_fmac_f32 v144, v16, v231
        v_fmac_f32 v145, v17, v231
        v_fmac_f32 v146, v18, v231
        v_fmac_f32 v147, v19, v231
        v_fmac_f32 v148, v20, v231
        v_fmac_f32 v149, v21, v231
        v_fmac_f32 v150, v22, v231
        v_fmac_f32 v151, v23, v231
        v_fmac_f32 v152, v24, v231
        v_fmac_f32 v153, v25, v231
        v_fmac_f32 v154, v26, v231
        v_fmac_f32 v155, v27, v231
        v_fmac_f32 v156, v28, v231
        v_fmac_f32 v157, v29, v231
        v_fmac_f32 v158, v30, v231
        v_fmac_f32 v159, v31, v231
        v_fmac_f32 v160, v32, v231
        v_fmac_f32 v161, v33, v231
        v_fmac_f32 v162, v34, v231
        v_fmac_f32 v163, v35, v231
        v_fmac_f32 v164, v36, v231
        v_fmac_f32 v165, v37, v231
        v_fmac_f32 v166, v38, v231
        v_fmac_f32 v167, v39, v231
        s_mov_b32 exec_lo, s35
.Lslot_sums7_2:
        // the sums' chunk 3
        v_add_u32 v250, 557056, v242
        global_load_dwordx4 v[168:171], v250, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[172:175], v250, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[176:179], v250, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[180:183], v250, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[184:187], v250, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[188:191], v250, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[192:195], v250, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[196:199], v250, s[70:71] offset:976 scope:SCOPE_DEV
        v_add_u32 v251, 8945664, v242
        global_load_dwordx4 v[8:11], v251, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v251, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v251, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v251, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v251, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v251, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v251, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v251, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mul_f32 v168, v168, v224
        v_fmac_f32 v168, v8, v225
        v_mul_f32 v169, v169, v224
        v_fmac_f32 v169, v9, v225
        v_mul_f32 v170, v170, v224
        v_fmac_f32 v170, v10, v225
        v_mul_f32 v171, v171, v224
        v_fmac_f32 v171, v11, v225
        v_mul_f32 v172, v172, v224
        v_fmac_f32 v172, v12, v225
        v_mul_f32 v173, v173, v224
        v_fmac_f32 v173, v13, v225
        v_mul_f32 v174, v174, v224
        v_fmac_f32 v174, v14, v225
        v_mul_f32 v175, v175, v224
        v_fmac_f32 v175, v15, v225
        v_mul_f32 v176, v176, v224
        v_fmac_f32 v176, v16, v225
        v_mul_f32 v177, v177, v224
        v_fmac_f32 v177, v17, v225
        v_mul_f32 v178, v178, v224
        v_fmac_f32 v178, v18, v225
        v_mul_f32 v179, v179, v224
        v_fmac_f32 v179, v19, v225
        v_mul_f32 v180, v180, v224
        v_fmac_f32 v180, v20, v225
        v_mul_f32 v181, v181, v224
        v_fmac_f32 v181, v21, v225
        v_mul_f32 v182, v182, v224
        v_fmac_f32 v182, v22, v225
        v_mul_f32 v183, v183, v224
        v_fmac_f32 v183, v23, v225
        v_mul_f32 v184, v184, v224
        v_fmac_f32 v184, v24, v225
        v_mul_f32 v185, v185, v224
        v_fmac_f32 v185, v25, v225
        v_mul_f32 v186, v186, v224
        v_fmac_f32 v186, v26, v225
        v_mul_f32 v187, v187, v224
        v_fmac_f32 v187, v27, v225
        v_mul_f32 v188, v188, v224
        v_fmac_f32 v188, v28, v225
        v_mul_f32 v189, v189, v224
        v_fmac_f32 v189, v29, v225
        v_mul_f32 v190, v190, v224
        v_fmac_f32 v190, v30, v225
        v_mul_f32 v191, v191, v224
        v_fmac_f32 v191, v31, v225
        v_mul_f32 v192, v192, v224
        v_fmac_f32 v192, v32, v225
        v_mul_f32 v193, v193, v224
        v_fmac_f32 v193, v33, v225
        v_mul_f32 v194, v194, v224
        v_fmac_f32 v194, v34, v225
        v_mul_f32 v195, v195, v224
        v_fmac_f32 v195, v35, v225
        v_mul_f32 v196, v196, v224
        v_fmac_f32 v196, v36, v225
        v_mul_f32 v197, v197, v224
        v_fmac_f32 v197, v37, v225
        v_mul_f32 v198, v198, v224
        v_fmac_f32 v198, v38, v225
        v_mul_f32 v199, v199, v224
        v_fmac_f32 v199, v39, v225
        s_cmp_le_u32 s84, 8
        s_cbranch_scc1 .Lslot_sums2_3
        v_add_u32 v250, 17334272, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v212, v247
        v_cmp_neq_f32_e64 s34, 0, v213
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v168, v8, v226
        v_fmac_f32 v169, v9, v226
        v_fmac_f32 v170, v10, v226
        v_fmac_f32 v171, v11, v226
        v_fmac_f32 v172, v12, v226
        v_fmac_f32 v173, v13, v226
        v_fmac_f32 v174, v14, v226
        v_fmac_f32 v175, v15, v226
        v_fmac_f32 v176, v16, v226
        v_fmac_f32 v177, v17, v226
        v_fmac_f32 v178, v18, v226
        v_fmac_f32 v179, v19, v226
        v_fmac_f32 v180, v20, v226
        v_fmac_f32 v181, v21, v226
        v_fmac_f32 v182, v22, v226
        v_fmac_f32 v183, v23, v226
        v_fmac_f32 v184, v24, v226
        v_fmac_f32 v185, v25, v226
        v_fmac_f32 v186, v26, v226
        v_fmac_f32 v187, v27, v226
        v_fmac_f32 v188, v28, v226
        v_fmac_f32 v189, v29, v226
        v_fmac_f32 v190, v30, v226
        v_fmac_f32 v191, v31, v226
        v_fmac_f32 v192, v32, v226
        v_fmac_f32 v193, v33, v226
        v_fmac_f32 v194, v34, v226
        v_fmac_f32 v195, v35, v226
        v_fmac_f32 v196, v36, v226
        v_fmac_f32 v197, v37, v226
        v_fmac_f32 v198, v38, v226
        v_fmac_f32 v199, v39, v226
        s_mov_b32 exec_lo, s35
.Lslot_sums2_3:
        s_cmp_le_u32 s84, 12
        s_cbranch_scc1 .Lslot_sums3_3
        v_add_u32 v250, 25722880, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v214, v247
        v_cmp_neq_f32_e64 s34, 0, v215
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v168, v8, v227
        v_fmac_f32 v169, v9, v227
        v_fmac_f32 v170, v10, v227
        v_fmac_f32 v171, v11, v227
        v_fmac_f32 v172, v12, v227
        v_fmac_f32 v173, v13, v227
        v_fmac_f32 v174, v14, v227
        v_fmac_f32 v175, v15, v227
        v_fmac_f32 v176, v16, v227
        v_fmac_f32 v177, v17, v227
        v_fmac_f32 v178, v18, v227
        v_fmac_f32 v179, v19, v227
        v_fmac_f32 v180, v20, v227
        v_fmac_f32 v181, v21, v227
        v_fmac_f32 v182, v22, v227
        v_fmac_f32 v183, v23, v227
        v_fmac_f32 v184, v24, v227
        v_fmac_f32 v185, v25, v227
        v_fmac_f32 v186, v26, v227
        v_fmac_f32 v187, v27, v227
        v_fmac_f32 v188, v28, v227
        v_fmac_f32 v189, v29, v227
        v_fmac_f32 v190, v30, v227
        v_fmac_f32 v191, v31, v227
        v_fmac_f32 v192, v32, v227
        v_fmac_f32 v193, v33, v227
        v_fmac_f32 v194, v34, v227
        v_fmac_f32 v195, v35, v227
        v_fmac_f32 v196, v36, v227
        v_fmac_f32 v197, v37, v227
        v_fmac_f32 v198, v38, v227
        v_fmac_f32 v199, v39, v227
        s_mov_b32 exec_lo, s35
.Lslot_sums3_3:
        s_cmp_le_u32 s84, 16
        s_cbranch_scc1 .Lslot_sums4_3
        v_add_u32 v250, 34111488, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v216, v247
        v_cmp_neq_f32_e64 s34, 0, v217
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v168, v8, v228
        v_fmac_f32 v169, v9, v228
        v_fmac_f32 v170, v10, v228
        v_fmac_f32 v171, v11, v228
        v_fmac_f32 v172, v12, v228
        v_fmac_f32 v173, v13, v228
        v_fmac_f32 v174, v14, v228
        v_fmac_f32 v175, v15, v228
        v_fmac_f32 v176, v16, v228
        v_fmac_f32 v177, v17, v228
        v_fmac_f32 v178, v18, v228
        v_fmac_f32 v179, v19, v228
        v_fmac_f32 v180, v20, v228
        v_fmac_f32 v181, v21, v228
        v_fmac_f32 v182, v22, v228
        v_fmac_f32 v183, v23, v228
        v_fmac_f32 v184, v24, v228
        v_fmac_f32 v185, v25, v228
        v_fmac_f32 v186, v26, v228
        v_fmac_f32 v187, v27, v228
        v_fmac_f32 v188, v28, v228
        v_fmac_f32 v189, v29, v228
        v_fmac_f32 v190, v30, v228
        v_fmac_f32 v191, v31, v228
        v_fmac_f32 v192, v32, v228
        v_fmac_f32 v193, v33, v228
        v_fmac_f32 v194, v34, v228
        v_fmac_f32 v195, v35, v228
        v_fmac_f32 v196, v36, v228
        v_fmac_f32 v197, v37, v228
        v_fmac_f32 v198, v38, v228
        v_fmac_f32 v199, v39, v228
        s_mov_b32 exec_lo, s35
.Lslot_sums4_3:
        s_cmp_le_u32 s84, 20
        s_cbranch_scc1 .Lslot_sums5_3
        v_add_u32 v250, 42500096, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v218, v247
        v_cmp_neq_f32_e64 s34, 0, v219
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v168, v8, v229
        v_fmac_f32 v169, v9, v229
        v_fmac_f32 v170, v10, v229
        v_fmac_f32 v171, v11, v229
        v_fmac_f32 v172, v12, v229
        v_fmac_f32 v173, v13, v229
        v_fmac_f32 v174, v14, v229
        v_fmac_f32 v175, v15, v229
        v_fmac_f32 v176, v16, v229
        v_fmac_f32 v177, v17, v229
        v_fmac_f32 v178, v18, v229
        v_fmac_f32 v179, v19, v229
        v_fmac_f32 v180, v20, v229
        v_fmac_f32 v181, v21, v229
        v_fmac_f32 v182, v22, v229
        v_fmac_f32 v183, v23, v229
        v_fmac_f32 v184, v24, v229
        v_fmac_f32 v185, v25, v229
        v_fmac_f32 v186, v26, v229
        v_fmac_f32 v187, v27, v229
        v_fmac_f32 v188, v28, v229
        v_fmac_f32 v189, v29, v229
        v_fmac_f32 v190, v30, v229
        v_fmac_f32 v191, v31, v229
        v_fmac_f32 v192, v32, v229
        v_fmac_f32 v193, v33, v229
        v_fmac_f32 v194, v34, v229
        v_fmac_f32 v195, v35, v229
        v_fmac_f32 v196, v36, v229
        v_fmac_f32 v197, v37, v229
        v_fmac_f32 v198, v38, v229
        v_fmac_f32 v199, v39, v229
        s_mov_b32 exec_lo, s35
.Lslot_sums5_3:
        s_cmp_le_u32 s84, 24
        s_cbranch_scc1 .Lslot_sums6_3
        v_add_u32 v250, 50888704, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v220, v247
        v_cmp_neq_f32_e64 s34, 0, v221
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v168, v8, v230
        v_fmac_f32 v169, v9, v230
        v_fmac_f32 v170, v10, v230
        v_fmac_f32 v171, v11, v230
        v_fmac_f32 v172, v12, v230
        v_fmac_f32 v173, v13, v230
        v_fmac_f32 v174, v14, v230
        v_fmac_f32 v175, v15, v230
        v_fmac_f32 v176, v16, v230
        v_fmac_f32 v177, v17, v230
        v_fmac_f32 v178, v18, v230
        v_fmac_f32 v179, v19, v230
        v_fmac_f32 v180, v20, v230
        v_fmac_f32 v181, v21, v230
        v_fmac_f32 v182, v22, v230
        v_fmac_f32 v183, v23, v230
        v_fmac_f32 v184, v24, v230
        v_fmac_f32 v185, v25, v230
        v_fmac_f32 v186, v26, v230
        v_fmac_f32 v187, v27, v230
        v_fmac_f32 v188, v28, v230
        v_fmac_f32 v189, v29, v230
        v_fmac_f32 v190, v30, v230
        v_fmac_f32 v191, v31, v230
        v_fmac_f32 v192, v32, v230
        v_fmac_f32 v193, v33, v230
        v_fmac_f32 v194, v34, v230
        v_fmac_f32 v195, v35, v230
        v_fmac_f32 v196, v36, v230
        v_fmac_f32 v197, v37, v230
        v_fmac_f32 v198, v38, v230
        v_fmac_f32 v199, v39, v230
        s_mov_b32 exec_lo, s35
.Lslot_sums6_3:
        s_cmp_le_u32 s84, 28
        s_cbranch_scc1 .Lslot_sums7_3
        v_add_u32 v250, 59277312, v242
        global_load_dwordx4 v[8:11], v250, s[70:71] offset:768 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v250, s[70:71] offset:784 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v250, s[70:71] offset:832 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v250, s[70:71] offset:848 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v250, s[70:71] offset:896 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v250, s[70:71] offset:912 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v250, s[70:71] offset:960 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v250, s[70:71] offset:976 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e32 vcc_lo, v222, v247
        v_cmp_neq_f32_e64 s34, 0, v223
        s_or_b32 vcc_lo, vcc_lo, s34
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s35, vcc_lo
        v_fmac_f32 v168, v8, v231
        v_fmac_f32 v169, v9, v231
        v_fmac_f32 v170, v10, v231
        v_fmac_f32 v171, v11, v231
        v_fmac_f32 v172, v12, v231
        v_fmac_f32 v173, v13, v231
        v_fmac_f32 v174, v14, v231
        v_fmac_f32 v175, v15, v231
        v_fmac_f32 v176, v16, v231
        v_fmac_f32 v177, v17, v231
        v_fmac_f32 v178, v18, v231
        v_fmac_f32 v179, v19, v231
        v_fmac_f32 v180, v20, v231
        v_fmac_f32 v181, v21, v231
        v_fmac_f32 v182, v22, v231
        v_fmac_f32 v183, v23, v231
        v_fmac_f32 v184, v24, v231
        v_fmac_f32 v185, v25, v231
        v_fmac_f32 v186, v26, v231
        v_fmac_f32 v187, v27, v231
        v_fmac_f32 v188, v28, v231
        v_fmac_f32 v189, v29, v231
        v_fmac_f32 v190, v30, v231
        v_fmac_f32 v191, v31, v231
        v_fmac_f32 v192, v32, v231
        v_fmac_f32 v193, v33, v231
        v_fmac_f32 v194, v34, v231
        v_fmac_f32 v195, v35, v231
        v_fmac_f32 v196, v36, v231
        v_fmac_f32 v197, v37, v231
        v_fmac_f32 v198, v38, v231
        v_fmac_f32 v199, v39, v231
        s_mov_b32 exec_lo, s35
.Lslot_sums7_3:
        v_mov_b32 v240, v201
.Lspread_folded:
        // the output transposed back by the address rather than by a shuffle
        v_rcp_f32 v248, v241
        v_mul_f32 v72, v72, v248
        v_mul_f32 v73, v73, v248
        v_mul_f32 v74, v74, v248
        v_mul_f32 v75, v75, v248
        v_mul_f32 v76, v76, v248
        v_mul_f32 v77, v77, v248
        v_mul_f32 v78, v78, v248
        v_mul_f32 v79, v79, v248
        v_mul_f32 v80, v80, v248
        v_mul_f32 v81, v81, v248
        v_mul_f32 v82, v82, v248
        v_mul_f32 v83, v83, v248
        v_mul_f32 v84, v84, v248
        v_mul_f32 v85, v85, v248
        v_mul_f32 v86, v86, v248
        v_mul_f32 v87, v87, v248
        v_mul_f32 v88, v88, v248
        v_mul_f32 v89, v89, v248
        v_mul_f32 v90, v90, v248
        v_mul_f32 v91, v91, v248
        v_mul_f32 v92, v92, v248
        v_mul_f32 v93, v93, v248
        v_mul_f32 v94, v94, v248
        v_mul_f32 v95, v95, v248
        v_mul_f32 v96, v96, v248
        v_mul_f32 v97, v97, v248
        v_mul_f32 v98, v98, v248
        v_mul_f32 v99, v99, v248
        v_mul_f32 v100, v100, v248
        v_mul_f32 v101, v101, v248
        v_mul_f32 v102, v102, v248
        v_mul_f32 v103, v103, v248
        v_mul_f32 v104, v104, v248
        v_mul_f32 v105, v105, v248
        v_mul_f32 v106, v106, v248
        v_mul_f32 v107, v107, v248
        v_mul_f32 v108, v108, v248
        v_mul_f32 v109, v109, v248
        v_mul_f32 v110, v110, v248
        v_mul_f32 v111, v111, v248
        v_mul_f32 v112, v112, v248
        v_mul_f32 v113, v113, v248
        v_mul_f32 v114, v114, v248
        v_mul_f32 v115, v115, v248
        v_mul_f32 v116, v116, v248
        v_mul_f32 v117, v117, v248
        v_mul_f32 v118, v118, v248
        v_mul_f32 v119, v119, v248
        v_mul_f32 v120, v120, v248
        v_mul_f32 v121, v121, v248
        v_mul_f32 v122, v122, v248
        v_mul_f32 v123, v123, v248
        v_mul_f32 v124, v124, v248
        v_mul_f32 v125, v125, v248
        v_mul_f32 v126, v126, v248
        v_mul_f32 v127, v127, v248
        v_mul_f32 v128, v128, v248
        v_mul_f32 v129, v129, v248
        v_mul_f32 v130, v130, v248
        v_mul_f32 v131, v131, v248
        v_mul_f32 v132, v132, v248
        v_mul_f32 v133, v133, v248
        v_mul_f32 v134, v134, v248
        v_mul_f32 v135, v135, v248
        v_mul_f32 v136, v136, v248
        v_mul_f32 v137, v137, v248
        v_mul_f32 v138, v138, v248
        v_mul_f32 v139, v139, v248
        v_mul_f32 v140, v140, v248
        v_mul_f32 v141, v141, v248
        v_mul_f32 v142, v142, v248
        v_mul_f32 v143, v143, v248
        v_mul_f32 v144, v144, v248
        v_mul_f32 v145, v145, v248
        v_mul_f32 v146, v146, v248
        v_mul_f32 v147, v147, v248
        v_mul_f32 v148, v148, v248
        v_mul_f32 v149, v149, v248
        v_mul_f32 v150, v150, v248
        v_mul_f32 v151, v151, v248
        v_mul_f32 v152, v152, v248
        v_mul_f32 v153, v153, v248
        v_mul_f32 v154, v154, v248
        v_mul_f32 v155, v155, v248
        v_mul_f32 v156, v156, v248
        v_mul_f32 v157, v157, v248
        v_mul_f32 v158, v158, v248
        v_mul_f32 v159, v159, v248
        v_mul_f32 v160, v160, v248
        v_mul_f32 v161, v161, v248
        v_mul_f32 v162, v162, v248
        v_mul_f32 v163, v163, v248
        v_mul_f32 v164, v164, v248
        v_mul_f32 v165, v165, v248
        v_mul_f32 v166, v166, v248
        v_mul_f32 v167, v167, v248
        v_mul_f32 v168, v168, v248
        v_mul_f32 v169, v169, v248
        v_mul_f32 v170, v170, v248
        v_mul_f32 v171, v171, v248
        v_mul_f32 v172, v172, v248
        v_mul_f32 v173, v173, v248
        v_mul_f32 v174, v174, v248
        v_mul_f32 v175, v175, v248
        v_mul_f32 v176, v176, v248
        v_mul_f32 v177, v177, v248
        v_mul_f32 v178, v178, v248
        v_mul_f32 v179, v179, v248
        v_mul_f32 v180, v180, v248
        v_mul_f32 v181, v181, v248
        v_mul_f32 v182, v182, v248
        v_mul_f32 v183, v183, v248
        v_mul_f32 v184, v184, v248
        v_mul_f32 v185, v185, v248
        v_mul_f32 v186, v186, v248
        v_mul_f32 v187, v187, v248
        v_mul_f32 v188, v188, v248
        v_mul_f32 v189, v189, v248
        v_mul_f32 v190, v190, v248
        v_mul_f32 v191, v191, v248
        v_mul_f32 v192, v192, v248
        v_mul_f32 v193, v193, v248
        v_mul_f32 v194, v194, v248
        v_mul_f32 v195, v195, v248
        v_mul_f32 v196, v196, v248
        v_mul_f32 v197, v197, v248
        v_mul_f32 v198, v198, v248
        v_mul_f32 v199, v199, v248
        // a row past the last token of the chunk is computed and not stored
        v_lshrrev_b32 v248, 4, v2
        v_add_u32 v248, s21, v248
        v_cmp_gt_u32_e32 vcc_lo, s16, v248
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        v_mul_u32_u24 v244, 8192, v248
        v_add_u32 v244, s23, v244
        v_and_b32 v248, 15, v2
        v_mad_u32_u24 v244, v248, 512, v244
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v244, v248, v244
        v_lshlrev_b32 v244, 2, v244
        global_store_dwordx4 v244, v[72:75], s[4:5] offset:0
        global_store_dwordx4 v244, v[76:79], s[4:5] offset:16
        global_store_dwordx4 v244, v[80:83], s[4:5] offset:64
        global_store_dwordx4 v244, v[84:87], s[4:5] offset:80
        global_store_dwordx4 v244, v[88:91], s[4:5] offset:128
        global_store_dwordx4 v244, v[92:95], s[4:5] offset:144
        global_store_dwordx4 v244, v[96:99], s[4:5] offset:192
        global_store_dwordx4 v244, v[100:103], s[4:5] offset:208
        global_store_dwordx4 v244, v[104:107], s[4:5] offset:256
        global_store_dwordx4 v244, v[108:111], s[4:5] offset:272
        global_store_dwordx4 v244, v[112:115], s[4:5] offset:320
        global_store_dwordx4 v244, v[116:119], s[4:5] offset:336
        global_store_dwordx4 v244, v[120:123], s[4:5] offset:384
        global_store_dwordx4 v244, v[124:127], s[4:5] offset:400
        global_store_dwordx4 v244, v[128:131], s[4:5] offset:448
        global_store_dwordx4 v244, v[132:135], s[4:5] offset:464
        global_store_dwordx4 v244, v[136:139], s[4:5] offset:512
        global_store_dwordx4 v244, v[140:143], s[4:5] offset:528
        global_store_dwordx4 v244, v[144:147], s[4:5] offset:576
        global_store_dwordx4 v244, v[148:151], s[4:5] offset:592
        global_store_dwordx4 v244, v[152:155], s[4:5] offset:640
        global_store_dwordx4 v244, v[156:159], s[4:5] offset:656
        global_store_dwordx4 v244, v[160:163], s[4:5] offset:704
        global_store_dwordx4 v244, v[164:167], s[4:5] offset:720
        global_store_dwordx4 v244, v[168:171], s[4:5] offset:768
        global_store_dwordx4 v244, v[172:175], s[4:5] offset:784
        global_store_dwordx4 v244, v[176:179], s[4:5] offset:832
        global_store_dwordx4 v244, v[180:183], s[4:5] offset:848
        global_store_dwordx4 v244, v[184:187], s[4:5] offset:896
        global_store_dwordx4 v244, v[188:191], s[4:5] offset:912
        global_store_dwordx4 v244, v[192:195], s[4:5] offset:960
        global_store_dwordx4 v244, v[196:199], s[4:5] offset:976
        // the products' tile of the stored rows, where the seat's record names one
        s_load_dwordx2 s[64:65], s[0:1], 0x28
        s_load_dword s66, s[0:1], 0x3c
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[64:65], 0
        s_cbranch_scc1 .Ltiled
        // row t's place: (t >> 4) · 32 W + (t & 15) · 16; this lane's eight columns c (a multiple of
        // eight): (c >> 7) · 4096 + ((c >> 4) & 7) · 512 + ((c >> 3) & 1) · 256
        v_lshrrev_b32 v200, 4, v2
        v_add_u32 v200, s21, v200
        v_add_u32 v200, s66, v200
        v_lshrrev_b32 v201, 4, v200
        v_mul_u32_u24 v201, 262144, v201
        v_and_b32 v200, 15, v200
        v_lshl_add_u32 v200, v200, 4, v201
        v_lshl_add_u32 v200, v3, 8, v200
        // the head's first column s23, a multiple of 128: 32 bytes a column
        s_lshl_b32 s67, s23, 5
        s_wait_alu 0xfffe
        v_add_u32 v200, s67, v200
        v_and_b32 v201, 15, v2
        v_mad_u32_u24 v200, v201, 16384, v200
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v72
        v_cvt_f16_f32 v209, v74
        v_cvt_f16_f32 v210, v73
        v_cvt_f16_f32 v211, v75
        v_cvt_f16_f32 v212, v76
        v_cvt_f16_f32 v213, v78
        v_cvt_f16_f32 v214, v77
        v_cvt_f16_f32 v215, v79
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:0
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v80
        v_cvt_f16_f32 v209, v82
        v_cvt_f16_f32 v210, v81
        v_cvt_f16_f32 v211, v83
        v_cvt_f16_f32 v212, v84
        v_cvt_f16_f32 v213, v86
        v_cvt_f16_f32 v214, v85
        v_cvt_f16_f32 v215, v87
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:512
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v88
        v_cvt_f16_f32 v209, v90
        v_cvt_f16_f32 v210, v89
        v_cvt_f16_f32 v211, v91
        v_cvt_f16_f32 v212, v92
        v_cvt_f16_f32 v213, v94
        v_cvt_f16_f32 v214, v93
        v_cvt_f16_f32 v215, v95
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:1024
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v96
        v_cvt_f16_f32 v209, v98
        v_cvt_f16_f32 v210, v97
        v_cvt_f16_f32 v211, v99
        v_cvt_f16_f32 v212, v100
        v_cvt_f16_f32 v213, v102
        v_cvt_f16_f32 v214, v101
        v_cvt_f16_f32 v215, v103
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:1536
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v104
        v_cvt_f16_f32 v209, v106
        v_cvt_f16_f32 v210, v105
        v_cvt_f16_f32 v211, v107
        v_cvt_f16_f32 v212, v108
        v_cvt_f16_f32 v213, v110
        v_cvt_f16_f32 v214, v109
        v_cvt_f16_f32 v215, v111
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:2048
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v112
        v_cvt_f16_f32 v209, v114
        v_cvt_f16_f32 v210, v113
        v_cvt_f16_f32 v211, v115
        v_cvt_f16_f32 v212, v116
        v_cvt_f16_f32 v213, v118
        v_cvt_f16_f32 v214, v117
        v_cvt_f16_f32 v215, v119
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:2560
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v120
        v_cvt_f16_f32 v209, v122
        v_cvt_f16_f32 v210, v121
        v_cvt_f16_f32 v211, v123
        v_cvt_f16_f32 v212, v124
        v_cvt_f16_f32 v213, v126
        v_cvt_f16_f32 v214, v125
        v_cvt_f16_f32 v215, v127
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:3072
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v128
        v_cvt_f16_f32 v209, v130
        v_cvt_f16_f32 v210, v129
        v_cvt_f16_f32 v211, v131
        v_cvt_f16_f32 v212, v132
        v_cvt_f16_f32 v213, v134
        v_cvt_f16_f32 v214, v133
        v_cvt_f16_f32 v215, v135
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:3584
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v136
        v_cvt_f16_f32 v209, v138
        v_cvt_f16_f32 v210, v137
        v_cvt_f16_f32 v211, v139
        v_cvt_f16_f32 v212, v140
        v_cvt_f16_f32 v213, v142
        v_cvt_f16_f32 v214, v141
        v_cvt_f16_f32 v215, v143
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:4096
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v144
        v_cvt_f16_f32 v209, v146
        v_cvt_f16_f32 v210, v145
        v_cvt_f16_f32 v211, v147
        v_cvt_f16_f32 v212, v148
        v_cvt_f16_f32 v213, v150
        v_cvt_f16_f32 v214, v149
        v_cvt_f16_f32 v215, v151
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:4608
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v152
        v_cvt_f16_f32 v209, v154
        v_cvt_f16_f32 v210, v153
        v_cvt_f16_f32 v211, v155
        v_cvt_f16_f32 v212, v156
        v_cvt_f16_f32 v213, v158
        v_cvt_f16_f32 v214, v157
        v_cvt_f16_f32 v215, v159
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:5120
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v160
        v_cvt_f16_f32 v209, v162
        v_cvt_f16_f32 v210, v161
        v_cvt_f16_f32 v211, v163
        v_cvt_f16_f32 v212, v164
        v_cvt_f16_f32 v213, v166
        v_cvt_f16_f32 v214, v165
        v_cvt_f16_f32 v215, v167
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:5632
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v168
        v_cvt_f16_f32 v209, v170
        v_cvt_f16_f32 v210, v169
        v_cvt_f16_f32 v211, v171
        v_cvt_f16_f32 v212, v172
        v_cvt_f16_f32 v213, v174
        v_cvt_f16_f32 v214, v173
        v_cvt_f16_f32 v215, v175
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:6144
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v176
        v_cvt_f16_f32 v209, v178
        v_cvt_f16_f32 v210, v177
        v_cvt_f16_f32 v211, v179
        v_cvt_f16_f32 v212, v180
        v_cvt_f16_f32 v213, v182
        v_cvt_f16_f32 v214, v181
        v_cvt_f16_f32 v215, v183
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:6656
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v184
        v_cvt_f16_f32 v209, v186
        v_cvt_f16_f32 v210, v185
        v_cvt_f16_f32 v211, v187
        v_cvt_f16_f32 v212, v188
        v_cvt_f16_f32 v213, v190
        v_cvt_f16_f32 v214, v189
        v_cvt_f16_f32 v215, v191
        v_pack_b32_f16 v216, v208, v209
        v_pack_b32_f16 v217, v210, v211
        v_pack_b32_f16 v218, v212, v213
        v_pack_b32_f16 v219, v214, v215
        global_store_dwordx4 v200, v[216:219], s[64:65] offset:7168
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v208, v192
        v_cvt_f16_f32 v209, v194
        v_cvt_f16_f32 v210, v193
        v_cvt_f16_f32 v211, v195
        v_cvt_f16_f32 v212, v196
        v_cvt_f16_f32 v213, v198
        v_cvt_f16_f32 v214, v197
        v_cvt_f16_f32 v215, v199
        v_pack_b32_f16 v220, v208, v209
        v_pack_b32_f16 v221, v210, v211
        v_pack_b32_f16 v222, v212, v213
        v_pack_b32_f16 v223, v214, v215
        global_store_dwordx4 v200, v[220:223], s[64:65] offset:7680
.Ltiled:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
