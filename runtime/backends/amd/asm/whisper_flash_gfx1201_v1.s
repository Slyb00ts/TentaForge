// =============================================================================
// File: whisper_flash_gfx1201_v1.s
// Description: gfx1201 Whisper encoder bidirectional attention of 32 queries and one 64-wide head a single-wave workgroup on v_wmma_f32_16x16x16_f16: scores, online softmax and weighted values over sixteen-key tiles, in key order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_flash_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // s12 positions, s13 d, s14 padded keys, s15 heads, s16 scale log2 e, s17 groups
        s_mov_b32 s28, ttmp9
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v2, s17
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v4
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s17, v2
        v_sub_u32 v3, v4, v3
        v_cmp_ge_u32 vcc_lo, v3, s17
        v_mov_b32 v4, s17
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v3, v3, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v2, v2, v4
        v_readfirstlane_b32 s18, v2
        v_readfirstlane_b32 s19, v3
        // s18 head, s19 group; s20 the first query
        s_mul_i32 s20, s19, 32
        // the head's columns of q, k and out: 64 head elements, 128 bytes
        s_lshl_b32 s21, s18, 7
        s_add_u32 s4, s4, s21
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s21
        s_addc_u32 s7, s7, 0
        s_add_u32 s10, s10, s21
        s_addc_u32 s11, s11, 0
        // the head's rows of vt: 64 head rows of the padded keys
        s_mul_i32 s21, s18, s14
        s_lshl_b32 s21, s21, 7
        s_add_u32 s8, s8, s21
        s_addc_u32 s9, s9, 0
        s_lshl_b32 s22, s13, 1
        // s22 a row of q, k or out in bytes; s23 sixteen rows; s24 a vt row in bytes
        s_lshl_b32 s23, s13, 5
        s_lshl_b32 s24, s14, 1
        s_mov_b32 s26, 0x76543210
        s_mov_b32 s27, 0xfedcba98
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        v_lshlrev_b32 v7, 4, v2
        // v3 a lane's query row offset in the first tile, v4 its key row offset, v5 .. the
        // value offsets of its four dimension tiles
        v_add_u32 v3, s20, v1
        v_mul_lo_u32 v3, v3, s22
        v_add_u32 v3, v3, v7
        v_mul_lo_u32 v4, v1, s22
        v_add_u32 v4, v4, v7
        global_load_dwordx4 v[8:11], v3, s[4:5] offset:0
        global_load_dwordx4 v[12:15], v3, s[4:5] offset:32
        global_load_dwordx4 v[16:19], v3, s[4:5] offset:64
        global_load_dwordx4 v[20:23], v3, s[4:5] offset:96
        v_add_u32 v3, s23, v3
        global_load_dwordx4 v[24:27], v3, s[4:5] offset:0
        global_load_dwordx4 v[28:31], v3, s[4:5] offset:32
        global_load_dwordx4 v[32:35], v3, s[4:5] offset:64
        global_load_dwordx4 v[36:39], v3, s[4:5] offset:96
        v_add_u32 v202, 0, v1
        v_mul_lo_u32 v202, v202, s24
        v_add_u32 v202, v202, v7
        v_add_u32 v203, 16, v1
        v_mul_lo_u32 v203, v203, s24
        v_add_u32 v203, v203, v7
        v_add_u32 v204, 32, v1
        v_mul_lo_u32 v204, v204, s24
        v_add_u32 v204, v204, v7
        v_add_u32 v205, 48, v1
        v_mul_lo_u32 v205, v205, s24
        v_add_u32 v205, v205, v7
        v_mov_b32 v192, 0xff800000
        v_mov_b32 v194, 0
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
        v_mov_b32 v193, 0xff800000
        v_mov_b32 v195, 0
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
        // s25 the key tiles left, s29 the first key of the tile being computed
        s_add_u32 s25, s12, 15
        s_wait_alu 0xfffe
        s_lshr_b32 s25, s25, 4
        s_mov_b32 s29, 0
        global_load_dwordx4 v[40:43], v4, s[6:7] offset:0
        global_load_dwordx4 v[44:47], v4, s[6:7] offset:32
        global_load_dwordx4 v[48:51], v4, s[6:7] offset:64
        global_load_dwordx4 v[52:55], v4, s[6:7] offset:96
        global_load_dwordx4 v[72:75], v202, s[8:9]
        global_load_dwordx4 v[76:79], v203, s[8:9]
        global_load_dwordx4 v[80:83], v204, s[8:9]
        global_load_dwordx4 v[84:87], v205, s[8:9]
        // the next tile: sixteen key rows of k, sixteen keys of vt
        s_add_u32 s6, s6, s23
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 32
        s_addc_u32 s9, s9, 0
.Ltile_a:
        s_wait_alu 0xfffe
        s_sub_u32 s25, s25, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s25, 0
        s_cbranch_scc1 .Llast_a
        global_load_dwordx4 v[56:59], v4, s[6:7] offset:0
        global_load_dwordx4 v[60:63], v4, s[6:7] offset:32
        global_load_dwordx4 v[64:67], v4, s[6:7] offset:64
        global_load_dwordx4 v[68:71], v4, s[6:7] offset:96
        global_load_dwordx4 v[88:91], v202, s[8:9]
        global_load_dwordx4 v[92:95], v203, s[8:9]
        global_load_dwordx4 v[96:99], v204, s[8:9]
        global_load_dwordx4 v[100:103], v205, s[8:9]
        // the next tile: sixteen key rows of k, sixteen keys of vt
        s_add_u32 s6, s6, s23
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 32
        s_addc_u32 s9, s9, 0
        s_wait_loadcnt 0x8
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[8:11], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[12:15], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[48:51], v[16:19], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[20:23], v[104:111]
        v_mul_f32 v104, s16, v104
        v_mul_f32 v105, s16, v105
        v_mul_f32 v106, s16, v106
        v_mul_f32 v107, s16, v107
        v_mul_f32 v108, s16, v108
        v_mul_f32 v109, s16, v109
        v_mul_f32 v110, s16, v110
        v_mul_f32 v111, s16, v111
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[24:27], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[28:31], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[32:35], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[36:39], v[112:119]
        v_mul_f32 v112, s16, v112
        v_mul_f32 v113, s16, v113
        v_mul_f32 v114, s16, v114
        v_mul_f32 v115, s16, v115
        v_mul_f32 v116, s16, v116
        v_mul_f32 v117, s16, v117
        v_mul_f32 v118, s16, v118
        v_mul_f32 v119, s16, v119
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_a
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, 0xff800000, v104, vcc_lo
        v_cndmask_b32 v112, 0xff800000, v112, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, 0xff800000, v105, vcc_lo
        v_cndmask_b32 v113, 0xff800000, v113, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, 0xff800000, v106, vcc_lo
        v_cndmask_b32 v114, 0xff800000, v114, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0xff800000, v107, vcc_lo
        v_cndmask_b32 v115, 0xff800000, v115, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, 0xff800000, v108, vcc_lo
        v_cndmask_b32 v116, 0xff800000, v116, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, 0xff800000, v109, vcc_lo
        v_cndmask_b32 v117, 0xff800000, v117, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, 0xff800000, v110, vcc_lo
        v_cndmask_b32 v118, 0xff800000, v118, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0xff800000, v111, vcc_lo
        v_cndmask_b32 v119, 0xff800000, v119, vcc_lo
.Lunmasked_a:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v104, v105
        v_max_num_f32 v196, v196, v106
        v_max_num_f32 v196, v196, v107
        v_max_num_f32 v196, v196, v108
        v_max_num_f32 v196, v196, v109
        v_max_num_f32 v196, v196, v110
        v_max_num_f32 v196, v196, v111
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v192, v196
        v_sub_f32 v197, v192, v196
        v_exp_f32 v197, v197
        v_mov_b32 v192, v196
        v_sub_f32 v104, v104, v192
        v_exp_f32 v104, v104
        v_sub_f32 v105, v105, v192
        v_exp_f32 v105, v105
        v_sub_f32 v106, v106, v192
        v_exp_f32 v106, v106
        v_sub_f32 v107, v107, v192
        v_exp_f32 v107, v107
        v_sub_f32 v108, v108, v192
        v_exp_f32 v108, v108
        v_sub_f32 v109, v109, v192
        v_exp_f32 v109, v109
        v_sub_f32 v110, v110, v192
        v_exp_f32 v110, v110
        v_sub_f32 v111, v111, v192
        v_exp_f32 v111, v111
        v_add_f32 v198, v104, v105
        v_add_f32 v198, v198, v106
        v_add_f32 v198, v198, v107
        v_add_f32 v198, v198, v108
        v_add_f32 v198, v198, v109
        v_add_f32 v198, v198, v110
        v_add_f32 v198, v198, v111
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v194, v194, v197, v198
        v_mul_f32 v120, v120, v197
        v_mul_f32 v121, v121, v197
        v_mul_f32 v122, v122, v197
        v_mul_f32 v123, v123, v197
        v_mul_f32 v124, v124, v197
        v_mul_f32 v125, v125, v197
        v_mul_f32 v126, v126, v197
        v_mul_f32 v127, v127, v197
        v_mul_f32 v128, v128, v197
        v_mul_f32 v129, v129, v197
        v_mul_f32 v130, v130, v197
        v_mul_f32 v131, v131, v197
        v_mul_f32 v132, v132, v197
        v_mul_f32 v133, v133, v197
        v_mul_f32 v134, v134, v197
        v_mul_f32 v135, v135, v197
        v_mul_f32 v136, v136, v197
        v_mul_f32 v137, v137, v197
        v_mul_f32 v138, v138, v197
        v_mul_f32 v139, v139, v197
        v_mul_f32 v140, v140, v197
        v_mul_f32 v141, v141, v197
        v_mul_f32 v142, v142, v197
        v_mul_f32 v143, v143, v197
        v_mul_f32 v144, v144, v197
        v_mul_f32 v145, v145, v197
        v_mul_f32 v146, v146, v197
        v_mul_f32 v147, v147, v197
        v_mul_f32 v148, v148, v197
        v_mul_f32 v149, v149, v197
        v_mul_f32 v150, v150, v197
        v_mul_f32 v151, v151, v197
        v_cvt_f16_f32 v104, v104
        v_cvt_f16_f32 v105, v105
        v_pack_b32_f16 v184, v104, v105
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_pack_b32_f16 v185, v106, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_pack_b32_f16 v186, v108, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_pack_b32_f16 v187, v110, v111
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v112, v113
        v_max_num_f32 v196, v196, v114
        v_max_num_f32 v196, v196, v115
        v_max_num_f32 v196, v196, v116
        v_max_num_f32 v196, v196, v117
        v_max_num_f32 v196, v196, v118
        v_max_num_f32 v196, v196, v119
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v193, v196
        v_sub_f32 v197, v193, v196
        v_exp_f32 v197, v197
        v_mov_b32 v193, v196
        v_sub_f32 v112, v112, v193
        v_exp_f32 v112, v112
        v_sub_f32 v113, v113, v193
        v_exp_f32 v113, v113
        v_sub_f32 v114, v114, v193
        v_exp_f32 v114, v114
        v_sub_f32 v115, v115, v193
        v_exp_f32 v115, v115
        v_sub_f32 v116, v116, v193
        v_exp_f32 v116, v116
        v_sub_f32 v117, v117, v193
        v_exp_f32 v117, v117
        v_sub_f32 v118, v118, v193
        v_exp_f32 v118, v118
        v_sub_f32 v119, v119, v193
        v_exp_f32 v119, v119
        v_add_f32 v198, v112, v113
        v_add_f32 v198, v198, v114
        v_add_f32 v198, v198, v115
        v_add_f32 v198, v198, v116
        v_add_f32 v198, v198, v117
        v_add_f32 v198, v198, v118
        v_add_f32 v198, v198, v119
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v195, v195, v197, v198
        v_mul_f32 v152, v152, v197
        v_mul_f32 v153, v153, v197
        v_mul_f32 v154, v154, v197
        v_mul_f32 v155, v155, v197
        v_mul_f32 v156, v156, v197
        v_mul_f32 v157, v157, v197
        v_mul_f32 v158, v158, v197
        v_mul_f32 v159, v159, v197
        v_mul_f32 v160, v160, v197
        v_mul_f32 v161, v161, v197
        v_mul_f32 v162, v162, v197
        v_mul_f32 v163, v163, v197
        v_mul_f32 v164, v164, v197
        v_mul_f32 v165, v165, v197
        v_mul_f32 v166, v166, v197
        v_mul_f32 v167, v167, v197
        v_mul_f32 v168, v168, v197
        v_mul_f32 v169, v169, v197
        v_mul_f32 v170, v170, v197
        v_mul_f32 v171, v171, v197
        v_mul_f32 v172, v172, v197
        v_mul_f32 v173, v173, v197
        v_mul_f32 v174, v174, v197
        v_mul_f32 v175, v175, v197
        v_mul_f32 v176, v176, v197
        v_mul_f32 v177, v177, v197
        v_mul_f32 v178, v178, v197
        v_mul_f32 v179, v179, v197
        v_mul_f32 v180, v180, v197
        v_mul_f32 v181, v181, v197
        v_mul_f32 v182, v182, v197
        v_mul_f32 v183, v183, v197
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_pack_b32_f16 v188, v112, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_pack_b32_f16 v189, v114, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_pack_b32_f16 v190, v116, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v191, v118, v119
        v_wmma_f32_16x16x16_f16 v[120:127], v[72:75], v[184:187], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[76:79], v[184:187], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[80:83], v[184:187], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[84:87], v[184:187], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[72:75], v[188:191], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[76:79], v[188:191], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[80:83], v[188:191], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[84:87], v[188:191], v[176:183]
        s_add_u32 s29, s29, 16
        s_sub_u32 s25, s25, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s25, 0
        s_cbranch_scc1 .Llast_b
        global_load_dwordx4 v[40:43], v4, s[6:7] offset:0
        global_load_dwordx4 v[44:47], v4, s[6:7] offset:32
        global_load_dwordx4 v[48:51], v4, s[6:7] offset:64
        global_load_dwordx4 v[52:55], v4, s[6:7] offset:96
        global_load_dwordx4 v[72:75], v202, s[8:9]
        global_load_dwordx4 v[76:79], v203, s[8:9]
        global_load_dwordx4 v[80:83], v204, s[8:9]
        global_load_dwordx4 v[84:87], v205, s[8:9]
        // the next tile: sixteen key rows of k, sixteen keys of vt
        s_add_u32 s6, s6, s23
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 32
        s_addc_u32 s9, s9, 0
        s_wait_loadcnt 0x8
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[56:59], v[8:11], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[12:15], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[64:67], v[16:19], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[68:71], v[20:23], v[104:111]
        v_mul_f32 v104, s16, v104
        v_mul_f32 v105, s16, v105
        v_mul_f32 v106, s16, v106
        v_mul_f32 v107, s16, v107
        v_mul_f32 v108, s16, v108
        v_mul_f32 v109, s16, v109
        v_mul_f32 v110, s16, v110
        v_mul_f32 v111, s16, v111
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[56:59], v[24:27], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[28:31], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[64:67], v[32:35], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[68:71], v[36:39], v[112:119]
        v_mul_f32 v112, s16, v112
        v_mul_f32 v113, s16, v113
        v_mul_f32 v114, s16, v114
        v_mul_f32 v115, s16, v115
        v_mul_f32 v116, s16, v116
        v_mul_f32 v117, s16, v117
        v_mul_f32 v118, s16, v118
        v_mul_f32 v119, s16, v119
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_b
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, 0xff800000, v104, vcc_lo
        v_cndmask_b32 v112, 0xff800000, v112, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, 0xff800000, v105, vcc_lo
        v_cndmask_b32 v113, 0xff800000, v113, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, 0xff800000, v106, vcc_lo
        v_cndmask_b32 v114, 0xff800000, v114, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0xff800000, v107, vcc_lo
        v_cndmask_b32 v115, 0xff800000, v115, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, 0xff800000, v108, vcc_lo
        v_cndmask_b32 v116, 0xff800000, v116, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, 0xff800000, v109, vcc_lo
        v_cndmask_b32 v117, 0xff800000, v117, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, 0xff800000, v110, vcc_lo
        v_cndmask_b32 v118, 0xff800000, v118, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0xff800000, v111, vcc_lo
        v_cndmask_b32 v119, 0xff800000, v119, vcc_lo
.Lunmasked_b:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v104, v105
        v_max_num_f32 v196, v196, v106
        v_max_num_f32 v196, v196, v107
        v_max_num_f32 v196, v196, v108
        v_max_num_f32 v196, v196, v109
        v_max_num_f32 v196, v196, v110
        v_max_num_f32 v196, v196, v111
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v192, v196
        v_sub_f32 v197, v192, v196
        v_exp_f32 v197, v197
        v_mov_b32 v192, v196
        v_sub_f32 v104, v104, v192
        v_exp_f32 v104, v104
        v_sub_f32 v105, v105, v192
        v_exp_f32 v105, v105
        v_sub_f32 v106, v106, v192
        v_exp_f32 v106, v106
        v_sub_f32 v107, v107, v192
        v_exp_f32 v107, v107
        v_sub_f32 v108, v108, v192
        v_exp_f32 v108, v108
        v_sub_f32 v109, v109, v192
        v_exp_f32 v109, v109
        v_sub_f32 v110, v110, v192
        v_exp_f32 v110, v110
        v_sub_f32 v111, v111, v192
        v_exp_f32 v111, v111
        v_add_f32 v198, v104, v105
        v_add_f32 v198, v198, v106
        v_add_f32 v198, v198, v107
        v_add_f32 v198, v198, v108
        v_add_f32 v198, v198, v109
        v_add_f32 v198, v198, v110
        v_add_f32 v198, v198, v111
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v194, v194, v197, v198
        v_mul_f32 v120, v120, v197
        v_mul_f32 v121, v121, v197
        v_mul_f32 v122, v122, v197
        v_mul_f32 v123, v123, v197
        v_mul_f32 v124, v124, v197
        v_mul_f32 v125, v125, v197
        v_mul_f32 v126, v126, v197
        v_mul_f32 v127, v127, v197
        v_mul_f32 v128, v128, v197
        v_mul_f32 v129, v129, v197
        v_mul_f32 v130, v130, v197
        v_mul_f32 v131, v131, v197
        v_mul_f32 v132, v132, v197
        v_mul_f32 v133, v133, v197
        v_mul_f32 v134, v134, v197
        v_mul_f32 v135, v135, v197
        v_mul_f32 v136, v136, v197
        v_mul_f32 v137, v137, v197
        v_mul_f32 v138, v138, v197
        v_mul_f32 v139, v139, v197
        v_mul_f32 v140, v140, v197
        v_mul_f32 v141, v141, v197
        v_mul_f32 v142, v142, v197
        v_mul_f32 v143, v143, v197
        v_mul_f32 v144, v144, v197
        v_mul_f32 v145, v145, v197
        v_mul_f32 v146, v146, v197
        v_mul_f32 v147, v147, v197
        v_mul_f32 v148, v148, v197
        v_mul_f32 v149, v149, v197
        v_mul_f32 v150, v150, v197
        v_mul_f32 v151, v151, v197
        v_cvt_f16_f32 v104, v104
        v_cvt_f16_f32 v105, v105
        v_pack_b32_f16 v184, v104, v105
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_pack_b32_f16 v185, v106, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_pack_b32_f16 v186, v108, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_pack_b32_f16 v187, v110, v111
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v112, v113
        v_max_num_f32 v196, v196, v114
        v_max_num_f32 v196, v196, v115
        v_max_num_f32 v196, v196, v116
        v_max_num_f32 v196, v196, v117
        v_max_num_f32 v196, v196, v118
        v_max_num_f32 v196, v196, v119
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v193, v196
        v_sub_f32 v197, v193, v196
        v_exp_f32 v197, v197
        v_mov_b32 v193, v196
        v_sub_f32 v112, v112, v193
        v_exp_f32 v112, v112
        v_sub_f32 v113, v113, v193
        v_exp_f32 v113, v113
        v_sub_f32 v114, v114, v193
        v_exp_f32 v114, v114
        v_sub_f32 v115, v115, v193
        v_exp_f32 v115, v115
        v_sub_f32 v116, v116, v193
        v_exp_f32 v116, v116
        v_sub_f32 v117, v117, v193
        v_exp_f32 v117, v117
        v_sub_f32 v118, v118, v193
        v_exp_f32 v118, v118
        v_sub_f32 v119, v119, v193
        v_exp_f32 v119, v119
        v_add_f32 v198, v112, v113
        v_add_f32 v198, v198, v114
        v_add_f32 v198, v198, v115
        v_add_f32 v198, v198, v116
        v_add_f32 v198, v198, v117
        v_add_f32 v198, v198, v118
        v_add_f32 v198, v198, v119
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v195, v195, v197, v198
        v_mul_f32 v152, v152, v197
        v_mul_f32 v153, v153, v197
        v_mul_f32 v154, v154, v197
        v_mul_f32 v155, v155, v197
        v_mul_f32 v156, v156, v197
        v_mul_f32 v157, v157, v197
        v_mul_f32 v158, v158, v197
        v_mul_f32 v159, v159, v197
        v_mul_f32 v160, v160, v197
        v_mul_f32 v161, v161, v197
        v_mul_f32 v162, v162, v197
        v_mul_f32 v163, v163, v197
        v_mul_f32 v164, v164, v197
        v_mul_f32 v165, v165, v197
        v_mul_f32 v166, v166, v197
        v_mul_f32 v167, v167, v197
        v_mul_f32 v168, v168, v197
        v_mul_f32 v169, v169, v197
        v_mul_f32 v170, v170, v197
        v_mul_f32 v171, v171, v197
        v_mul_f32 v172, v172, v197
        v_mul_f32 v173, v173, v197
        v_mul_f32 v174, v174, v197
        v_mul_f32 v175, v175, v197
        v_mul_f32 v176, v176, v197
        v_mul_f32 v177, v177, v197
        v_mul_f32 v178, v178, v197
        v_mul_f32 v179, v179, v197
        v_mul_f32 v180, v180, v197
        v_mul_f32 v181, v181, v197
        v_mul_f32 v182, v182, v197
        v_mul_f32 v183, v183, v197
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_pack_b32_f16 v188, v112, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_pack_b32_f16 v189, v114, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_pack_b32_f16 v190, v116, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v191, v118, v119
        v_wmma_f32_16x16x16_f16 v[120:127], v[88:91], v[184:187], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[92:95], v[184:187], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[96:99], v[184:187], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[100:103], v[184:187], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[88:91], v[188:191], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[92:95], v[188:191], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[96:99], v[188:191], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[100:103], v[188:191], v[176:183]
        s_add_u32 s29, s29, 16
        s_branch .Ltile_a
.Llast_a:
        s_wait_loadcnt 0x0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[8:11], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[12:15], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[48:51], v[16:19], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[20:23], v[104:111]
        v_mul_f32 v104, s16, v104
        v_mul_f32 v105, s16, v105
        v_mul_f32 v106, s16, v106
        v_mul_f32 v107, s16, v107
        v_mul_f32 v108, s16, v108
        v_mul_f32 v109, s16, v109
        v_mul_f32 v110, s16, v110
        v_mul_f32 v111, s16, v111
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[24:27], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[28:31], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[32:35], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[36:39], v[112:119]
        v_mul_f32 v112, s16, v112
        v_mul_f32 v113, s16, v113
        v_mul_f32 v114, s16, v114
        v_mul_f32 v115, s16, v115
        v_mul_f32 v116, s16, v116
        v_mul_f32 v117, s16, v117
        v_mul_f32 v118, s16, v118
        v_mul_f32 v119, s16, v119
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_c
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, 0xff800000, v104, vcc_lo
        v_cndmask_b32 v112, 0xff800000, v112, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, 0xff800000, v105, vcc_lo
        v_cndmask_b32 v113, 0xff800000, v113, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, 0xff800000, v106, vcc_lo
        v_cndmask_b32 v114, 0xff800000, v114, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0xff800000, v107, vcc_lo
        v_cndmask_b32 v115, 0xff800000, v115, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, 0xff800000, v108, vcc_lo
        v_cndmask_b32 v116, 0xff800000, v116, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, 0xff800000, v109, vcc_lo
        v_cndmask_b32 v117, 0xff800000, v117, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, 0xff800000, v110, vcc_lo
        v_cndmask_b32 v118, 0xff800000, v118, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0xff800000, v111, vcc_lo
        v_cndmask_b32 v119, 0xff800000, v119, vcc_lo
.Lunmasked_c:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v104, v105
        v_max_num_f32 v196, v196, v106
        v_max_num_f32 v196, v196, v107
        v_max_num_f32 v196, v196, v108
        v_max_num_f32 v196, v196, v109
        v_max_num_f32 v196, v196, v110
        v_max_num_f32 v196, v196, v111
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v192, v196
        v_sub_f32 v197, v192, v196
        v_exp_f32 v197, v197
        v_mov_b32 v192, v196
        v_sub_f32 v104, v104, v192
        v_exp_f32 v104, v104
        v_sub_f32 v105, v105, v192
        v_exp_f32 v105, v105
        v_sub_f32 v106, v106, v192
        v_exp_f32 v106, v106
        v_sub_f32 v107, v107, v192
        v_exp_f32 v107, v107
        v_sub_f32 v108, v108, v192
        v_exp_f32 v108, v108
        v_sub_f32 v109, v109, v192
        v_exp_f32 v109, v109
        v_sub_f32 v110, v110, v192
        v_exp_f32 v110, v110
        v_sub_f32 v111, v111, v192
        v_exp_f32 v111, v111
        v_add_f32 v198, v104, v105
        v_add_f32 v198, v198, v106
        v_add_f32 v198, v198, v107
        v_add_f32 v198, v198, v108
        v_add_f32 v198, v198, v109
        v_add_f32 v198, v198, v110
        v_add_f32 v198, v198, v111
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v194, v194, v197, v198
        v_mul_f32 v120, v120, v197
        v_mul_f32 v121, v121, v197
        v_mul_f32 v122, v122, v197
        v_mul_f32 v123, v123, v197
        v_mul_f32 v124, v124, v197
        v_mul_f32 v125, v125, v197
        v_mul_f32 v126, v126, v197
        v_mul_f32 v127, v127, v197
        v_mul_f32 v128, v128, v197
        v_mul_f32 v129, v129, v197
        v_mul_f32 v130, v130, v197
        v_mul_f32 v131, v131, v197
        v_mul_f32 v132, v132, v197
        v_mul_f32 v133, v133, v197
        v_mul_f32 v134, v134, v197
        v_mul_f32 v135, v135, v197
        v_mul_f32 v136, v136, v197
        v_mul_f32 v137, v137, v197
        v_mul_f32 v138, v138, v197
        v_mul_f32 v139, v139, v197
        v_mul_f32 v140, v140, v197
        v_mul_f32 v141, v141, v197
        v_mul_f32 v142, v142, v197
        v_mul_f32 v143, v143, v197
        v_mul_f32 v144, v144, v197
        v_mul_f32 v145, v145, v197
        v_mul_f32 v146, v146, v197
        v_mul_f32 v147, v147, v197
        v_mul_f32 v148, v148, v197
        v_mul_f32 v149, v149, v197
        v_mul_f32 v150, v150, v197
        v_mul_f32 v151, v151, v197
        v_cvt_f16_f32 v104, v104
        v_cvt_f16_f32 v105, v105
        v_pack_b32_f16 v184, v104, v105
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_pack_b32_f16 v185, v106, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_pack_b32_f16 v186, v108, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_pack_b32_f16 v187, v110, v111
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v112, v113
        v_max_num_f32 v196, v196, v114
        v_max_num_f32 v196, v196, v115
        v_max_num_f32 v196, v196, v116
        v_max_num_f32 v196, v196, v117
        v_max_num_f32 v196, v196, v118
        v_max_num_f32 v196, v196, v119
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v193, v196
        v_sub_f32 v197, v193, v196
        v_exp_f32 v197, v197
        v_mov_b32 v193, v196
        v_sub_f32 v112, v112, v193
        v_exp_f32 v112, v112
        v_sub_f32 v113, v113, v193
        v_exp_f32 v113, v113
        v_sub_f32 v114, v114, v193
        v_exp_f32 v114, v114
        v_sub_f32 v115, v115, v193
        v_exp_f32 v115, v115
        v_sub_f32 v116, v116, v193
        v_exp_f32 v116, v116
        v_sub_f32 v117, v117, v193
        v_exp_f32 v117, v117
        v_sub_f32 v118, v118, v193
        v_exp_f32 v118, v118
        v_sub_f32 v119, v119, v193
        v_exp_f32 v119, v119
        v_add_f32 v198, v112, v113
        v_add_f32 v198, v198, v114
        v_add_f32 v198, v198, v115
        v_add_f32 v198, v198, v116
        v_add_f32 v198, v198, v117
        v_add_f32 v198, v198, v118
        v_add_f32 v198, v198, v119
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v195, v195, v197, v198
        v_mul_f32 v152, v152, v197
        v_mul_f32 v153, v153, v197
        v_mul_f32 v154, v154, v197
        v_mul_f32 v155, v155, v197
        v_mul_f32 v156, v156, v197
        v_mul_f32 v157, v157, v197
        v_mul_f32 v158, v158, v197
        v_mul_f32 v159, v159, v197
        v_mul_f32 v160, v160, v197
        v_mul_f32 v161, v161, v197
        v_mul_f32 v162, v162, v197
        v_mul_f32 v163, v163, v197
        v_mul_f32 v164, v164, v197
        v_mul_f32 v165, v165, v197
        v_mul_f32 v166, v166, v197
        v_mul_f32 v167, v167, v197
        v_mul_f32 v168, v168, v197
        v_mul_f32 v169, v169, v197
        v_mul_f32 v170, v170, v197
        v_mul_f32 v171, v171, v197
        v_mul_f32 v172, v172, v197
        v_mul_f32 v173, v173, v197
        v_mul_f32 v174, v174, v197
        v_mul_f32 v175, v175, v197
        v_mul_f32 v176, v176, v197
        v_mul_f32 v177, v177, v197
        v_mul_f32 v178, v178, v197
        v_mul_f32 v179, v179, v197
        v_mul_f32 v180, v180, v197
        v_mul_f32 v181, v181, v197
        v_mul_f32 v182, v182, v197
        v_mul_f32 v183, v183, v197
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_pack_b32_f16 v188, v112, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_pack_b32_f16 v189, v114, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_pack_b32_f16 v190, v116, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v191, v118, v119
        v_wmma_f32_16x16x16_f16 v[120:127], v[72:75], v[184:187], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[76:79], v[184:187], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[80:83], v[184:187], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[84:87], v[184:187], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[72:75], v[188:191], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[76:79], v[188:191], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[80:83], v[188:191], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[84:87], v[188:191], v[176:183]
        s_add_u32 s29, s29, 16
        s_branch .Lstore
.Llast_b:
        s_wait_loadcnt 0x0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[56:59], v[8:11], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[12:15], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[64:67], v[16:19], v[104:111]
        v_wmma_f32_16x16x16_f16 v[104:111], v[68:71], v[20:23], v[104:111]
        v_mul_f32 v104, s16, v104
        v_mul_f32 v105, s16, v105
        v_mul_f32 v106, s16, v106
        v_mul_f32 v107, s16, v107
        v_mul_f32 v108, s16, v108
        v_mul_f32 v109, s16, v109
        v_mul_f32 v110, s16, v110
        v_mul_f32 v111, s16, v111
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[56:59], v[24:27], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[28:31], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[64:67], v[32:35], v[112:119]
        v_wmma_f32_16x16x16_f16 v[112:119], v[68:71], v[36:39], v[112:119]
        v_mul_f32 v112, s16, v112
        v_mul_f32 v113, s16, v113
        v_mul_f32 v114, s16, v114
        v_mul_f32 v115, s16, v115
        v_mul_f32 v116, s16, v116
        v_mul_f32 v117, s16, v117
        v_mul_f32 v118, s16, v118
        v_mul_f32 v119, s16, v119
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_d
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v104, 0xff800000, v104, vcc_lo
        v_cndmask_b32 v112, 0xff800000, v112, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v105, 0xff800000, v105, vcc_lo
        v_cndmask_b32 v113, 0xff800000, v113, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v106, 0xff800000, v106, vcc_lo
        v_cndmask_b32 v114, 0xff800000, v114, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0xff800000, v107, vcc_lo
        v_cndmask_b32 v115, 0xff800000, v115, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v108, 0xff800000, v108, vcc_lo
        v_cndmask_b32 v116, 0xff800000, v116, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v109, 0xff800000, v109, vcc_lo
        v_cndmask_b32 v117, 0xff800000, v117, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v110, 0xff800000, v110, vcc_lo
        v_cndmask_b32 v118, 0xff800000, v118, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0xff800000, v111, vcc_lo
        v_cndmask_b32 v119, 0xff800000, v119, vcc_lo
.Lunmasked_d:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v104, v105
        v_max_num_f32 v196, v196, v106
        v_max_num_f32 v196, v196, v107
        v_max_num_f32 v196, v196, v108
        v_max_num_f32 v196, v196, v109
        v_max_num_f32 v196, v196, v110
        v_max_num_f32 v196, v196, v111
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v192, v196
        v_sub_f32 v197, v192, v196
        v_exp_f32 v197, v197
        v_mov_b32 v192, v196
        v_sub_f32 v104, v104, v192
        v_exp_f32 v104, v104
        v_sub_f32 v105, v105, v192
        v_exp_f32 v105, v105
        v_sub_f32 v106, v106, v192
        v_exp_f32 v106, v106
        v_sub_f32 v107, v107, v192
        v_exp_f32 v107, v107
        v_sub_f32 v108, v108, v192
        v_exp_f32 v108, v108
        v_sub_f32 v109, v109, v192
        v_exp_f32 v109, v109
        v_sub_f32 v110, v110, v192
        v_exp_f32 v110, v110
        v_sub_f32 v111, v111, v192
        v_exp_f32 v111, v111
        v_add_f32 v198, v104, v105
        v_add_f32 v198, v198, v106
        v_add_f32 v198, v198, v107
        v_add_f32 v198, v198, v108
        v_add_f32 v198, v198, v109
        v_add_f32 v198, v198, v110
        v_add_f32 v198, v198, v111
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v194, v194, v197, v198
        v_mul_f32 v120, v120, v197
        v_mul_f32 v121, v121, v197
        v_mul_f32 v122, v122, v197
        v_mul_f32 v123, v123, v197
        v_mul_f32 v124, v124, v197
        v_mul_f32 v125, v125, v197
        v_mul_f32 v126, v126, v197
        v_mul_f32 v127, v127, v197
        v_mul_f32 v128, v128, v197
        v_mul_f32 v129, v129, v197
        v_mul_f32 v130, v130, v197
        v_mul_f32 v131, v131, v197
        v_mul_f32 v132, v132, v197
        v_mul_f32 v133, v133, v197
        v_mul_f32 v134, v134, v197
        v_mul_f32 v135, v135, v197
        v_mul_f32 v136, v136, v197
        v_mul_f32 v137, v137, v197
        v_mul_f32 v138, v138, v197
        v_mul_f32 v139, v139, v197
        v_mul_f32 v140, v140, v197
        v_mul_f32 v141, v141, v197
        v_mul_f32 v142, v142, v197
        v_mul_f32 v143, v143, v197
        v_mul_f32 v144, v144, v197
        v_mul_f32 v145, v145, v197
        v_mul_f32 v146, v146, v197
        v_mul_f32 v147, v147, v197
        v_mul_f32 v148, v148, v197
        v_mul_f32 v149, v149, v197
        v_mul_f32 v150, v150, v197
        v_mul_f32 v151, v151, v197
        v_cvt_f16_f32 v104, v104
        v_cvt_f16_f32 v105, v105
        v_pack_b32_f16 v184, v104, v105
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_pack_b32_f16 v185, v106, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_pack_b32_f16 v186, v108, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_pack_b32_f16 v187, v110, v111
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v196, v112, v113
        v_max_num_f32 v196, v196, v114
        v_max_num_f32 v196, v196, v115
        v_max_num_f32 v196, v196, v116
        v_max_num_f32 v196, v196, v117
        v_max_num_f32 v196, v196, v118
        v_max_num_f32 v196, v196, v119
        v_permlanex16_b32 v197, v196, s26, s27
        v_max_num_f32 v196, v196, v197
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v196, v193, v196
        v_sub_f32 v197, v193, v196
        v_exp_f32 v197, v197
        v_mov_b32 v193, v196
        v_sub_f32 v112, v112, v193
        v_exp_f32 v112, v112
        v_sub_f32 v113, v113, v193
        v_exp_f32 v113, v113
        v_sub_f32 v114, v114, v193
        v_exp_f32 v114, v114
        v_sub_f32 v115, v115, v193
        v_exp_f32 v115, v115
        v_sub_f32 v116, v116, v193
        v_exp_f32 v116, v116
        v_sub_f32 v117, v117, v193
        v_exp_f32 v117, v117
        v_sub_f32 v118, v118, v193
        v_exp_f32 v118, v118
        v_sub_f32 v119, v119, v193
        v_exp_f32 v119, v119
        v_add_f32 v198, v112, v113
        v_add_f32 v198, v198, v114
        v_add_f32 v198, v198, v115
        v_add_f32 v198, v198, v116
        v_add_f32 v198, v198, v117
        v_add_f32 v198, v198, v118
        v_add_f32 v198, v198, v119
        v_permlanex16_b32 v199, v198, s26, s27
        v_add_f32 v198, v198, v199
        v_fma_f32 v195, v195, v197, v198
        v_mul_f32 v152, v152, v197
        v_mul_f32 v153, v153, v197
        v_mul_f32 v154, v154, v197
        v_mul_f32 v155, v155, v197
        v_mul_f32 v156, v156, v197
        v_mul_f32 v157, v157, v197
        v_mul_f32 v158, v158, v197
        v_mul_f32 v159, v159, v197
        v_mul_f32 v160, v160, v197
        v_mul_f32 v161, v161, v197
        v_mul_f32 v162, v162, v197
        v_mul_f32 v163, v163, v197
        v_mul_f32 v164, v164, v197
        v_mul_f32 v165, v165, v197
        v_mul_f32 v166, v166, v197
        v_mul_f32 v167, v167, v197
        v_mul_f32 v168, v168, v197
        v_mul_f32 v169, v169, v197
        v_mul_f32 v170, v170, v197
        v_mul_f32 v171, v171, v197
        v_mul_f32 v172, v172, v197
        v_mul_f32 v173, v173, v197
        v_mul_f32 v174, v174, v197
        v_mul_f32 v175, v175, v197
        v_mul_f32 v176, v176, v197
        v_mul_f32 v177, v177, v197
        v_mul_f32 v178, v178, v197
        v_mul_f32 v179, v179, v197
        v_mul_f32 v180, v180, v197
        v_mul_f32 v181, v181, v197
        v_mul_f32 v182, v182, v197
        v_mul_f32 v183, v183, v197
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_pack_b32_f16 v188, v112, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_pack_b32_f16 v189, v114, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_pack_b32_f16 v190, v116, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_pack_b32_f16 v191, v118, v119
        v_wmma_f32_16x16x16_f16 v[120:127], v[88:91], v[184:187], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[92:95], v[184:187], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[96:99], v[184:187], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[100:103], v[184:187], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[88:91], v[188:191], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[92:95], v[188:191], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[96:99], v[188:191], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[100:103], v[188:191], v[176:183]
        s_add_u32 s29, s29, 16
.Lstore:
        // O / Σp into half precision: lane (r, h) holds query r's eight dimensions 8h .. 8h + 7
        // of every dimension tile
        v_add_u32 v3, s20, v1
        v_rcp_f32 v196, v194
        v_cmp_gt_u32 vcc_lo, s12, v3
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lskip_0
        v_mul_lo_u32 v197, v3, s22
        v_add_u32 v197, v197, v7
        v_mul_f32 v120, v120, v196
        v_cvt_f16_f32 v120, v120
        v_mul_f32 v121, v121, v196
        v_cvt_f16_f32 v121, v121
        v_mul_f32 v122, v122, v196
        v_cvt_f16_f32 v122, v122
        v_mul_f32 v123, v123, v196
        v_cvt_f16_f32 v123, v123
        v_mul_f32 v124, v124, v196
        v_cvt_f16_f32 v124, v124
        v_mul_f32 v125, v125, v196
        v_cvt_f16_f32 v125, v125
        v_mul_f32 v126, v126, v196
        v_cvt_f16_f32 v126, v126
        v_mul_f32 v127, v127, v196
        v_cvt_f16_f32 v127, v127
        v_pack_b32_f16 v198, v120, v121
        v_pack_b32_f16 v199, v122, v123
        v_pack_b32_f16 v200, v124, v125
        v_pack_b32_f16 v201, v126, v127
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:0
        v_mul_f32 v128, v128, v196
        v_cvt_f16_f32 v128, v128
        v_mul_f32 v129, v129, v196
        v_cvt_f16_f32 v129, v129
        v_mul_f32 v130, v130, v196
        v_cvt_f16_f32 v130, v130
        v_mul_f32 v131, v131, v196
        v_cvt_f16_f32 v131, v131
        v_mul_f32 v132, v132, v196
        v_cvt_f16_f32 v132, v132
        v_mul_f32 v133, v133, v196
        v_cvt_f16_f32 v133, v133
        v_mul_f32 v134, v134, v196
        v_cvt_f16_f32 v134, v134
        v_mul_f32 v135, v135, v196
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v198, v128, v129
        v_pack_b32_f16 v199, v130, v131
        v_pack_b32_f16 v200, v132, v133
        v_pack_b32_f16 v201, v134, v135
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:32
        v_mul_f32 v136, v136, v196
        v_cvt_f16_f32 v136, v136
        v_mul_f32 v137, v137, v196
        v_cvt_f16_f32 v137, v137
        v_mul_f32 v138, v138, v196
        v_cvt_f16_f32 v138, v138
        v_mul_f32 v139, v139, v196
        v_cvt_f16_f32 v139, v139
        v_mul_f32 v140, v140, v196
        v_cvt_f16_f32 v140, v140
        v_mul_f32 v141, v141, v196
        v_cvt_f16_f32 v141, v141
        v_mul_f32 v142, v142, v196
        v_cvt_f16_f32 v142, v142
        v_mul_f32 v143, v143, v196
        v_cvt_f16_f32 v143, v143
        v_pack_b32_f16 v198, v136, v137
        v_pack_b32_f16 v199, v138, v139
        v_pack_b32_f16 v200, v140, v141
        v_pack_b32_f16 v201, v142, v143
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:64
        v_mul_f32 v144, v144, v196
        v_cvt_f16_f32 v144, v144
        v_mul_f32 v145, v145, v196
        v_cvt_f16_f32 v145, v145
        v_mul_f32 v146, v146, v196
        v_cvt_f16_f32 v146, v146
        v_mul_f32 v147, v147, v196
        v_cvt_f16_f32 v147, v147
        v_mul_f32 v148, v148, v196
        v_cvt_f16_f32 v148, v148
        v_mul_f32 v149, v149, v196
        v_cvt_f16_f32 v149, v149
        v_mul_f32 v150, v150, v196
        v_cvt_f16_f32 v150, v150
        v_mul_f32 v151, v151, v196
        v_cvt_f16_f32 v151, v151
        v_pack_b32_f16 v198, v144, v145
        v_pack_b32_f16 v199, v146, v147
        v_pack_b32_f16 v200, v148, v149
        v_pack_b32_f16 v201, v150, v151
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:96
.Lskip_0:
        s_mov_b32 exec_lo, s31
        v_add_u32 v3, 16, v3
        v_rcp_f32 v196, v195
        v_cmp_gt_u32 vcc_lo, s12, v3
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lskip_1
        v_mul_lo_u32 v197, v3, s22
        v_add_u32 v197, v197, v7
        v_mul_f32 v152, v152, v196
        v_cvt_f16_f32 v152, v152
        v_mul_f32 v153, v153, v196
        v_cvt_f16_f32 v153, v153
        v_mul_f32 v154, v154, v196
        v_cvt_f16_f32 v154, v154
        v_mul_f32 v155, v155, v196
        v_cvt_f16_f32 v155, v155
        v_mul_f32 v156, v156, v196
        v_cvt_f16_f32 v156, v156
        v_mul_f32 v157, v157, v196
        v_cvt_f16_f32 v157, v157
        v_mul_f32 v158, v158, v196
        v_cvt_f16_f32 v158, v158
        v_mul_f32 v159, v159, v196
        v_cvt_f16_f32 v159, v159
        v_pack_b32_f16 v198, v152, v153
        v_pack_b32_f16 v199, v154, v155
        v_pack_b32_f16 v200, v156, v157
        v_pack_b32_f16 v201, v158, v159
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:0
        v_mul_f32 v160, v160, v196
        v_cvt_f16_f32 v160, v160
        v_mul_f32 v161, v161, v196
        v_cvt_f16_f32 v161, v161
        v_mul_f32 v162, v162, v196
        v_cvt_f16_f32 v162, v162
        v_mul_f32 v163, v163, v196
        v_cvt_f16_f32 v163, v163
        v_mul_f32 v164, v164, v196
        v_cvt_f16_f32 v164, v164
        v_mul_f32 v165, v165, v196
        v_cvt_f16_f32 v165, v165
        v_mul_f32 v166, v166, v196
        v_cvt_f16_f32 v166, v166
        v_mul_f32 v167, v167, v196
        v_cvt_f16_f32 v167, v167
        v_pack_b32_f16 v198, v160, v161
        v_pack_b32_f16 v199, v162, v163
        v_pack_b32_f16 v200, v164, v165
        v_pack_b32_f16 v201, v166, v167
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:32
        v_mul_f32 v168, v168, v196
        v_cvt_f16_f32 v168, v168
        v_mul_f32 v169, v169, v196
        v_cvt_f16_f32 v169, v169
        v_mul_f32 v170, v170, v196
        v_cvt_f16_f32 v170, v170
        v_mul_f32 v171, v171, v196
        v_cvt_f16_f32 v171, v171
        v_mul_f32 v172, v172, v196
        v_cvt_f16_f32 v172, v172
        v_mul_f32 v173, v173, v196
        v_cvt_f16_f32 v173, v173
        v_mul_f32 v174, v174, v196
        v_cvt_f16_f32 v174, v174
        v_mul_f32 v175, v175, v196
        v_cvt_f16_f32 v175, v175
        v_pack_b32_f16 v198, v168, v169
        v_pack_b32_f16 v199, v170, v171
        v_pack_b32_f16 v200, v172, v173
        v_pack_b32_f16 v201, v174, v175
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:64
        v_mul_f32 v176, v176, v196
        v_cvt_f16_f32 v176, v176
        v_mul_f32 v177, v177, v196
        v_cvt_f16_f32 v177, v177
        v_mul_f32 v178, v178, v196
        v_cvt_f16_f32 v178, v178
        v_mul_f32 v179, v179, v196
        v_cvt_f16_f32 v179, v179
        v_mul_f32 v180, v180, v196
        v_cvt_f16_f32 v180, v180
        v_mul_f32 v181, v181, v196
        v_cvt_f16_f32 v181, v181
        v_mul_f32 v182, v182, v196
        v_cvt_f16_f32 v182, v182
        v_mul_f32 v183, v183, v196
        v_cvt_f16_f32 v183, v183
        v_pack_b32_f16 v198, v176, v177
        v_pack_b32_f16 v199, v178, v179
        v_pack_b32_f16 v200, v180, v181
        v_pack_b32_f16 v201, v182, v183
        global_store_dwordx4 v197, v[198:201], s[10:11] offset:96
.Lskip_1:
        s_mov_b32 exec_lo, s31
        v_add_u32 v3, 16, v3
        s_endpgm
