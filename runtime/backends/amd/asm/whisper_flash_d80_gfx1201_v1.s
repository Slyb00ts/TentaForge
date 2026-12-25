// =============================================================================
// File: whisper_flash_d80_gfx1201_v1.s
// Description: gfx1201 vision-tower bidirectional attention of 32 queries and one 80-wide head a single-wave workgroup on v_wmma_f32_16x16x16_f16: scores, online softmax and weighted values over sixteen-key tiles, in key order.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_flash_d80_gfx1201_v1.s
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
        // the head's columns of q, k and out: 80 head elements, 160 bytes
        s_mul_i32 s21, s18, 160
        s_add_u32 s4, s4, s21
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s21
        s_addc_u32 s7, s7, 0
        s_add_u32 s10, s10, s21
        s_addc_u32 s11, s11, 0
        // the head's rows of vt: 80 head rows of the padded keys
        s_mul_i32 s21, s18, s14
        s_mul_i32 s21, s21, 160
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
        // value offsets of its five dimension tiles
        v_add_u32 v3, s20, v1
        v_mul_lo_u32 v3, v3, s22
        v_add_u32 v3, v3, v7
        v_mul_lo_u32 v4, v1, s22
        v_add_u32 v4, v4, v7
        global_load_dwordx4 v[8:11], v3, s[4:5] offset:0
        global_load_dwordx4 v[12:15], v3, s[4:5] offset:32
        global_load_dwordx4 v[16:19], v3, s[4:5] offset:64
        global_load_dwordx4 v[20:23], v3, s[4:5] offset:96
        global_load_dwordx4 v[24:27], v3, s[4:5] offset:128
        v_add_u32 v3, s23, v3
        global_load_dwordx4 v[28:31], v3, s[4:5] offset:0
        global_load_dwordx4 v[32:35], v3, s[4:5] offset:32
        global_load_dwordx4 v[36:39], v3, s[4:5] offset:64
        global_load_dwordx4 v[40:43], v3, s[4:5] offset:96
        global_load_dwordx4 v[44:47], v3, s[4:5] offset:128
        v_add_u32 v242, 0, v1
        v_mul_lo_u32 v242, v242, s24
        v_add_u32 v242, v242, v7
        v_add_u32 v243, 16, v1
        v_mul_lo_u32 v243, v243, s24
        v_add_u32 v243, v243, v7
        v_add_u32 v244, 32, v1
        v_mul_lo_u32 v244, v244, s24
        v_add_u32 v244, v244, v7
        v_add_u32 v245, 48, v1
        v_mul_lo_u32 v245, v245, s24
        v_add_u32 v245, v245, v7
        v_add_u32 v246, 64, v1
        v_mul_lo_u32 v246, v246, s24
        v_add_u32 v246, v246, v7
        v_mov_b32 v232, 0xff800000
        v_mov_b32 v234, 0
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
        v_mov_b32 v233, 0xff800000
        v_mov_b32 v235, 0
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
        v_mov_b32 v200, 0
        v_mov_b32 v201, 0
        v_mov_b32 v202, 0
        v_mov_b32 v203, 0
        v_mov_b32 v204, 0
        v_mov_b32 v205, 0
        v_mov_b32 v206, 0
        v_mov_b32 v207, 0
        v_mov_b32 v208, 0
        v_mov_b32 v209, 0
        v_mov_b32 v210, 0
        v_mov_b32 v211, 0
        v_mov_b32 v212, 0
        v_mov_b32 v213, 0
        v_mov_b32 v214, 0
        v_mov_b32 v215, 0
        v_mov_b32 v216, 0
        v_mov_b32 v217, 0
        v_mov_b32 v218, 0
        v_mov_b32 v219, 0
        v_mov_b32 v220, 0
        v_mov_b32 v221, 0
        v_mov_b32 v222, 0
        v_mov_b32 v223, 0
        // s25 the key tiles left, s29 the first key of the tile being computed
        s_add_u32 s25, s12, 15
        s_wait_alu 0xfffe
        s_lshr_b32 s25, s25, 4
        s_mov_b32 s29, 0
        global_load_dwordx4 v[48:51], v4, s[6:7] offset:0
        global_load_dwordx4 v[52:55], v4, s[6:7] offset:32
        global_load_dwordx4 v[56:59], v4, s[6:7] offset:64
        global_load_dwordx4 v[60:63], v4, s[6:7] offset:96
        global_load_dwordx4 v[64:67], v4, s[6:7] offset:128
        global_load_dwordx4 v[88:91], v242, s[8:9]
        global_load_dwordx4 v[92:95], v243, s[8:9]
        global_load_dwordx4 v[96:99], v244, s[8:9]
        global_load_dwordx4 v[100:103], v245, s[8:9]
        global_load_dwordx4 v[104:107], v246, s[8:9]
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
        global_load_dwordx4 v[68:71], v4, s[6:7] offset:0
        global_load_dwordx4 v[72:75], v4, s[6:7] offset:32
        global_load_dwordx4 v[76:79], v4, s[6:7] offset:64
        global_load_dwordx4 v[80:83], v4, s[6:7] offset:96
        global_load_dwordx4 v[84:87], v4, s[6:7] offset:128
        global_load_dwordx4 v[108:111], v242, s[8:9]
        global_load_dwordx4 v[112:115], v243, s[8:9]
        global_load_dwordx4 v[116:119], v244, s[8:9]
        global_load_dwordx4 v[120:123], v245, s[8:9]
        global_load_dwordx4 v[124:127], v246, s[8:9]
        // the next tile: sixteen key rows of k, sixteen keys of vt
        s_add_u32 s6, s6, s23
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 32
        s_addc_u32 s9, s9, 0
        s_wait_loadcnt 0xa
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[8:11], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[12:15], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[56:59], v[16:19], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[20:23], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[64:67], v[24:27], v[128:135]
        v_mul_f32 v128, s16, v128
        v_mul_f32 v129, s16, v129
        v_mul_f32 v130, s16, v130
        v_mul_f32 v131, s16, v131
        v_mul_f32 v132, s16, v132
        v_mul_f32 v133, s16, v133
        v_mul_f32 v134, s16, v134
        v_mul_f32 v135, s16, v135
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[28:31], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[32:35], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[40:43], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[64:67], v[44:47], v[136:143]
        v_mul_f32 v136, s16, v136
        v_mul_f32 v137, s16, v137
        v_mul_f32 v138, s16, v138
        v_mul_f32 v139, s16, v139
        v_mul_f32 v140, s16, v140
        v_mul_f32 v141, s16, v141
        v_mul_f32 v142, s16, v142
        v_mul_f32 v143, s16, v143
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_a
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, 0xff800000, v128, vcc_lo
        v_cndmask_b32 v136, 0xff800000, v136, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0xff800000, v129, vcc_lo
        v_cndmask_b32 v137, 0xff800000, v137, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v130, 0xff800000, v130, vcc_lo
        v_cndmask_b32 v138, 0xff800000, v138, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v131, 0xff800000, v131, vcc_lo
        v_cndmask_b32 v139, 0xff800000, v139, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, 0xff800000, v132, vcc_lo
        v_cndmask_b32 v140, 0xff800000, v140, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v133, 0xff800000, v133, vcc_lo
        v_cndmask_b32 v141, 0xff800000, v141, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v134, 0xff800000, v134, vcc_lo
        v_cndmask_b32 v142, 0xff800000, v142, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v135, 0xff800000, v135, vcc_lo
        v_cndmask_b32 v143, 0xff800000, v143, vcc_lo
.Lunmasked_a:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v128, v129
        v_max_num_f32 v236, v236, v130
        v_max_num_f32 v236, v236, v131
        v_max_num_f32 v236, v236, v132
        v_max_num_f32 v236, v236, v133
        v_max_num_f32 v236, v236, v134
        v_max_num_f32 v236, v236, v135
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v232, v236
        v_sub_f32 v237, v232, v236
        v_exp_f32 v237, v237
        v_mov_b32 v232, v236
        v_sub_f32 v128, v128, v232
        v_exp_f32 v128, v128
        v_sub_f32 v129, v129, v232
        v_exp_f32 v129, v129
        v_sub_f32 v130, v130, v232
        v_exp_f32 v130, v130
        v_sub_f32 v131, v131, v232
        v_exp_f32 v131, v131
        v_sub_f32 v132, v132, v232
        v_exp_f32 v132, v132
        v_sub_f32 v133, v133, v232
        v_exp_f32 v133, v133
        v_sub_f32 v134, v134, v232
        v_exp_f32 v134, v134
        v_sub_f32 v135, v135, v232
        v_exp_f32 v135, v135
        v_add_f32 v238, v128, v129
        v_add_f32 v238, v238, v130
        v_add_f32 v238, v238, v131
        v_add_f32 v238, v238, v132
        v_add_f32 v238, v238, v133
        v_add_f32 v238, v238, v134
        v_add_f32 v238, v238, v135
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v234, v234, v237, v238
        v_mul_f32 v144, v144, v237
        v_mul_f32 v145, v145, v237
        v_mul_f32 v146, v146, v237
        v_mul_f32 v147, v147, v237
        v_mul_f32 v148, v148, v237
        v_mul_f32 v149, v149, v237
        v_mul_f32 v150, v150, v237
        v_mul_f32 v151, v151, v237
        v_mul_f32 v152, v152, v237
        v_mul_f32 v153, v153, v237
        v_mul_f32 v154, v154, v237
        v_mul_f32 v155, v155, v237
        v_mul_f32 v156, v156, v237
        v_mul_f32 v157, v157, v237
        v_mul_f32 v158, v158, v237
        v_mul_f32 v159, v159, v237
        v_mul_f32 v160, v160, v237
        v_mul_f32 v161, v161, v237
        v_mul_f32 v162, v162, v237
        v_mul_f32 v163, v163, v237
        v_mul_f32 v164, v164, v237
        v_mul_f32 v165, v165, v237
        v_mul_f32 v166, v166, v237
        v_mul_f32 v167, v167, v237
        v_mul_f32 v168, v168, v237
        v_mul_f32 v169, v169, v237
        v_mul_f32 v170, v170, v237
        v_mul_f32 v171, v171, v237
        v_mul_f32 v172, v172, v237
        v_mul_f32 v173, v173, v237
        v_mul_f32 v174, v174, v237
        v_mul_f32 v175, v175, v237
        v_mul_f32 v176, v176, v237
        v_mul_f32 v177, v177, v237
        v_mul_f32 v178, v178, v237
        v_mul_f32 v179, v179, v237
        v_mul_f32 v180, v180, v237
        v_mul_f32 v181, v181, v237
        v_mul_f32 v182, v182, v237
        v_mul_f32 v183, v183, v237
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_pack_b32_f16 v224, v128, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_pack_b32_f16 v225, v130, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_pack_b32_f16 v226, v132, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v227, v134, v135
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v136, v137
        v_max_num_f32 v236, v236, v138
        v_max_num_f32 v236, v236, v139
        v_max_num_f32 v236, v236, v140
        v_max_num_f32 v236, v236, v141
        v_max_num_f32 v236, v236, v142
        v_max_num_f32 v236, v236, v143
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v233, v236
        v_sub_f32 v237, v233, v236
        v_exp_f32 v237, v237
        v_mov_b32 v233, v236
        v_sub_f32 v136, v136, v233
        v_exp_f32 v136, v136
        v_sub_f32 v137, v137, v233
        v_exp_f32 v137, v137
        v_sub_f32 v138, v138, v233
        v_exp_f32 v138, v138
        v_sub_f32 v139, v139, v233
        v_exp_f32 v139, v139
        v_sub_f32 v140, v140, v233
        v_exp_f32 v140, v140
        v_sub_f32 v141, v141, v233
        v_exp_f32 v141, v141
        v_sub_f32 v142, v142, v233
        v_exp_f32 v142, v142
        v_sub_f32 v143, v143, v233
        v_exp_f32 v143, v143
        v_add_f32 v238, v136, v137
        v_add_f32 v238, v238, v138
        v_add_f32 v238, v238, v139
        v_add_f32 v238, v238, v140
        v_add_f32 v238, v238, v141
        v_add_f32 v238, v238, v142
        v_add_f32 v238, v238, v143
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v235, v235, v237, v238
        v_mul_f32 v184, v184, v237
        v_mul_f32 v185, v185, v237
        v_mul_f32 v186, v186, v237
        v_mul_f32 v187, v187, v237
        v_mul_f32 v188, v188, v237
        v_mul_f32 v189, v189, v237
        v_mul_f32 v190, v190, v237
        v_mul_f32 v191, v191, v237
        v_mul_f32 v192, v192, v237
        v_mul_f32 v193, v193, v237
        v_mul_f32 v194, v194, v237
        v_mul_f32 v195, v195, v237
        v_mul_f32 v196, v196, v237
        v_mul_f32 v197, v197, v237
        v_mul_f32 v198, v198, v237
        v_mul_f32 v199, v199, v237
        v_mul_f32 v200, v200, v237
        v_mul_f32 v201, v201, v237
        v_mul_f32 v202, v202, v237
        v_mul_f32 v203, v203, v237
        v_mul_f32 v204, v204, v237
        v_mul_f32 v205, v205, v237
        v_mul_f32 v206, v206, v237
        v_mul_f32 v207, v207, v237
        v_mul_f32 v208, v208, v237
        v_mul_f32 v209, v209, v237
        v_mul_f32 v210, v210, v237
        v_mul_f32 v211, v211, v237
        v_mul_f32 v212, v212, v237
        v_mul_f32 v213, v213, v237
        v_mul_f32 v214, v214, v237
        v_mul_f32 v215, v215, v237
        v_mul_f32 v216, v216, v237
        v_mul_f32 v217, v217, v237
        v_mul_f32 v218, v218, v237
        v_mul_f32 v219, v219, v237
        v_mul_f32 v220, v220, v237
        v_mul_f32 v221, v221, v237
        v_mul_f32 v222, v222, v237
        v_mul_f32 v223, v223, v237
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_pack_b32_f16 v228, v136, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_pack_b32_f16 v229, v138, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_pack_b32_f16 v230, v140, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_pack_b32_f16 v231, v142, v143
        v_wmma_f32_16x16x16_f16 v[144:151], v[88:91], v[224:227], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[92:95], v[224:227], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[96:99], v[224:227], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[100:103], v[224:227], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[104:107], v[224:227], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[88:91], v[228:231], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[92:95], v[228:231], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[96:99], v[228:231], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[100:103], v[228:231], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[104:107], v[228:231], v[216:223]
        s_add_u32 s29, s29, 16
        s_sub_u32 s25, s25, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s25, 0
        s_cbranch_scc1 .Llast_b
        global_load_dwordx4 v[48:51], v4, s[6:7] offset:0
        global_load_dwordx4 v[52:55], v4, s[6:7] offset:32
        global_load_dwordx4 v[56:59], v4, s[6:7] offset:64
        global_load_dwordx4 v[60:63], v4, s[6:7] offset:96
        global_load_dwordx4 v[64:67], v4, s[6:7] offset:128
        global_load_dwordx4 v[88:91], v242, s[8:9]
        global_load_dwordx4 v[92:95], v243, s[8:9]
        global_load_dwordx4 v[96:99], v244, s[8:9]
        global_load_dwordx4 v[100:103], v245, s[8:9]
        global_load_dwordx4 v[104:107], v246, s[8:9]
        // the next tile: sixteen key rows of k, sixteen keys of vt
        s_add_u32 s6, s6, s23
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 32
        s_addc_u32 s9, s9, 0
        s_wait_loadcnt 0xa
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[68:71], v[8:11], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[72:75], v[12:15], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[76:79], v[16:19], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[80:83], v[20:23], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[84:87], v[24:27], v[128:135]
        v_mul_f32 v128, s16, v128
        v_mul_f32 v129, s16, v129
        v_mul_f32 v130, s16, v130
        v_mul_f32 v131, s16, v131
        v_mul_f32 v132, s16, v132
        v_mul_f32 v133, s16, v133
        v_mul_f32 v134, s16, v134
        v_mul_f32 v135, s16, v135
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_wmma_f32_16x16x16_f16 v[136:143], v[68:71], v[28:31], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[72:75], v[32:35], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[76:79], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[80:83], v[40:43], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[84:87], v[44:47], v[136:143]
        v_mul_f32 v136, s16, v136
        v_mul_f32 v137, s16, v137
        v_mul_f32 v138, s16, v138
        v_mul_f32 v139, s16, v139
        v_mul_f32 v140, s16, v140
        v_mul_f32 v141, s16, v141
        v_mul_f32 v142, s16, v142
        v_mul_f32 v143, s16, v143
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_b
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, 0xff800000, v128, vcc_lo
        v_cndmask_b32 v136, 0xff800000, v136, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0xff800000, v129, vcc_lo
        v_cndmask_b32 v137, 0xff800000, v137, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v130, 0xff800000, v130, vcc_lo
        v_cndmask_b32 v138, 0xff800000, v138, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v131, 0xff800000, v131, vcc_lo
        v_cndmask_b32 v139, 0xff800000, v139, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, 0xff800000, v132, vcc_lo
        v_cndmask_b32 v140, 0xff800000, v140, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v133, 0xff800000, v133, vcc_lo
        v_cndmask_b32 v141, 0xff800000, v141, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v134, 0xff800000, v134, vcc_lo
        v_cndmask_b32 v142, 0xff800000, v142, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v135, 0xff800000, v135, vcc_lo
        v_cndmask_b32 v143, 0xff800000, v143, vcc_lo
.Lunmasked_b:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v128, v129
        v_max_num_f32 v236, v236, v130
        v_max_num_f32 v236, v236, v131
        v_max_num_f32 v236, v236, v132
        v_max_num_f32 v236, v236, v133
        v_max_num_f32 v236, v236, v134
        v_max_num_f32 v236, v236, v135
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v232, v236
        v_sub_f32 v237, v232, v236
        v_exp_f32 v237, v237
        v_mov_b32 v232, v236
        v_sub_f32 v128, v128, v232
        v_exp_f32 v128, v128
        v_sub_f32 v129, v129, v232
        v_exp_f32 v129, v129
        v_sub_f32 v130, v130, v232
        v_exp_f32 v130, v130
        v_sub_f32 v131, v131, v232
        v_exp_f32 v131, v131
        v_sub_f32 v132, v132, v232
        v_exp_f32 v132, v132
        v_sub_f32 v133, v133, v232
        v_exp_f32 v133, v133
        v_sub_f32 v134, v134, v232
        v_exp_f32 v134, v134
        v_sub_f32 v135, v135, v232
        v_exp_f32 v135, v135
        v_add_f32 v238, v128, v129
        v_add_f32 v238, v238, v130
        v_add_f32 v238, v238, v131
        v_add_f32 v238, v238, v132
        v_add_f32 v238, v238, v133
        v_add_f32 v238, v238, v134
        v_add_f32 v238, v238, v135
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v234, v234, v237, v238
        v_mul_f32 v144, v144, v237
        v_mul_f32 v145, v145, v237
        v_mul_f32 v146, v146, v237
        v_mul_f32 v147, v147, v237
        v_mul_f32 v148, v148, v237
        v_mul_f32 v149, v149, v237
        v_mul_f32 v150, v150, v237
        v_mul_f32 v151, v151, v237
        v_mul_f32 v152, v152, v237
        v_mul_f32 v153, v153, v237
        v_mul_f32 v154, v154, v237
        v_mul_f32 v155, v155, v237
        v_mul_f32 v156, v156, v237
        v_mul_f32 v157, v157, v237
        v_mul_f32 v158, v158, v237
        v_mul_f32 v159, v159, v237
        v_mul_f32 v160, v160, v237
        v_mul_f32 v161, v161, v237
        v_mul_f32 v162, v162, v237
        v_mul_f32 v163, v163, v237
        v_mul_f32 v164, v164, v237
        v_mul_f32 v165, v165, v237
        v_mul_f32 v166, v166, v237
        v_mul_f32 v167, v167, v237
        v_mul_f32 v168, v168, v237
        v_mul_f32 v169, v169, v237
        v_mul_f32 v170, v170, v237
        v_mul_f32 v171, v171, v237
        v_mul_f32 v172, v172, v237
        v_mul_f32 v173, v173, v237
        v_mul_f32 v174, v174, v237
        v_mul_f32 v175, v175, v237
        v_mul_f32 v176, v176, v237
        v_mul_f32 v177, v177, v237
        v_mul_f32 v178, v178, v237
        v_mul_f32 v179, v179, v237
        v_mul_f32 v180, v180, v237
        v_mul_f32 v181, v181, v237
        v_mul_f32 v182, v182, v237
        v_mul_f32 v183, v183, v237
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_pack_b32_f16 v224, v128, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_pack_b32_f16 v225, v130, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_pack_b32_f16 v226, v132, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v227, v134, v135
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v136, v137
        v_max_num_f32 v236, v236, v138
        v_max_num_f32 v236, v236, v139
        v_max_num_f32 v236, v236, v140
        v_max_num_f32 v236, v236, v141
        v_max_num_f32 v236, v236, v142
        v_max_num_f32 v236, v236, v143
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v233, v236
        v_sub_f32 v237, v233, v236
        v_exp_f32 v237, v237
        v_mov_b32 v233, v236
        v_sub_f32 v136, v136, v233
        v_exp_f32 v136, v136
        v_sub_f32 v137, v137, v233
        v_exp_f32 v137, v137
        v_sub_f32 v138, v138, v233
        v_exp_f32 v138, v138
        v_sub_f32 v139, v139, v233
        v_exp_f32 v139, v139
        v_sub_f32 v140, v140, v233
        v_exp_f32 v140, v140
        v_sub_f32 v141, v141, v233
        v_exp_f32 v141, v141
        v_sub_f32 v142, v142, v233
        v_exp_f32 v142, v142
        v_sub_f32 v143, v143, v233
        v_exp_f32 v143, v143
        v_add_f32 v238, v136, v137
        v_add_f32 v238, v238, v138
        v_add_f32 v238, v238, v139
        v_add_f32 v238, v238, v140
        v_add_f32 v238, v238, v141
        v_add_f32 v238, v238, v142
        v_add_f32 v238, v238, v143
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v235, v235, v237, v238
        v_mul_f32 v184, v184, v237
        v_mul_f32 v185, v185, v237
        v_mul_f32 v186, v186, v237
        v_mul_f32 v187, v187, v237
        v_mul_f32 v188, v188, v237
        v_mul_f32 v189, v189, v237
        v_mul_f32 v190, v190, v237
        v_mul_f32 v191, v191, v237
        v_mul_f32 v192, v192, v237
        v_mul_f32 v193, v193, v237
        v_mul_f32 v194, v194, v237
        v_mul_f32 v195, v195, v237
        v_mul_f32 v196, v196, v237
        v_mul_f32 v197, v197, v237
        v_mul_f32 v198, v198, v237
        v_mul_f32 v199, v199, v237
        v_mul_f32 v200, v200, v237
        v_mul_f32 v201, v201, v237
        v_mul_f32 v202, v202, v237
        v_mul_f32 v203, v203, v237
        v_mul_f32 v204, v204, v237
        v_mul_f32 v205, v205, v237
        v_mul_f32 v206, v206, v237
        v_mul_f32 v207, v207, v237
        v_mul_f32 v208, v208, v237
        v_mul_f32 v209, v209, v237
        v_mul_f32 v210, v210, v237
        v_mul_f32 v211, v211, v237
        v_mul_f32 v212, v212, v237
        v_mul_f32 v213, v213, v237
        v_mul_f32 v214, v214, v237
        v_mul_f32 v215, v215, v237
        v_mul_f32 v216, v216, v237
        v_mul_f32 v217, v217, v237
        v_mul_f32 v218, v218, v237
        v_mul_f32 v219, v219, v237
        v_mul_f32 v220, v220, v237
        v_mul_f32 v221, v221, v237
        v_mul_f32 v222, v222, v237
        v_mul_f32 v223, v223, v237
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_pack_b32_f16 v228, v136, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_pack_b32_f16 v229, v138, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_pack_b32_f16 v230, v140, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_pack_b32_f16 v231, v142, v143
        v_wmma_f32_16x16x16_f16 v[144:151], v[108:111], v[224:227], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[112:115], v[224:227], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[116:119], v[224:227], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[120:123], v[224:227], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[124:127], v[224:227], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[108:111], v[228:231], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[112:115], v[228:231], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[116:119], v[228:231], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[120:123], v[228:231], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[124:127], v[228:231], v[216:223]
        s_add_u32 s29, s29, 16
        s_branch .Ltile_a
.Llast_a:
        s_wait_loadcnt 0x0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[8:11], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[12:15], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[56:59], v[16:19], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[20:23], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[64:67], v[24:27], v[128:135]
        v_mul_f32 v128, s16, v128
        v_mul_f32 v129, s16, v129
        v_mul_f32 v130, s16, v130
        v_mul_f32 v131, s16, v131
        v_mul_f32 v132, s16, v132
        v_mul_f32 v133, s16, v133
        v_mul_f32 v134, s16, v134
        v_mul_f32 v135, s16, v135
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[28:31], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[32:35], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[40:43], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[64:67], v[44:47], v[136:143]
        v_mul_f32 v136, s16, v136
        v_mul_f32 v137, s16, v137
        v_mul_f32 v138, s16, v138
        v_mul_f32 v139, s16, v139
        v_mul_f32 v140, s16, v140
        v_mul_f32 v141, s16, v141
        v_mul_f32 v142, s16, v142
        v_mul_f32 v143, s16, v143
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_c
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, 0xff800000, v128, vcc_lo
        v_cndmask_b32 v136, 0xff800000, v136, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0xff800000, v129, vcc_lo
        v_cndmask_b32 v137, 0xff800000, v137, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v130, 0xff800000, v130, vcc_lo
        v_cndmask_b32 v138, 0xff800000, v138, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v131, 0xff800000, v131, vcc_lo
        v_cndmask_b32 v139, 0xff800000, v139, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, 0xff800000, v132, vcc_lo
        v_cndmask_b32 v140, 0xff800000, v140, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v133, 0xff800000, v133, vcc_lo
        v_cndmask_b32 v141, 0xff800000, v141, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v134, 0xff800000, v134, vcc_lo
        v_cndmask_b32 v142, 0xff800000, v142, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v135, 0xff800000, v135, vcc_lo
        v_cndmask_b32 v143, 0xff800000, v143, vcc_lo
.Lunmasked_c:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v128, v129
        v_max_num_f32 v236, v236, v130
        v_max_num_f32 v236, v236, v131
        v_max_num_f32 v236, v236, v132
        v_max_num_f32 v236, v236, v133
        v_max_num_f32 v236, v236, v134
        v_max_num_f32 v236, v236, v135
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v232, v236
        v_sub_f32 v237, v232, v236
        v_exp_f32 v237, v237
        v_mov_b32 v232, v236
        v_sub_f32 v128, v128, v232
        v_exp_f32 v128, v128
        v_sub_f32 v129, v129, v232
        v_exp_f32 v129, v129
        v_sub_f32 v130, v130, v232
        v_exp_f32 v130, v130
        v_sub_f32 v131, v131, v232
        v_exp_f32 v131, v131
        v_sub_f32 v132, v132, v232
        v_exp_f32 v132, v132
        v_sub_f32 v133, v133, v232
        v_exp_f32 v133, v133
        v_sub_f32 v134, v134, v232
        v_exp_f32 v134, v134
        v_sub_f32 v135, v135, v232
        v_exp_f32 v135, v135
        v_add_f32 v238, v128, v129
        v_add_f32 v238, v238, v130
        v_add_f32 v238, v238, v131
        v_add_f32 v238, v238, v132
        v_add_f32 v238, v238, v133
        v_add_f32 v238, v238, v134
        v_add_f32 v238, v238, v135
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v234, v234, v237, v238
        v_mul_f32 v144, v144, v237
        v_mul_f32 v145, v145, v237
        v_mul_f32 v146, v146, v237
        v_mul_f32 v147, v147, v237
        v_mul_f32 v148, v148, v237
        v_mul_f32 v149, v149, v237
        v_mul_f32 v150, v150, v237
        v_mul_f32 v151, v151, v237
        v_mul_f32 v152, v152, v237
        v_mul_f32 v153, v153, v237
        v_mul_f32 v154, v154, v237
        v_mul_f32 v155, v155, v237
        v_mul_f32 v156, v156, v237
        v_mul_f32 v157, v157, v237
        v_mul_f32 v158, v158, v237
        v_mul_f32 v159, v159, v237
        v_mul_f32 v160, v160, v237
        v_mul_f32 v161, v161, v237
        v_mul_f32 v162, v162, v237
        v_mul_f32 v163, v163, v237
        v_mul_f32 v164, v164, v237
        v_mul_f32 v165, v165, v237
        v_mul_f32 v166, v166, v237
        v_mul_f32 v167, v167, v237
        v_mul_f32 v168, v168, v237
        v_mul_f32 v169, v169, v237
        v_mul_f32 v170, v170, v237
        v_mul_f32 v171, v171, v237
        v_mul_f32 v172, v172, v237
        v_mul_f32 v173, v173, v237
        v_mul_f32 v174, v174, v237
        v_mul_f32 v175, v175, v237
        v_mul_f32 v176, v176, v237
        v_mul_f32 v177, v177, v237
        v_mul_f32 v178, v178, v237
        v_mul_f32 v179, v179, v237
        v_mul_f32 v180, v180, v237
        v_mul_f32 v181, v181, v237
        v_mul_f32 v182, v182, v237
        v_mul_f32 v183, v183, v237
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_pack_b32_f16 v224, v128, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_pack_b32_f16 v225, v130, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_pack_b32_f16 v226, v132, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v227, v134, v135
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v136, v137
        v_max_num_f32 v236, v236, v138
        v_max_num_f32 v236, v236, v139
        v_max_num_f32 v236, v236, v140
        v_max_num_f32 v236, v236, v141
        v_max_num_f32 v236, v236, v142
        v_max_num_f32 v236, v236, v143
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v233, v236
        v_sub_f32 v237, v233, v236
        v_exp_f32 v237, v237
        v_mov_b32 v233, v236
        v_sub_f32 v136, v136, v233
        v_exp_f32 v136, v136
        v_sub_f32 v137, v137, v233
        v_exp_f32 v137, v137
        v_sub_f32 v138, v138, v233
        v_exp_f32 v138, v138
        v_sub_f32 v139, v139, v233
        v_exp_f32 v139, v139
        v_sub_f32 v140, v140, v233
        v_exp_f32 v140, v140
        v_sub_f32 v141, v141, v233
        v_exp_f32 v141, v141
        v_sub_f32 v142, v142, v233
        v_exp_f32 v142, v142
        v_sub_f32 v143, v143, v233
        v_exp_f32 v143, v143
        v_add_f32 v238, v136, v137
        v_add_f32 v238, v238, v138
        v_add_f32 v238, v238, v139
        v_add_f32 v238, v238, v140
        v_add_f32 v238, v238, v141
        v_add_f32 v238, v238, v142
        v_add_f32 v238, v238, v143
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v235, v235, v237, v238
        v_mul_f32 v184, v184, v237
        v_mul_f32 v185, v185, v237
        v_mul_f32 v186, v186, v237
        v_mul_f32 v187, v187, v237
        v_mul_f32 v188, v188, v237
        v_mul_f32 v189, v189, v237
        v_mul_f32 v190, v190, v237
        v_mul_f32 v191, v191, v237
        v_mul_f32 v192, v192, v237
        v_mul_f32 v193, v193, v237
        v_mul_f32 v194, v194, v237
        v_mul_f32 v195, v195, v237
        v_mul_f32 v196, v196, v237
        v_mul_f32 v197, v197, v237
        v_mul_f32 v198, v198, v237
        v_mul_f32 v199, v199, v237
        v_mul_f32 v200, v200, v237
        v_mul_f32 v201, v201, v237
        v_mul_f32 v202, v202, v237
        v_mul_f32 v203, v203, v237
        v_mul_f32 v204, v204, v237
        v_mul_f32 v205, v205, v237
        v_mul_f32 v206, v206, v237
        v_mul_f32 v207, v207, v237
        v_mul_f32 v208, v208, v237
        v_mul_f32 v209, v209, v237
        v_mul_f32 v210, v210, v237
        v_mul_f32 v211, v211, v237
        v_mul_f32 v212, v212, v237
        v_mul_f32 v213, v213, v237
        v_mul_f32 v214, v214, v237
        v_mul_f32 v215, v215, v237
        v_mul_f32 v216, v216, v237
        v_mul_f32 v217, v217, v237
        v_mul_f32 v218, v218, v237
        v_mul_f32 v219, v219, v237
        v_mul_f32 v220, v220, v237
        v_mul_f32 v221, v221, v237
        v_mul_f32 v222, v222, v237
        v_mul_f32 v223, v223, v237
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_pack_b32_f16 v228, v136, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_pack_b32_f16 v229, v138, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_pack_b32_f16 v230, v140, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_pack_b32_f16 v231, v142, v143
        v_wmma_f32_16x16x16_f16 v[144:151], v[88:91], v[224:227], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[92:95], v[224:227], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[96:99], v[224:227], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[100:103], v[224:227], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[104:107], v[224:227], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[88:91], v[228:231], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[92:95], v[228:231], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[96:99], v[228:231], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[100:103], v[228:231], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[104:107], v[228:231], v[216:223]
        s_add_u32 s29, s29, 16
        s_branch .Lstore
.Llast_b:
        s_wait_loadcnt 0x0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[68:71], v[8:11], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[72:75], v[12:15], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[76:79], v[16:19], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[80:83], v[20:23], v[128:135]
        v_wmma_f32_16x16x16_f16 v[128:135], v[84:87], v[24:27], v[128:135]
        v_mul_f32 v128, s16, v128
        v_mul_f32 v129, s16, v129
        v_mul_f32 v130, s16, v130
        v_mul_f32 v131, s16, v131
        v_mul_f32 v132, s16, v132
        v_mul_f32 v133, s16, v133
        v_mul_f32 v134, s16, v134
        v_mul_f32 v135, s16, v135
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_wmma_f32_16x16x16_f16 v[136:143], v[68:71], v[28:31], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[72:75], v[32:35], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[76:79], v[36:39], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[80:83], v[40:43], v[136:143]
        v_wmma_f32_16x16x16_f16 v[136:143], v[84:87], v[44:47], v[136:143]
        v_mul_f32 v136, s16, v136
        v_mul_f32 v137, s16, v137
        v_mul_f32 v138, s16, v138
        v_mul_f32 v139, s16, v139
        v_mul_f32 v140, s16, v140
        v_mul_f32 v141, s16, v141
        v_mul_f32 v142, s16, v142
        v_mul_f32 v143, s16, v143
        // keys at or past the positions are minus infinity (only the last tile has any)
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lunmasked_d
        v_lshl_add_u32 v5, v2, 3, s29
        v_add_u32 v6, 0, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, 0xff800000, v128, vcc_lo
        v_cndmask_b32 v136, 0xff800000, v136, vcc_lo
        v_add_u32 v6, 1, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0xff800000, v129, vcc_lo
        v_cndmask_b32 v137, 0xff800000, v137, vcc_lo
        v_add_u32 v6, 2, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v130, 0xff800000, v130, vcc_lo
        v_cndmask_b32 v138, 0xff800000, v138, vcc_lo
        v_add_u32 v6, 3, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v131, 0xff800000, v131, vcc_lo
        v_cndmask_b32 v139, 0xff800000, v139, vcc_lo
        v_add_u32 v6, 4, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v132, 0xff800000, v132, vcc_lo
        v_cndmask_b32 v140, 0xff800000, v140, vcc_lo
        v_add_u32 v6, 5, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v133, 0xff800000, v133, vcc_lo
        v_cndmask_b32 v141, 0xff800000, v141, vcc_lo
        v_add_u32 v6, 6, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v134, 0xff800000, v134, vcc_lo
        v_cndmask_b32 v142, 0xff800000, v142, vcc_lo
        v_add_u32 v6, 7, v5
        v_cmp_gt_u32 vcc_lo, s12, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v135, 0xff800000, v135, vcc_lo
        v_cndmask_b32 v143, 0xff800000, v143, vcc_lo
.Lunmasked_d:
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v128, v129
        v_max_num_f32 v236, v236, v130
        v_max_num_f32 v236, v236, v131
        v_max_num_f32 v236, v236, v132
        v_max_num_f32 v236, v236, v133
        v_max_num_f32 v236, v236, v134
        v_max_num_f32 v236, v236, v135
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v232, v236
        v_sub_f32 v237, v232, v236
        v_exp_f32 v237, v237
        v_mov_b32 v232, v236
        v_sub_f32 v128, v128, v232
        v_exp_f32 v128, v128
        v_sub_f32 v129, v129, v232
        v_exp_f32 v129, v129
        v_sub_f32 v130, v130, v232
        v_exp_f32 v130, v130
        v_sub_f32 v131, v131, v232
        v_exp_f32 v131, v131
        v_sub_f32 v132, v132, v232
        v_exp_f32 v132, v132
        v_sub_f32 v133, v133, v232
        v_exp_f32 v133, v133
        v_sub_f32 v134, v134, v232
        v_exp_f32 v134, v134
        v_sub_f32 v135, v135, v232
        v_exp_f32 v135, v135
        v_add_f32 v238, v128, v129
        v_add_f32 v238, v238, v130
        v_add_f32 v238, v238, v131
        v_add_f32 v238, v238, v132
        v_add_f32 v238, v238, v133
        v_add_f32 v238, v238, v134
        v_add_f32 v238, v238, v135
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v234, v234, v237, v238
        v_mul_f32 v144, v144, v237
        v_mul_f32 v145, v145, v237
        v_mul_f32 v146, v146, v237
        v_mul_f32 v147, v147, v237
        v_mul_f32 v148, v148, v237
        v_mul_f32 v149, v149, v237
        v_mul_f32 v150, v150, v237
        v_mul_f32 v151, v151, v237
        v_mul_f32 v152, v152, v237
        v_mul_f32 v153, v153, v237
        v_mul_f32 v154, v154, v237
        v_mul_f32 v155, v155, v237
        v_mul_f32 v156, v156, v237
        v_mul_f32 v157, v157, v237
        v_mul_f32 v158, v158, v237
        v_mul_f32 v159, v159, v237
        v_mul_f32 v160, v160, v237
        v_mul_f32 v161, v161, v237
        v_mul_f32 v162, v162, v237
        v_mul_f32 v163, v163, v237
        v_mul_f32 v164, v164, v237
        v_mul_f32 v165, v165, v237
        v_mul_f32 v166, v166, v237
        v_mul_f32 v167, v167, v237
        v_mul_f32 v168, v168, v237
        v_mul_f32 v169, v169, v237
        v_mul_f32 v170, v170, v237
        v_mul_f32 v171, v171, v237
        v_mul_f32 v172, v172, v237
        v_mul_f32 v173, v173, v237
        v_mul_f32 v174, v174, v237
        v_mul_f32 v175, v175, v237
        v_mul_f32 v176, v176, v237
        v_mul_f32 v177, v177, v237
        v_mul_f32 v178, v178, v237
        v_mul_f32 v179, v179, v237
        v_mul_f32 v180, v180, v237
        v_mul_f32 v181, v181, v237
        v_mul_f32 v182, v182, v237
        v_mul_f32 v183, v183, v237
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_pack_b32_f16 v224, v128, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_pack_b32_f16 v225, v130, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_pack_b32_f16 v226, v132, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_pack_b32_f16 v227, v134, v135
        // the tile's maximum over this query's sixteen keys, the lane pair folded
        v_max_num_f32 v236, v136, v137
        v_max_num_f32 v236, v236, v138
        v_max_num_f32 v236, v236, v139
        v_max_num_f32 v236, v236, v140
        v_max_num_f32 v236, v236, v141
        v_max_num_f32 v236, v236, v142
        v_max_num_f32 v236, v236, v143
        v_permlanex16_b32 v237, v236, s26, s27
        v_max_num_f32 v236, v236, v237
        // m' and the rescale 2^(m - m'); a first tile's m is minus infinity
        v_max_num_f32 v236, v233, v236
        v_sub_f32 v237, v233, v236
        v_exp_f32 v237, v237
        v_mov_b32 v233, v236
        v_sub_f32 v136, v136, v233
        v_exp_f32 v136, v136
        v_sub_f32 v137, v137, v233
        v_exp_f32 v137, v137
        v_sub_f32 v138, v138, v233
        v_exp_f32 v138, v138
        v_sub_f32 v139, v139, v233
        v_exp_f32 v139, v139
        v_sub_f32 v140, v140, v233
        v_exp_f32 v140, v140
        v_sub_f32 v141, v141, v233
        v_exp_f32 v141, v141
        v_sub_f32 v142, v142, v233
        v_exp_f32 v142, v142
        v_sub_f32 v143, v143, v233
        v_exp_f32 v143, v143
        v_add_f32 v238, v136, v137
        v_add_f32 v238, v238, v138
        v_add_f32 v238, v238, v139
        v_add_f32 v238, v238, v140
        v_add_f32 v238, v238, v141
        v_add_f32 v238, v238, v142
        v_add_f32 v238, v238, v143
        v_permlanex16_b32 v239, v238, s26, s27
        v_add_f32 v238, v238, v239
        v_fma_f32 v235, v235, v237, v238
        v_mul_f32 v184, v184, v237
        v_mul_f32 v185, v185, v237
        v_mul_f32 v186, v186, v237
        v_mul_f32 v187, v187, v237
        v_mul_f32 v188, v188, v237
        v_mul_f32 v189, v189, v237
        v_mul_f32 v190, v190, v237
        v_mul_f32 v191, v191, v237
        v_mul_f32 v192, v192, v237
        v_mul_f32 v193, v193, v237
        v_mul_f32 v194, v194, v237
        v_mul_f32 v195, v195, v237
        v_mul_f32 v196, v196, v237
        v_mul_f32 v197, v197, v237
        v_mul_f32 v198, v198, v237
        v_mul_f32 v199, v199, v237
        v_mul_f32 v200, v200, v237
        v_mul_f32 v201, v201, v237
        v_mul_f32 v202, v202, v237
        v_mul_f32 v203, v203, v237
        v_mul_f32 v204, v204, v237
        v_mul_f32 v205, v205, v237
        v_mul_f32 v206, v206, v237
        v_mul_f32 v207, v207, v237
        v_mul_f32 v208, v208, v237
        v_mul_f32 v209, v209, v237
        v_mul_f32 v210, v210, v237
        v_mul_f32 v211, v211, v237
        v_mul_f32 v212, v212, v237
        v_mul_f32 v213, v213, v237
        v_mul_f32 v214, v214, v237
        v_mul_f32 v215, v215, v237
        v_mul_f32 v216, v216, v237
        v_mul_f32 v217, v217, v237
        v_mul_f32 v218, v218, v237
        v_mul_f32 v219, v219, v237
        v_mul_f32 v220, v220, v237
        v_mul_f32 v221, v221, v237
        v_mul_f32 v222, v222, v237
        v_mul_f32 v223, v223, v237
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_pack_b32_f16 v228, v136, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_pack_b32_f16 v229, v138, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_pack_b32_f16 v230, v140, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_pack_b32_f16 v231, v142, v143
        v_wmma_f32_16x16x16_f16 v[144:151], v[108:111], v[224:227], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[112:115], v[224:227], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[116:119], v[224:227], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[120:123], v[224:227], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[124:127], v[224:227], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[108:111], v[228:231], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[112:115], v[228:231], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[116:119], v[228:231], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[120:123], v[228:231], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[124:127], v[228:231], v[216:223]
        s_add_u32 s29, s29, 16
.Lstore:
        // O / Σp into half precision: lane (r, h) holds query r's eight dimensions 8h .. 8h + 7
        // of every dimension tile
        v_add_u32 v3, s20, v1
        v_rcp_f32 v236, v234
        v_cmp_gt_u32 vcc_lo, s12, v3
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lskip_0
        v_mul_lo_u32 v237, v3, s22
        v_add_u32 v237, v237, v7
        v_mul_f32 v144, v144, v236
        v_cvt_f16_f32 v144, v144
        v_mul_f32 v145, v145, v236
        v_cvt_f16_f32 v145, v145
        v_mul_f32 v146, v146, v236
        v_cvt_f16_f32 v146, v146
        v_mul_f32 v147, v147, v236
        v_cvt_f16_f32 v147, v147
        v_mul_f32 v148, v148, v236
        v_cvt_f16_f32 v148, v148
        v_mul_f32 v149, v149, v236
        v_cvt_f16_f32 v149, v149
        v_mul_f32 v150, v150, v236
        v_cvt_f16_f32 v150, v150
        v_mul_f32 v151, v151, v236
        v_cvt_f16_f32 v151, v151
        v_pack_b32_f16 v238, v144, v145
        v_pack_b32_f16 v239, v146, v147
        v_pack_b32_f16 v240, v148, v149
        v_pack_b32_f16 v241, v150, v151
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:0
        v_mul_f32 v152, v152, v236
        v_cvt_f16_f32 v152, v152
        v_mul_f32 v153, v153, v236
        v_cvt_f16_f32 v153, v153
        v_mul_f32 v154, v154, v236
        v_cvt_f16_f32 v154, v154
        v_mul_f32 v155, v155, v236
        v_cvt_f16_f32 v155, v155
        v_mul_f32 v156, v156, v236
        v_cvt_f16_f32 v156, v156
        v_mul_f32 v157, v157, v236
        v_cvt_f16_f32 v157, v157
        v_mul_f32 v158, v158, v236
        v_cvt_f16_f32 v158, v158
        v_mul_f32 v159, v159, v236
        v_cvt_f16_f32 v159, v159
        v_pack_b32_f16 v238, v152, v153
        v_pack_b32_f16 v239, v154, v155
        v_pack_b32_f16 v240, v156, v157
        v_pack_b32_f16 v241, v158, v159
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:32
        v_mul_f32 v160, v160, v236
        v_cvt_f16_f32 v160, v160
        v_mul_f32 v161, v161, v236
        v_cvt_f16_f32 v161, v161
        v_mul_f32 v162, v162, v236
        v_cvt_f16_f32 v162, v162
        v_mul_f32 v163, v163, v236
        v_cvt_f16_f32 v163, v163
        v_mul_f32 v164, v164, v236
        v_cvt_f16_f32 v164, v164
        v_mul_f32 v165, v165, v236
        v_cvt_f16_f32 v165, v165
        v_mul_f32 v166, v166, v236
        v_cvt_f16_f32 v166, v166
        v_mul_f32 v167, v167, v236
        v_cvt_f16_f32 v167, v167
        v_pack_b32_f16 v238, v160, v161
        v_pack_b32_f16 v239, v162, v163
        v_pack_b32_f16 v240, v164, v165
        v_pack_b32_f16 v241, v166, v167
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:64
        v_mul_f32 v168, v168, v236
        v_cvt_f16_f32 v168, v168
        v_mul_f32 v169, v169, v236
        v_cvt_f16_f32 v169, v169
        v_mul_f32 v170, v170, v236
        v_cvt_f16_f32 v170, v170
        v_mul_f32 v171, v171, v236
        v_cvt_f16_f32 v171, v171
        v_mul_f32 v172, v172, v236
        v_cvt_f16_f32 v172, v172
        v_mul_f32 v173, v173, v236
        v_cvt_f16_f32 v173, v173
        v_mul_f32 v174, v174, v236
        v_cvt_f16_f32 v174, v174
        v_mul_f32 v175, v175, v236
        v_cvt_f16_f32 v175, v175
        v_pack_b32_f16 v238, v168, v169
        v_pack_b32_f16 v239, v170, v171
        v_pack_b32_f16 v240, v172, v173
        v_pack_b32_f16 v241, v174, v175
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:96
        v_mul_f32 v176, v176, v236
        v_cvt_f16_f32 v176, v176
        v_mul_f32 v177, v177, v236
        v_cvt_f16_f32 v177, v177
        v_mul_f32 v178, v178, v236
        v_cvt_f16_f32 v178, v178
        v_mul_f32 v179, v179, v236
        v_cvt_f16_f32 v179, v179
        v_mul_f32 v180, v180, v236
        v_cvt_f16_f32 v180, v180
        v_mul_f32 v181, v181, v236
        v_cvt_f16_f32 v181, v181
        v_mul_f32 v182, v182, v236
        v_cvt_f16_f32 v182, v182
        v_mul_f32 v183, v183, v236
        v_cvt_f16_f32 v183, v183
        v_pack_b32_f16 v238, v176, v177
        v_pack_b32_f16 v239, v178, v179
        v_pack_b32_f16 v240, v180, v181
        v_pack_b32_f16 v241, v182, v183
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:128
.Lskip_0:
        s_mov_b32 exec_lo, s31
        v_add_u32 v3, 16, v3
        v_rcp_f32 v236, v235
        v_cmp_gt_u32 vcc_lo, s12, v3
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lskip_1
        v_mul_lo_u32 v237, v3, s22
        v_add_u32 v237, v237, v7
        v_mul_f32 v184, v184, v236
        v_cvt_f16_f32 v184, v184
        v_mul_f32 v185, v185, v236
        v_cvt_f16_f32 v185, v185
        v_mul_f32 v186, v186, v236
        v_cvt_f16_f32 v186, v186
        v_mul_f32 v187, v187, v236
        v_cvt_f16_f32 v187, v187
        v_mul_f32 v188, v188, v236
        v_cvt_f16_f32 v188, v188
        v_mul_f32 v189, v189, v236
        v_cvt_f16_f32 v189, v189
        v_mul_f32 v190, v190, v236
        v_cvt_f16_f32 v190, v190
        v_mul_f32 v191, v191, v236
        v_cvt_f16_f32 v191, v191
        v_pack_b32_f16 v238, v184, v185
        v_pack_b32_f16 v239, v186, v187
        v_pack_b32_f16 v240, v188, v189
        v_pack_b32_f16 v241, v190, v191
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:0
        v_mul_f32 v192, v192, v236
        v_cvt_f16_f32 v192, v192
        v_mul_f32 v193, v193, v236
        v_cvt_f16_f32 v193, v193
        v_mul_f32 v194, v194, v236
        v_cvt_f16_f32 v194, v194
        v_mul_f32 v195, v195, v236
        v_cvt_f16_f32 v195, v195
        v_mul_f32 v196, v196, v236
        v_cvt_f16_f32 v196, v196
        v_mul_f32 v197, v197, v236
        v_cvt_f16_f32 v197, v197
        v_mul_f32 v198, v198, v236
        v_cvt_f16_f32 v198, v198
        v_mul_f32 v199, v199, v236
        v_cvt_f16_f32 v199, v199
        v_pack_b32_f16 v238, v192, v193
        v_pack_b32_f16 v239, v194, v195
        v_pack_b32_f16 v240, v196, v197
        v_pack_b32_f16 v241, v198, v199
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:32
        v_mul_f32 v200, v200, v236
        v_cvt_f16_f32 v200, v200
        v_mul_f32 v201, v201, v236
        v_cvt_f16_f32 v201, v201
        v_mul_f32 v202, v202, v236
        v_cvt_f16_f32 v202, v202
        v_mul_f32 v203, v203, v236
        v_cvt_f16_f32 v203, v203
        v_mul_f32 v204, v204, v236
        v_cvt_f16_f32 v204, v204
        v_mul_f32 v205, v205, v236
        v_cvt_f16_f32 v205, v205
        v_mul_f32 v206, v206, v236
        v_cvt_f16_f32 v206, v206
        v_mul_f32 v207, v207, v236
        v_cvt_f16_f32 v207, v207
        v_pack_b32_f16 v238, v200, v201
        v_pack_b32_f16 v239, v202, v203
        v_pack_b32_f16 v240, v204, v205
        v_pack_b32_f16 v241, v206, v207
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:64
        v_mul_f32 v208, v208, v236
        v_cvt_f16_f32 v208, v208
        v_mul_f32 v209, v209, v236
        v_cvt_f16_f32 v209, v209
        v_mul_f32 v210, v210, v236
        v_cvt_f16_f32 v210, v210
        v_mul_f32 v211, v211, v236
        v_cvt_f16_f32 v211, v211
        v_mul_f32 v212, v212, v236
        v_cvt_f16_f32 v212, v212
        v_mul_f32 v213, v213, v236
        v_cvt_f16_f32 v213, v213
        v_mul_f32 v214, v214, v236
        v_cvt_f16_f32 v214, v214
        v_mul_f32 v215, v215, v236
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v238, v208, v209
        v_pack_b32_f16 v239, v210, v211
        v_pack_b32_f16 v240, v212, v213
        v_pack_b32_f16 v241, v214, v215
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:96
        v_mul_f32 v216, v216, v236
        v_cvt_f16_f32 v216, v216
        v_mul_f32 v217, v217, v236
        v_cvt_f16_f32 v217, v217
        v_mul_f32 v218, v218, v236
        v_cvt_f16_f32 v218, v218
        v_mul_f32 v219, v219, v236
        v_cvt_f16_f32 v219, v219
        v_mul_f32 v220, v220, v236
        v_cvt_f16_f32 v220, v220
        v_mul_f32 v221, v221, v236
        v_cvt_f16_f32 v221, v221
        v_mul_f32 v222, v222, v236
        v_cvt_f16_f32 v222, v222
        v_mul_f32 v223, v223, v236
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v238, v216, v217
        v_pack_b32_f16 v239, v218, v219
        v_pack_b32_f16 v240, v220, v221
        v_pack_b32_f16 v241, v222, v223
        global_store_dwordx4 v237, v[238:241], s[10:11] offset:128
.Lskip_1:
        s_mov_b32 exec_lo, s31
        v_add_u32 v3, 16, v3
        s_endpgm
