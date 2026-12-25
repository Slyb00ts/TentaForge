// =============================================================================
// File: nano_tower_attend_gfx1201_v1.s
// Description: NemoChonk Nano's vision tower: the attention of sixteen queries of one head over every patch on v_wmma_f32_16x16x16_f16, answered as Q16B32 token tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_tower_attend_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // s12 patches, s13 tiles, s14 the scale; s16 the head, s17 the tile of the queries
        s_mov_b32 s28, ttmp9
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v2, s13
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v4
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s13, v2
        v_sub_u32 v3, v4, v3
        v_cmp_ge_u32 vcc_lo, v3, s13
        v_mov_b32 v4, s13
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v3, v3, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v2, v2, v4
        v_readfirstlane_b32 s16, v2
        v_readfirstlane_b32 s17, v3
        s_mov_b32 s76, 0x76543210
        s_mov_b32 s77, 0xfedcba98
        s_mul_i32 s18, s16, s13
        s_mul_hi_u32 s19, s18, 4096
        s_mul_i32 s18, s18, 4096
        s_add_u32 s4, s4, s18
        s_addc_u32 s5, s5, s19
        s_add_u32 s6, s6, s18
        s_addc_u32 s7, s7, s19
        s_add_u32 s8, s8, s18
        s_addc_u32 s9, s9, s19
        s_lshl_b32 s18, s17, 12
        s_add_u32 s4, s4, s18
        s_addc_u32 s5, s5, 0
        v_lshlrev_b32 v1, 4, v0
        // a transposing load takes from lane d the row 8 (d / 16) + d % 8 and the half (d / 8) % 2
        v_and_b32 v2, 7, v0
        v_lshrrev_b32 v3, 4, v0
        v_lshl_add_u32 v2, v3, 3, v2
        v_bfe_u32 v3, v0, 3, 1
        v_lshl_add_u32 v2, v3, 4, v2
        v_lshlrev_b32 v2, 4, v2
        global_load_dwordx4 v[8:11], v1, s[4:5] offset:0
        global_load_dwordx4 v[12:15], v1, s[4:5] offset:512
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:1024
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:1536
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:2048
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:2560
        global_load_dwordx4 v[32:35], v1, s[4:5] offset:3072
        global_load_dwordx4 v[36:39], v1, s[4:5] offset:3584
        v_mov_b32 v244, 0xff800000
        v_mov_b32 v245, 0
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
        v_mov_b32 v224, 0
        v_mov_b32 v225, 0
        v_mov_b32 v226, 0
        v_mov_b32 v227, 0
        v_mov_b32 v228, 0
        v_mov_b32 v229, 0
        v_mov_b32 v230, 0
        v_mov_b32 v231, 0
        v_mov_b32 v232, 0
        v_mov_b32 v233, 0
        v_mov_b32 v234, 0
        v_mov_b32 v235, 0
        v_mov_b32 v236, 0
        v_mov_b32 v237, 0
        v_mov_b32 v238, 0
        v_mov_b32 v239, 0
        // s25 the key tiles left, s29 the first key of the tile at hand
        s_mov_b32 s25, s13
        s_mov_b32 s29, 0
        global_load_dwordx4 v[40:43], v1, s[6:7] offset:0
        global_load_dwordx4 v[44:47], v1, s[6:7] offset:512
        global_load_dwordx4 v[48:51], v1, s[6:7] offset:1024
        global_load_dwordx4 v[52:55], v1, s[6:7] offset:1536
        global_load_dwordx4 v[56:59], v1, s[6:7] offset:2048
        global_load_dwordx4 v[60:63], v1, s[6:7] offset:2560
        global_load_dwordx4 v[64:67], v1, s[6:7] offset:3072
        global_load_dwordx4 v[68:71], v1, s[6:7] offset:3584
        global_load_tr_b128 v[104:107], v2, s[8:9] offset:0
        global_load_tr_b128 v[108:111], v2, s[8:9] offset:512
        global_load_tr_b128 v[112:115], v2, s[8:9] offset:1024
        global_load_tr_b128 v[116:119], v2, s[8:9] offset:1536
        global_load_tr_b128 v[120:123], v2, s[8:9] offset:2048
        global_load_tr_b128 v[124:127], v2, s[8:9] offset:2560
        global_load_tr_b128 v[128:131], v2, s[8:9] offset:3072
        global_load_tr_b128 v[132:135], v2, s[8:9] offset:3584
        s_add_u32 s6, s6, 4096
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 4096
        s_addc_u32 s9, s9, 0
.Ltile:
        s_sub_u32 s25, s25, 1
        s_cmp_eq_u32 s25, 0
        s_cbranch_scc1 .Llast0
        global_load_dwordx4 v[72:75], v1, s[6:7] offset:0
        global_load_dwordx4 v[76:79], v1, s[6:7] offset:512
        global_load_dwordx4 v[80:83], v1, s[6:7] offset:1024
        global_load_dwordx4 v[84:87], v1, s[6:7] offset:1536
        global_load_dwordx4 v[88:91], v1, s[6:7] offset:2048
        global_load_dwordx4 v[92:95], v1, s[6:7] offset:2560
        global_load_dwordx4 v[96:99], v1, s[6:7] offset:3072
        global_load_dwordx4 v[100:103], v1, s[6:7] offset:3584
        global_load_tr_b128 v[136:139], v2, s[8:9] offset:0
        global_load_tr_b128 v[140:143], v2, s[8:9] offset:512
        global_load_tr_b128 v[144:147], v2, s[8:9] offset:1024
        global_load_tr_b128 v[148:151], v2, s[8:9] offset:1536
        global_load_tr_b128 v[152:155], v2, s[8:9] offset:2048
        global_load_tr_b128 v[156:159], v2, s[8:9] offset:2560
        global_load_tr_b128 v[160:163], v2, s[8:9] offset:3072
        global_load_tr_b128 v[164:167], v2, s[8:9] offset:3584
        s_add_u32 s6, s6, 4096
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 4096
        s_addc_u32 s9, s9, 0
        s_wait_loadcnt 0x10
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[8:11], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[44:47], v[12:15], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[16:19], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[20:23], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[24:27], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[28:31], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[64:67], v[32:35], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[68:71], v[36:39], v[168:175]
        v_mul_f32 v168, s14, v168
        v_mul_f32 v169, s14, v169
        v_mul_f32 v170, s14, v170
        v_mul_f32 v171, s14, v171
        v_mul_f32 v172, s14, v172
        v_mul_f32 v173, s14, v173
        v_mul_f32 v174, s14, v174
        v_mul_f32 v175, s14, v175
        // a key past the last patch has no share, and only the last tile has any
        s_wait_alu 0xfffe
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lall_more0
        v_lshrrev_b32 v3, 4, v0
        v_lshl_add_u32 v3, v3, 3, s29
        v_add_nc_u32 v4, 0, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v168, 0xff800000, v168, vcc_lo
        v_add_nc_u32 v4, 1, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v169, 0xff800000, v169, vcc_lo
        v_add_nc_u32 v4, 2, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v170, 0xff800000, v170, vcc_lo
        v_add_nc_u32 v4, 3, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v171, 0xff800000, v171, vcc_lo
        v_add_nc_u32 v4, 4, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v172, 0xff800000, v172, vcc_lo
        v_add_nc_u32 v4, 5, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v173, 0xff800000, v173, vcc_lo
        v_add_nc_u32 v4, 6, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v174, 0xff800000, v174, vcc_lo
        v_add_nc_u32 v4, 7, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v175, 0xff800000, v175, vcc_lo
.Lall_more0:
        v_max_num_f32 v246, v168, v169
        v_max_num_f32 v246, v246, v170
        v_max_num_f32 v246, v246, v171
        v_max_num_f32 v246, v246, v172
        v_max_num_f32 v246, v246, v173
        v_max_num_f32 v246, v246, v174
        v_max_num_f32 v246, v246, v175
        v_permlanex16_b32 v249, v246, s76, s77
        v_max_num_f32 v246, v246, v249
        v_max_num_f32 v246, v244, v246
        v_sub_f32 v247, v244, v246
        v_exp_f32 v247, v247
        v_cmp_lt_f32 vcc_lo, v244, v246
        v_mov_b32 v244, v246
        v_sub_f32 v168, v168, v244
        v_sub_f32 v169, v169, v244
        v_sub_f32 v170, v170, v244
        v_sub_f32 v171, v171, v244
        v_sub_f32 v172, v172, v244
        v_sub_f32 v173, v173, v244
        v_sub_f32 v174, v174, v244
        v_sub_f32 v175, v175, v244
        v_exp_f32 v168, v168
        v_exp_f32 v169, v169
        v_exp_f32 v170, v170
        v_exp_f32 v171, v171
        v_exp_f32 v172, v172
        v_exp_f32 v173, v173
        v_exp_f32 v174, v174
        v_exp_f32 v175, v175
        v_fma_mixlo_f16 v240, v168, 1.0, 0
        v_fma_mixhi_f16 v240, v169, 1.0, 0
        v_fma_mixlo_f16 v241, v170, 1.0, 0
        v_fma_mixhi_f16 v241, v171, 1.0, 0
        v_fma_mixlo_f16 v242, v172, 1.0, 0
        v_fma_mixhi_f16 v242, v173, 1.0, 0
        v_fma_mixlo_f16 v243, v174, 1.0, 0
        v_fma_mixhi_f16 v243, v175, 1.0, 0
        // the sum of the shares as they were rounded
        v_fma_mix_f32 v248, v240, 1.0, 0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v240, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_permlanex16_b32 v249, v248, s76, s77
        v_add_f32 v248, v248, v249
        // where no query of the wave has a larger score, no sum is scaled
        s_cbranch_vccz .Lkept_more0
        v_mul_f32 v245, v245, v247
        v_mul_f32 v176, v176, v247
        v_mul_f32 v177, v177, v247
        v_mul_f32 v178, v178, v247
        v_mul_f32 v179, v179, v247
        v_mul_f32 v180, v180, v247
        v_mul_f32 v181, v181, v247
        v_mul_f32 v182, v182, v247
        v_mul_f32 v183, v183, v247
        v_mul_f32 v184, v184, v247
        v_mul_f32 v185, v185, v247
        v_mul_f32 v186, v186, v247
        v_mul_f32 v187, v187, v247
        v_mul_f32 v188, v188, v247
        v_mul_f32 v189, v189, v247
        v_mul_f32 v190, v190, v247
        v_mul_f32 v191, v191, v247
        v_mul_f32 v192, v192, v247
        v_mul_f32 v193, v193, v247
        v_mul_f32 v194, v194, v247
        v_mul_f32 v195, v195, v247
        v_mul_f32 v196, v196, v247
        v_mul_f32 v197, v197, v247
        v_mul_f32 v198, v198, v247
        v_mul_f32 v199, v199, v247
        v_mul_f32 v200, v200, v247
        v_mul_f32 v201, v201, v247
        v_mul_f32 v202, v202, v247
        v_mul_f32 v203, v203, v247
        v_mul_f32 v204, v204, v247
        v_mul_f32 v205, v205, v247
        v_mul_f32 v206, v206, v247
        v_mul_f32 v207, v207, v247
        v_mul_f32 v208, v208, v247
        v_mul_f32 v209, v209, v247
        v_mul_f32 v210, v210, v247
        v_mul_f32 v211, v211, v247
        v_mul_f32 v212, v212, v247
        v_mul_f32 v213, v213, v247
        v_mul_f32 v214, v214, v247
        v_mul_f32 v215, v215, v247
        v_mul_f32 v216, v216, v247
        v_mul_f32 v217, v217, v247
        v_mul_f32 v218, v218, v247
        v_mul_f32 v219, v219, v247
        v_mul_f32 v220, v220, v247
        v_mul_f32 v221, v221, v247
        v_mul_f32 v222, v222, v247
        v_mul_f32 v223, v223, v247
        v_mul_f32 v224, v224, v247
        v_mul_f32 v225, v225, v247
        v_mul_f32 v226, v226, v247
        v_mul_f32 v227, v227, v247
        v_mul_f32 v228, v228, v247
        v_mul_f32 v229, v229, v247
        v_mul_f32 v230, v230, v247
        v_mul_f32 v231, v231, v247
        v_mul_f32 v232, v232, v247
        v_mul_f32 v233, v233, v247
        v_mul_f32 v234, v234, v247
        v_mul_f32 v235, v235, v247
        v_mul_f32 v236, v236, v247
        v_mul_f32 v237, v237, v247
        v_mul_f32 v238, v238, v247
        v_mul_f32 v239, v239, v247
.Lkept_more0:
        v_add_f32 v245, v245, v248
        v_wmma_f32_16x16x16_f16 v[176:183], v[104:107], v[240:243], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[108:111], v[240:243], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[112:115], v[240:243], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[116:119], v[240:243], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[120:123], v[240:243], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[124:127], v[240:243], v[216:223]
        v_wmma_f32_16x16x16_f16 v[224:231], v[128:131], v[240:243], v[224:231]
        v_wmma_f32_16x16x16_f16 v[232:239], v[132:135], v[240:243], v[232:239]
        s_add_u32 s29, s29, 16
        s_sub_u32 s25, s25, 1
        s_cmp_eq_u32 s25, 0
        s_cbranch_scc1 .Llast1
        global_load_dwordx4 v[40:43], v1, s[6:7] offset:0
        global_load_dwordx4 v[44:47], v1, s[6:7] offset:512
        global_load_dwordx4 v[48:51], v1, s[6:7] offset:1024
        global_load_dwordx4 v[52:55], v1, s[6:7] offset:1536
        global_load_dwordx4 v[56:59], v1, s[6:7] offset:2048
        global_load_dwordx4 v[60:63], v1, s[6:7] offset:2560
        global_load_dwordx4 v[64:67], v1, s[6:7] offset:3072
        global_load_dwordx4 v[68:71], v1, s[6:7] offset:3584
        global_load_tr_b128 v[104:107], v2, s[8:9] offset:0
        global_load_tr_b128 v[108:111], v2, s[8:9] offset:512
        global_load_tr_b128 v[112:115], v2, s[8:9] offset:1024
        global_load_tr_b128 v[116:119], v2, s[8:9] offset:1536
        global_load_tr_b128 v[120:123], v2, s[8:9] offset:2048
        global_load_tr_b128 v[124:127], v2, s[8:9] offset:2560
        global_load_tr_b128 v[128:131], v2, s[8:9] offset:3072
        global_load_tr_b128 v[132:135], v2, s[8:9] offset:3584
        s_add_u32 s6, s6, 4096
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, 4096
        s_addc_u32 s9, s9, 0
        s_wait_loadcnt 0x10
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_wmma_f32_16x16x16_f16 v[168:175], v[72:75], v[8:11], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[76:79], v[12:15], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[80:83], v[16:19], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[84:87], v[20:23], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[88:91], v[24:27], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[92:95], v[28:31], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[96:99], v[32:35], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[100:103], v[36:39], v[168:175]
        v_mul_f32 v168, s14, v168
        v_mul_f32 v169, s14, v169
        v_mul_f32 v170, s14, v170
        v_mul_f32 v171, s14, v171
        v_mul_f32 v172, s14, v172
        v_mul_f32 v173, s14, v173
        v_mul_f32 v174, s14, v174
        v_mul_f32 v175, s14, v175
        // a key past the last patch has no share, and only the last tile has any
        s_wait_alu 0xfffe
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lall_more1
        v_lshrrev_b32 v3, 4, v0
        v_lshl_add_u32 v3, v3, 3, s29
        v_add_nc_u32 v4, 0, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v168, 0xff800000, v168, vcc_lo
        v_add_nc_u32 v4, 1, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v169, 0xff800000, v169, vcc_lo
        v_add_nc_u32 v4, 2, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v170, 0xff800000, v170, vcc_lo
        v_add_nc_u32 v4, 3, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v171, 0xff800000, v171, vcc_lo
        v_add_nc_u32 v4, 4, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v172, 0xff800000, v172, vcc_lo
        v_add_nc_u32 v4, 5, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v173, 0xff800000, v173, vcc_lo
        v_add_nc_u32 v4, 6, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v174, 0xff800000, v174, vcc_lo
        v_add_nc_u32 v4, 7, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v175, 0xff800000, v175, vcc_lo
.Lall_more1:
        v_max_num_f32 v246, v168, v169
        v_max_num_f32 v246, v246, v170
        v_max_num_f32 v246, v246, v171
        v_max_num_f32 v246, v246, v172
        v_max_num_f32 v246, v246, v173
        v_max_num_f32 v246, v246, v174
        v_max_num_f32 v246, v246, v175
        v_permlanex16_b32 v249, v246, s76, s77
        v_max_num_f32 v246, v246, v249
        v_max_num_f32 v246, v244, v246
        v_sub_f32 v247, v244, v246
        v_exp_f32 v247, v247
        v_cmp_lt_f32 vcc_lo, v244, v246
        v_mov_b32 v244, v246
        v_sub_f32 v168, v168, v244
        v_sub_f32 v169, v169, v244
        v_sub_f32 v170, v170, v244
        v_sub_f32 v171, v171, v244
        v_sub_f32 v172, v172, v244
        v_sub_f32 v173, v173, v244
        v_sub_f32 v174, v174, v244
        v_sub_f32 v175, v175, v244
        v_exp_f32 v168, v168
        v_exp_f32 v169, v169
        v_exp_f32 v170, v170
        v_exp_f32 v171, v171
        v_exp_f32 v172, v172
        v_exp_f32 v173, v173
        v_exp_f32 v174, v174
        v_exp_f32 v175, v175
        v_fma_mixlo_f16 v240, v168, 1.0, 0
        v_fma_mixhi_f16 v240, v169, 1.0, 0
        v_fma_mixlo_f16 v241, v170, 1.0, 0
        v_fma_mixhi_f16 v241, v171, 1.0, 0
        v_fma_mixlo_f16 v242, v172, 1.0, 0
        v_fma_mixhi_f16 v242, v173, 1.0, 0
        v_fma_mixlo_f16 v243, v174, 1.0, 0
        v_fma_mixhi_f16 v243, v175, 1.0, 0
        // the sum of the shares as they were rounded
        v_fma_mix_f32 v248, v240, 1.0, 0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v240, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_permlanex16_b32 v249, v248, s76, s77
        v_add_f32 v248, v248, v249
        // where no query of the wave has a larger score, no sum is scaled
        s_cbranch_vccz .Lkept_more1
        v_mul_f32 v245, v245, v247
        v_mul_f32 v176, v176, v247
        v_mul_f32 v177, v177, v247
        v_mul_f32 v178, v178, v247
        v_mul_f32 v179, v179, v247
        v_mul_f32 v180, v180, v247
        v_mul_f32 v181, v181, v247
        v_mul_f32 v182, v182, v247
        v_mul_f32 v183, v183, v247
        v_mul_f32 v184, v184, v247
        v_mul_f32 v185, v185, v247
        v_mul_f32 v186, v186, v247
        v_mul_f32 v187, v187, v247
        v_mul_f32 v188, v188, v247
        v_mul_f32 v189, v189, v247
        v_mul_f32 v190, v190, v247
        v_mul_f32 v191, v191, v247
        v_mul_f32 v192, v192, v247
        v_mul_f32 v193, v193, v247
        v_mul_f32 v194, v194, v247
        v_mul_f32 v195, v195, v247
        v_mul_f32 v196, v196, v247
        v_mul_f32 v197, v197, v247
        v_mul_f32 v198, v198, v247
        v_mul_f32 v199, v199, v247
        v_mul_f32 v200, v200, v247
        v_mul_f32 v201, v201, v247
        v_mul_f32 v202, v202, v247
        v_mul_f32 v203, v203, v247
        v_mul_f32 v204, v204, v247
        v_mul_f32 v205, v205, v247
        v_mul_f32 v206, v206, v247
        v_mul_f32 v207, v207, v247
        v_mul_f32 v208, v208, v247
        v_mul_f32 v209, v209, v247
        v_mul_f32 v210, v210, v247
        v_mul_f32 v211, v211, v247
        v_mul_f32 v212, v212, v247
        v_mul_f32 v213, v213, v247
        v_mul_f32 v214, v214, v247
        v_mul_f32 v215, v215, v247
        v_mul_f32 v216, v216, v247
        v_mul_f32 v217, v217, v247
        v_mul_f32 v218, v218, v247
        v_mul_f32 v219, v219, v247
        v_mul_f32 v220, v220, v247
        v_mul_f32 v221, v221, v247
        v_mul_f32 v222, v222, v247
        v_mul_f32 v223, v223, v247
        v_mul_f32 v224, v224, v247
        v_mul_f32 v225, v225, v247
        v_mul_f32 v226, v226, v247
        v_mul_f32 v227, v227, v247
        v_mul_f32 v228, v228, v247
        v_mul_f32 v229, v229, v247
        v_mul_f32 v230, v230, v247
        v_mul_f32 v231, v231, v247
        v_mul_f32 v232, v232, v247
        v_mul_f32 v233, v233, v247
        v_mul_f32 v234, v234, v247
        v_mul_f32 v235, v235, v247
        v_mul_f32 v236, v236, v247
        v_mul_f32 v237, v237, v247
        v_mul_f32 v238, v238, v247
        v_mul_f32 v239, v239, v247
.Lkept_more1:
        v_add_f32 v245, v245, v248
        v_wmma_f32_16x16x16_f16 v[176:183], v[136:139], v[240:243], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[140:143], v[240:243], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[144:147], v[240:243], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[148:151], v[240:243], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[152:155], v[240:243], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[156:159], v[240:243], v[216:223]
        v_wmma_f32_16x16x16_f16 v[224:231], v[160:163], v[240:243], v[224:231]
        v_wmma_f32_16x16x16_f16 v[232:239], v[164:167], v[240:243], v[232:239]
        s_add_u32 s29, s29, 16
        s_branch .Ltile
.Llast0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_wmma_f32_16x16x16_f16 v[168:175], v[40:43], v[8:11], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[44:47], v[12:15], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[16:19], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[20:23], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[24:27], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[28:31], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[64:67], v[32:35], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[68:71], v[36:39], v[168:175]
        v_mul_f32 v168, s14, v168
        v_mul_f32 v169, s14, v169
        v_mul_f32 v170, s14, v170
        v_mul_f32 v171, s14, v171
        v_mul_f32 v172, s14, v172
        v_mul_f32 v173, s14, v173
        v_mul_f32 v174, s14, v174
        v_mul_f32 v175, s14, v175
        // a key past the last patch has no share, and only the last tile has any
        s_wait_alu 0xfffe
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lall_last0
        v_lshrrev_b32 v3, 4, v0
        v_lshl_add_u32 v3, v3, 3, s29
        v_add_nc_u32 v4, 0, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v168, 0xff800000, v168, vcc_lo
        v_add_nc_u32 v4, 1, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v169, 0xff800000, v169, vcc_lo
        v_add_nc_u32 v4, 2, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v170, 0xff800000, v170, vcc_lo
        v_add_nc_u32 v4, 3, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v171, 0xff800000, v171, vcc_lo
        v_add_nc_u32 v4, 4, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v172, 0xff800000, v172, vcc_lo
        v_add_nc_u32 v4, 5, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v173, 0xff800000, v173, vcc_lo
        v_add_nc_u32 v4, 6, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v174, 0xff800000, v174, vcc_lo
        v_add_nc_u32 v4, 7, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v175, 0xff800000, v175, vcc_lo
.Lall_last0:
        v_max_num_f32 v246, v168, v169
        v_max_num_f32 v246, v246, v170
        v_max_num_f32 v246, v246, v171
        v_max_num_f32 v246, v246, v172
        v_max_num_f32 v246, v246, v173
        v_max_num_f32 v246, v246, v174
        v_max_num_f32 v246, v246, v175
        v_permlanex16_b32 v249, v246, s76, s77
        v_max_num_f32 v246, v246, v249
        v_max_num_f32 v246, v244, v246
        v_sub_f32 v247, v244, v246
        v_exp_f32 v247, v247
        v_cmp_lt_f32 vcc_lo, v244, v246
        v_mov_b32 v244, v246
        v_sub_f32 v168, v168, v244
        v_sub_f32 v169, v169, v244
        v_sub_f32 v170, v170, v244
        v_sub_f32 v171, v171, v244
        v_sub_f32 v172, v172, v244
        v_sub_f32 v173, v173, v244
        v_sub_f32 v174, v174, v244
        v_sub_f32 v175, v175, v244
        v_exp_f32 v168, v168
        v_exp_f32 v169, v169
        v_exp_f32 v170, v170
        v_exp_f32 v171, v171
        v_exp_f32 v172, v172
        v_exp_f32 v173, v173
        v_exp_f32 v174, v174
        v_exp_f32 v175, v175
        v_fma_mixlo_f16 v240, v168, 1.0, 0
        v_fma_mixhi_f16 v240, v169, 1.0, 0
        v_fma_mixlo_f16 v241, v170, 1.0, 0
        v_fma_mixhi_f16 v241, v171, 1.0, 0
        v_fma_mixlo_f16 v242, v172, 1.0, 0
        v_fma_mixhi_f16 v242, v173, 1.0, 0
        v_fma_mixlo_f16 v243, v174, 1.0, 0
        v_fma_mixhi_f16 v243, v175, 1.0, 0
        // the sum of the shares as they were rounded
        v_fma_mix_f32 v248, v240, 1.0, 0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v240, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_permlanex16_b32 v249, v248, s76, s77
        v_add_f32 v248, v248, v249
        // where no query of the wave has a larger score, no sum is scaled
        s_cbranch_vccz .Lkept_last0
        v_mul_f32 v245, v245, v247
        v_mul_f32 v176, v176, v247
        v_mul_f32 v177, v177, v247
        v_mul_f32 v178, v178, v247
        v_mul_f32 v179, v179, v247
        v_mul_f32 v180, v180, v247
        v_mul_f32 v181, v181, v247
        v_mul_f32 v182, v182, v247
        v_mul_f32 v183, v183, v247
        v_mul_f32 v184, v184, v247
        v_mul_f32 v185, v185, v247
        v_mul_f32 v186, v186, v247
        v_mul_f32 v187, v187, v247
        v_mul_f32 v188, v188, v247
        v_mul_f32 v189, v189, v247
        v_mul_f32 v190, v190, v247
        v_mul_f32 v191, v191, v247
        v_mul_f32 v192, v192, v247
        v_mul_f32 v193, v193, v247
        v_mul_f32 v194, v194, v247
        v_mul_f32 v195, v195, v247
        v_mul_f32 v196, v196, v247
        v_mul_f32 v197, v197, v247
        v_mul_f32 v198, v198, v247
        v_mul_f32 v199, v199, v247
        v_mul_f32 v200, v200, v247
        v_mul_f32 v201, v201, v247
        v_mul_f32 v202, v202, v247
        v_mul_f32 v203, v203, v247
        v_mul_f32 v204, v204, v247
        v_mul_f32 v205, v205, v247
        v_mul_f32 v206, v206, v247
        v_mul_f32 v207, v207, v247
        v_mul_f32 v208, v208, v247
        v_mul_f32 v209, v209, v247
        v_mul_f32 v210, v210, v247
        v_mul_f32 v211, v211, v247
        v_mul_f32 v212, v212, v247
        v_mul_f32 v213, v213, v247
        v_mul_f32 v214, v214, v247
        v_mul_f32 v215, v215, v247
        v_mul_f32 v216, v216, v247
        v_mul_f32 v217, v217, v247
        v_mul_f32 v218, v218, v247
        v_mul_f32 v219, v219, v247
        v_mul_f32 v220, v220, v247
        v_mul_f32 v221, v221, v247
        v_mul_f32 v222, v222, v247
        v_mul_f32 v223, v223, v247
        v_mul_f32 v224, v224, v247
        v_mul_f32 v225, v225, v247
        v_mul_f32 v226, v226, v247
        v_mul_f32 v227, v227, v247
        v_mul_f32 v228, v228, v247
        v_mul_f32 v229, v229, v247
        v_mul_f32 v230, v230, v247
        v_mul_f32 v231, v231, v247
        v_mul_f32 v232, v232, v247
        v_mul_f32 v233, v233, v247
        v_mul_f32 v234, v234, v247
        v_mul_f32 v235, v235, v247
        v_mul_f32 v236, v236, v247
        v_mul_f32 v237, v237, v247
        v_mul_f32 v238, v238, v247
        v_mul_f32 v239, v239, v247
.Lkept_last0:
        v_add_f32 v245, v245, v248
        v_wmma_f32_16x16x16_f16 v[176:183], v[104:107], v[240:243], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[108:111], v[240:243], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[112:115], v[240:243], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[116:119], v[240:243], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[120:123], v[240:243], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[124:127], v[240:243], v[216:223]
        v_wmma_f32_16x16x16_f16 v[224:231], v[128:131], v[240:243], v[224:231]
        v_wmma_f32_16x16x16_f16 v[232:239], v[132:135], v[240:243], v[232:239]
        s_add_u32 s29, s29, 16
        s_branch .Lstore
.Llast1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_wmma_f32_16x16x16_f16 v[168:175], v[72:75], v[8:11], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[76:79], v[12:15], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[80:83], v[16:19], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[84:87], v[20:23], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[88:91], v[24:27], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[92:95], v[28:31], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[96:99], v[32:35], v[168:175]
        v_wmma_f32_16x16x16_f16 v[168:175], v[100:103], v[36:39], v[168:175]
        v_mul_f32 v168, s14, v168
        v_mul_f32 v169, s14, v169
        v_mul_f32 v170, s14, v170
        v_mul_f32 v171, s14, v171
        v_mul_f32 v172, s14, v172
        v_mul_f32 v173, s14, v173
        v_mul_f32 v174, s14, v174
        v_mul_f32 v175, s14, v175
        // a key past the last patch has no share, and only the last tile has any
        s_wait_alu 0xfffe
        s_add_u32 s30, s29, 16
        s_cmp_le_u32 s30, s12
        s_cbranch_scc1 .Lall_last1
        v_lshrrev_b32 v3, 4, v0
        v_lshl_add_u32 v3, v3, 3, s29
        v_add_nc_u32 v4, 0, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v168, 0xff800000, v168, vcc_lo
        v_add_nc_u32 v4, 1, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v169, 0xff800000, v169, vcc_lo
        v_add_nc_u32 v4, 2, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v170, 0xff800000, v170, vcc_lo
        v_add_nc_u32 v4, 3, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v171, 0xff800000, v171, vcc_lo
        v_add_nc_u32 v4, 4, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v172, 0xff800000, v172, vcc_lo
        v_add_nc_u32 v4, 5, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v173, 0xff800000, v173, vcc_lo
        v_add_nc_u32 v4, 6, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v174, 0xff800000, v174, vcc_lo
        v_add_nc_u32 v4, 7, v3
        v_cmp_gt_u32 vcc_lo, s12, v4
        s_wait_alu 0xfffd
        v_cndmask_b32 v175, 0xff800000, v175, vcc_lo
.Lall_last1:
        v_max_num_f32 v246, v168, v169
        v_max_num_f32 v246, v246, v170
        v_max_num_f32 v246, v246, v171
        v_max_num_f32 v246, v246, v172
        v_max_num_f32 v246, v246, v173
        v_max_num_f32 v246, v246, v174
        v_max_num_f32 v246, v246, v175
        v_permlanex16_b32 v249, v246, s76, s77
        v_max_num_f32 v246, v246, v249
        v_max_num_f32 v246, v244, v246
        v_sub_f32 v247, v244, v246
        v_exp_f32 v247, v247
        v_cmp_lt_f32 vcc_lo, v244, v246
        v_mov_b32 v244, v246
        v_sub_f32 v168, v168, v244
        v_sub_f32 v169, v169, v244
        v_sub_f32 v170, v170, v244
        v_sub_f32 v171, v171, v244
        v_sub_f32 v172, v172, v244
        v_sub_f32 v173, v173, v244
        v_sub_f32 v174, v174, v244
        v_sub_f32 v175, v175, v244
        v_exp_f32 v168, v168
        v_exp_f32 v169, v169
        v_exp_f32 v170, v170
        v_exp_f32 v171, v171
        v_exp_f32 v172, v172
        v_exp_f32 v173, v173
        v_exp_f32 v174, v174
        v_exp_f32 v175, v175
        v_fma_mixlo_f16 v240, v168, 1.0, 0
        v_fma_mixhi_f16 v240, v169, 1.0, 0
        v_fma_mixlo_f16 v241, v170, 1.0, 0
        v_fma_mixhi_f16 v241, v171, 1.0, 0
        v_fma_mixlo_f16 v242, v172, 1.0, 0
        v_fma_mixhi_f16 v242, v173, 1.0, 0
        v_fma_mixlo_f16 v243, v174, 1.0, 0
        v_fma_mixhi_f16 v243, v175, 1.0, 0
        // the sum of the shares as they were rounded
        v_fma_mix_f32 v248, v240, 1.0, 0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v240, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v241, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v242, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[0,0,0] op_sel_hi:[1,0,0]
        v_fma_mix_f32 v248, v243, 1.0, v248 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_permlanex16_b32 v249, v248, s76, s77
        v_add_f32 v248, v248, v249
        // where no query of the wave has a larger score, no sum is scaled
        s_cbranch_vccz .Lkept_last1
        v_mul_f32 v245, v245, v247
        v_mul_f32 v176, v176, v247
        v_mul_f32 v177, v177, v247
        v_mul_f32 v178, v178, v247
        v_mul_f32 v179, v179, v247
        v_mul_f32 v180, v180, v247
        v_mul_f32 v181, v181, v247
        v_mul_f32 v182, v182, v247
        v_mul_f32 v183, v183, v247
        v_mul_f32 v184, v184, v247
        v_mul_f32 v185, v185, v247
        v_mul_f32 v186, v186, v247
        v_mul_f32 v187, v187, v247
        v_mul_f32 v188, v188, v247
        v_mul_f32 v189, v189, v247
        v_mul_f32 v190, v190, v247
        v_mul_f32 v191, v191, v247
        v_mul_f32 v192, v192, v247
        v_mul_f32 v193, v193, v247
        v_mul_f32 v194, v194, v247
        v_mul_f32 v195, v195, v247
        v_mul_f32 v196, v196, v247
        v_mul_f32 v197, v197, v247
        v_mul_f32 v198, v198, v247
        v_mul_f32 v199, v199, v247
        v_mul_f32 v200, v200, v247
        v_mul_f32 v201, v201, v247
        v_mul_f32 v202, v202, v247
        v_mul_f32 v203, v203, v247
        v_mul_f32 v204, v204, v247
        v_mul_f32 v205, v205, v247
        v_mul_f32 v206, v206, v247
        v_mul_f32 v207, v207, v247
        v_mul_f32 v208, v208, v247
        v_mul_f32 v209, v209, v247
        v_mul_f32 v210, v210, v247
        v_mul_f32 v211, v211, v247
        v_mul_f32 v212, v212, v247
        v_mul_f32 v213, v213, v247
        v_mul_f32 v214, v214, v247
        v_mul_f32 v215, v215, v247
        v_mul_f32 v216, v216, v247
        v_mul_f32 v217, v217, v247
        v_mul_f32 v218, v218, v247
        v_mul_f32 v219, v219, v247
        v_mul_f32 v220, v220, v247
        v_mul_f32 v221, v221, v247
        v_mul_f32 v222, v222, v247
        v_mul_f32 v223, v223, v247
        v_mul_f32 v224, v224, v247
        v_mul_f32 v225, v225, v247
        v_mul_f32 v226, v226, v247
        v_mul_f32 v227, v227, v247
        v_mul_f32 v228, v228, v247
        v_mul_f32 v229, v229, v247
        v_mul_f32 v230, v230, v247
        v_mul_f32 v231, v231, v247
        v_mul_f32 v232, v232, v247
        v_mul_f32 v233, v233, v247
        v_mul_f32 v234, v234, v247
        v_mul_f32 v235, v235, v247
        v_mul_f32 v236, v236, v247
        v_mul_f32 v237, v237, v247
        v_mul_f32 v238, v238, v247
        v_mul_f32 v239, v239, v247
.Lkept_last1:
        v_add_f32 v245, v245, v248
        v_wmma_f32_16x16x16_f16 v[176:183], v[136:139], v[240:243], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[140:143], v[240:243], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[144:147], v[240:243], v[192:199]
        v_wmma_f32_16x16x16_f16 v[200:207], v[148:151], v[240:243], v[200:207]
        v_wmma_f32_16x16x16_f16 v[208:215], v[152:155], v[240:243], v[208:215]
        v_wmma_f32_16x16x16_f16 v[216:223], v[156:159], v[240:243], v[216:223]
        v_wmma_f32_16x16x16_f16 v[224:231], v[160:163], v[240:243], v[224:231]
        v_wmma_f32_16x16x16_f16 v[232:239], v[164:167], v[240:243], v[232:239]
        s_add_u32 s29, s29, 16
.Lstore:
        // s20 the live queries; the head's first block in the queries' tile
        v_rcp_f32 v245, v245
        v_and_b32 v3, 15, v0
        s_lshl_b32 s18, s17, 4
        v_or_b32 v3, s18, v3
        v_cmp_gt_u32 s20, s12, v3
        s_mul_i32 s18, s17, 69632
        s_mul_hi_u32 s19, s17, 69632
        s_wait_alu 0xfffe
        s_add_u32 s10, s10, s18
        s_addc_u32 s11, s11, s19
        s_mul_i32 s18, s16, 4352
        s_wait_alu 0xfffe
        s_add_u32 s10, s10, s18
        s_addc_u32 s11, s11, 0
        v_mov_b32 v6, v1
        v_lshlrev_b32 v7, 2, v0
        v_mul_f32 v176, v176, v245
        v_mul_f32 v177, v177, v245
        v_mul_f32 v178, v178, v245
        v_mul_f32 v179, v179, v245
        v_mul_f32 v180, v180, v245
        v_mul_f32 v181, v181, v245
        v_mul_f32 v182, v182, v245
        v_mul_f32 v183, v183, v245
        v_mul_f32 v184, v184, v245
        v_mul_f32 v185, v185, v245
        v_mul_f32 v186, v186, v245
        v_mul_f32 v187, v187, v245
        v_mul_f32 v188, v188, v245
        v_mul_f32 v189, v189, v245
        v_mul_f32 v190, v190, v245
        v_mul_f32 v191, v191, v245
        v_mul_f32 v192, v192, v245
        v_mul_f32 v193, v193, v245
        v_mul_f32 v194, v194, v245
        v_mul_f32 v195, v195, v245
        v_mul_f32 v196, v196, v245
        v_mul_f32 v197, v197, v245
        v_mul_f32 v198, v198, v245
        v_mul_f32 v199, v199, v245
        v_mul_f32 v200, v200, v245
        v_mul_f32 v201, v201, v245
        v_mul_f32 v202, v202, v245
        v_mul_f32 v203, v203, v245
        v_mul_f32 v204, v204, v245
        v_mul_f32 v205, v205, v245
        v_mul_f32 v206, v206, v245
        v_mul_f32 v207, v207, v245
        v_mul_f32 v208, v208, v245
        v_mul_f32 v209, v209, v245
        v_mul_f32 v210, v210, v245
        v_mul_f32 v211, v211, v245
        v_mul_f32 v212, v212, v245
        v_mul_f32 v213, v213, v245
        v_mul_f32 v214, v214, v245
        v_mul_f32 v215, v215, v245
        v_mul_f32 v216, v216, v245
        v_mul_f32 v217, v217, v245
        v_mul_f32 v218, v218, v245
        v_mul_f32 v219, v219, v245
        v_mul_f32 v220, v220, v245
        v_mul_f32 v221, v221, v245
        v_mul_f32 v222, v222, v245
        v_mul_f32 v223, v223, v245
        v_mul_f32 v224, v224, v245
        v_mul_f32 v225, v225, v245
        v_mul_f32 v226, v226, v245
        v_mul_f32 v227, v227, v245
        v_mul_f32 v228, v228, v245
        v_mul_f32 v229, v229, v245
        v_mul_f32 v230, v230, v245
        v_mul_f32 v231, v231, v245
        v_mul_f32 v232, v232, v245
        v_mul_f32 v233, v233, v245
        v_mul_f32 v234, v234, v245
        v_mul_f32 v235, v235, v245
        v_mul_f32 v236, v236, v245
        v_mul_f32 v237, v237, v245
        v_mul_f32 v238, v238, v245
        v_mul_f32 v239, v239, v245
        s_mov_b32 s60, 0x4b400080
        v_mov_b32 v60, 0x46fefe00
        v_mov_b32 v61, 0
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
        v_cndmask_b32_e64 v10, v10, 0, s22
        s_wait_alu 0xf1ff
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
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:64
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:576
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:0
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v192|, |v193|, |v194|
        v_maximum3_f32 v8, v8, |v195|, |v196|
        v_maximum3_f32 v8, v8, |v197|, |v198|
        v_maximum3_f32 v8, v8, |v199|, |v200|
        v_maximum3_f32 v8, v8, |v201|, |v202|
        v_maximum3_f32 v8, v8, |v203|, |v204|
        v_maximum3_f32 v8, v8, |v205|, |v206|
        v_maximum_f32 v8, v8, |v207|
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
        v_dual_mul_f32 v192, v192, v16 :: v_dual_mul_f32 v193, v193, v17
        v_dual_mul_f32 v194, v194, v16 :: v_dual_mul_f32 v195, v195, v17
        v_dual_mul_f32 v196, v196, v16 :: v_dual_mul_f32 v197, v197, v17
        v_dual_mul_f32 v198, v198, v16 :: v_dual_mul_f32 v199, v199, v17
        v_dual_mul_f32 v200, v200, v16 :: v_dual_mul_f32 v201, v201, v17
        v_dual_mul_f32 v202, v202, v16 :: v_dual_mul_f32 v203, v203, v17
        v_dual_mul_f32 v204, v204, v16 :: v_dual_mul_f32 v205, v205, v17
        v_dual_mul_f32 v206, v206, v16 :: v_dual_mul_f32 v207, v207, v17
        v_dual_add_f32 v192, s60, v192 :: v_dual_add_f32 v193, s60, v193
        v_dual_add_f32 v194, s60, v194 :: v_dual_add_f32 v195, s60, v195
        v_dual_add_f32 v196, s60, v196 :: v_dual_add_f32 v197, s60, v197
        v_dual_add_f32 v198, s60, v198 :: v_dual_add_f32 v199, s60, v199
        v_dual_add_f32 v200, s60, v200 :: v_dual_add_f32 v201, s60, v201
        v_dual_add_f32 v202, s60, v202 :: v_dual_add_f32 v203, s60, v203
        v_dual_add_f32 v204, s60, v204 :: v_dual_add_f32 v205, s60, v205
        v_dual_add_f32 v206, s60, v206 :: v_dual_add_f32 v207, s60, v207
        v_perm_b32 v28, v193, v192, 0x0c0c0501
        v_perm_b32 v29, v195, v194, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v197, v196, 0x0c0c0501
        v_perm_b32 v29, v199, v198, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v201, v200, 0x0c0c0501
        v_perm_b32 v29, v203, v202, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v205, v204, 0x0c0c0501
        v_perm_b32 v29, v207, v206, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v193, v192, 0x0c0c0400
        v_perm_b32 v29, v195, v194, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v197, v196, 0x0c0c0400
        v_perm_b32 v29, v199, v198, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v201, v200, 0x0c0c0400
        v_perm_b32 v29, v203, v202, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v205, v204, 0x0c0c0400
        v_perm_b32 v29, v207, v206, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:1152
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:1664
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:1088
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v208|, |v209|, |v210|
        v_maximum3_f32 v8, v8, |v211|, |v212|
        v_maximum3_f32 v8, v8, |v213|, |v214|
        v_maximum3_f32 v8, v8, |v215|, |v216|
        v_maximum3_f32 v8, v8, |v217|, |v218|
        v_maximum3_f32 v8, v8, |v219|, |v220|
        v_maximum3_f32 v8, v8, |v221|, |v222|
        v_maximum_f32 v8, v8, |v223|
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
        v_dual_mul_f32 v208, v208, v16 :: v_dual_mul_f32 v209, v209, v17
        v_dual_mul_f32 v210, v210, v16 :: v_dual_mul_f32 v211, v211, v17
        v_dual_mul_f32 v212, v212, v16 :: v_dual_mul_f32 v213, v213, v17
        v_dual_mul_f32 v214, v214, v16 :: v_dual_mul_f32 v215, v215, v17
        v_dual_mul_f32 v216, v216, v16 :: v_dual_mul_f32 v217, v217, v17
        v_dual_mul_f32 v218, v218, v16 :: v_dual_mul_f32 v219, v219, v17
        v_dual_mul_f32 v220, v220, v16 :: v_dual_mul_f32 v221, v221, v17
        v_dual_mul_f32 v222, v222, v16 :: v_dual_mul_f32 v223, v223, v17
        v_dual_add_f32 v208, s60, v208 :: v_dual_add_f32 v209, s60, v209
        v_dual_add_f32 v210, s60, v210 :: v_dual_add_f32 v211, s60, v211
        v_dual_add_f32 v212, s60, v212 :: v_dual_add_f32 v213, s60, v213
        v_dual_add_f32 v214, s60, v214 :: v_dual_add_f32 v215, s60, v215
        v_dual_add_f32 v216, s60, v216 :: v_dual_add_f32 v217, s60, v217
        v_dual_add_f32 v218, s60, v218 :: v_dual_add_f32 v219, s60, v219
        v_dual_add_f32 v220, s60, v220 :: v_dual_add_f32 v221, s60, v221
        v_dual_add_f32 v222, s60, v222 :: v_dual_add_f32 v223, s60, v223
        v_perm_b32 v28, v209, v208, 0x0c0c0501
        v_perm_b32 v29, v211, v210, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v213, v212, 0x0c0c0501
        v_perm_b32 v29, v215, v214, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v217, v216, 0x0c0c0501
        v_perm_b32 v29, v219, v218, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v221, v220, 0x0c0c0501
        v_perm_b32 v29, v223, v222, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v209, v208, 0x0c0c0400
        v_perm_b32 v29, v211, v210, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v213, v212, 0x0c0c0400
        v_perm_b32 v29, v215, v214, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v217, v216, 0x0c0c0400
        v_perm_b32 v29, v219, v218, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v221, v220, 0x0c0c0400
        v_perm_b32 v29, v223, v222, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:2240
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:2752
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:2176
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v8, |v224|, |v225|, |v226|
        v_maximum3_f32 v8, v8, |v227|, |v228|
        v_maximum3_f32 v8, v8, |v229|, |v230|
        v_maximum3_f32 v8, v8, |v231|, |v232|
        v_maximum3_f32 v8, v8, |v233|, |v234|
        v_maximum3_f32 v8, v8, |v235|, |v236|
        v_maximum3_f32 v8, v8, |v237|, |v238|
        v_maximum_f32 v8, v8, |v239|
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
        v_dual_mul_f32 v224, v224, v16 :: v_dual_mul_f32 v225, v225, v17
        v_dual_mul_f32 v226, v226, v16 :: v_dual_mul_f32 v227, v227, v17
        v_dual_mul_f32 v228, v228, v16 :: v_dual_mul_f32 v229, v229, v17
        v_dual_mul_f32 v230, v230, v16 :: v_dual_mul_f32 v231, v231, v17
        v_dual_mul_f32 v232, v232, v16 :: v_dual_mul_f32 v233, v233, v17
        v_dual_mul_f32 v234, v234, v16 :: v_dual_mul_f32 v235, v235, v17
        v_dual_mul_f32 v236, v236, v16 :: v_dual_mul_f32 v237, v237, v17
        v_dual_mul_f32 v238, v238, v16 :: v_dual_mul_f32 v239, v239, v17
        v_dual_add_f32 v224, s60, v224 :: v_dual_add_f32 v225, s60, v225
        v_dual_add_f32 v226, s60, v226 :: v_dual_add_f32 v227, s60, v227
        v_dual_add_f32 v228, s60, v228 :: v_dual_add_f32 v229, s60, v229
        v_dual_add_f32 v230, s60, v230 :: v_dual_add_f32 v231, s60, v231
        v_dual_add_f32 v232, s60, v232 :: v_dual_add_f32 v233, s60, v233
        v_dual_add_f32 v234, s60, v234 :: v_dual_add_f32 v235, s60, v235
        v_dual_add_f32 v236, s60, v236 :: v_dual_add_f32 v237, s60, v237
        v_dual_add_f32 v238, s60, v238 :: v_dual_add_f32 v239, s60, v239
        v_perm_b32 v28, v225, v224, 0x0c0c0501
        v_perm_b32 v29, v227, v226, 0x05010c0c
        v_or_b32 v24, v28, v29
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v61, vcc_lo
        v_perm_b32 v28, v229, v228, 0x0c0c0501
        v_perm_b32 v29, v231, v230, 0x05010c0c
        v_or_b32 v25, v28, v29
        v_cndmask_b32 v25, v25, v61, vcc_lo
        v_perm_b32 v28, v233, v232, 0x0c0c0501
        v_perm_b32 v29, v235, v234, 0x05010c0c
        v_or_b32 v26, v28, v29
        v_cndmask_b32 v26, v26, v61, vcc_lo
        v_perm_b32 v28, v237, v236, 0x0c0c0501
        v_perm_b32 v29, v239, v238, 0x05010c0c
        v_or_b32 v27, v28, v29
        v_cndmask_b32 v27, v27, v61, vcc_lo
        v_perm_b32 v28, v225, v224, 0x0c0c0400
        v_perm_b32 v29, v227, v226, 0x04000c0c
        v_or_b32 v20, v28, v29
        v_xor_b32 v20, 0x80808080, v20
        v_cndmask_b32 v20, v20, v61, vcc_lo
        v_perm_b32 v28, v229, v228, 0x0c0c0400
        v_perm_b32 v29, v231, v230, 0x04000c0c
        v_or_b32 v21, v28, v29
        v_xor_b32 v21, 0x80808080, v21
        v_cndmask_b32 v21, v21, v61, vcc_lo
        v_perm_b32 v28, v233, v232, 0x0c0c0400
        v_perm_b32 v29, v235, v234, 0x04000c0c
        v_or_b32 v22, v28, v29
        v_xor_b32 v22, 0x80808080, v22
        v_cndmask_b32 v22, v22, v61, vcc_lo
        v_perm_b32 v28, v237, v236, 0x0c0c0400
        v_perm_b32 v29, v239, v238, 0x04000c0c
        v_or_b32 v23, v28, v29
        v_xor_b32 v23, 0x80808080, v23
        v_cndmask_b32 v23, v23, v61, vcc_lo
        global_store_dwordx4 v6, v[24:27], s[10:11] offset:3328
        global_store_dwordx4 v6, v[20:23], s[10:11] offset:3840
        s_mov_b32 exec_lo, 0xffff
        global_store_dword v7, v10, s[10:11] offset:3264
        s_mov_b32 exec_lo, -1
        s_endpgm
