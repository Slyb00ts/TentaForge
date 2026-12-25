// =============================================================================
// File: w4a8_gate_up_wmma_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 expert gate-and-up product on the matrix unit (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations in the operand layout, each block's integer exact on v_wmma_i32_16x16x16_iu8 from an accumulator of 1.5 * 2^23, f32(f32(I) * f32(d * s)) dual-issued and added in eight canonical pieces in ascending block order, folded by the balanced tree as they end, a = f32(silu(g) * u) and Q8B32(a) into the operand layout; a row's bits are the vector program's; denormals kept, nothing fused.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_gate_up_wmma_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] slots, s[6:7] (unused), s[8:9] x codes and s[10:11] x scales in the operand layout,
        // s[12:13] a codes, s[14:15] a scales (operand layout), s16 H, s17 I, s18 I/32, s19 its magic,
        // s2 I/32 passes, s3 its magic
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx2 s[2:3], s[0:1], 0x40
        s_wait_kmcnt 0x0
        s_mov_b32 s20, ttmp9
        s_mul_hi_u32 s21, s20, s3
        s_mul_i32 s22, s21, s2
        s_sub_u32 s22, s20, s22
        s_cmp_ge_u32 s22, s2
        s_cbranch_scc0 .Lguw_split
        s_add_u32 s21, s21, 1
        s_sub_u32 s22, s22, s2
.Lguw_split:
        s_mul_hi_u32 s44, s22, s19
        s_mul_i32 s45, s44, s18
        s_sub_u32 s45, s22, s45
        s_cmp_ge_u32 s45, s18
        s_cbranch_scc0 .Lguw_split2
        s_add_u32 s44, s44, 1
        s_sub_u32 s45, s45, s18
.Lguw_split2:
        s_lshl_b32 s23, s21, 4
        s_load_dwordx4 s[24:27], s[4:5], s23
        s_wait_kmcnt 0x0
        s_lshl_b32 s32, s44, 6
        s_cmp_ge_u32 s32, s27
        s_cbranch_scc1 .Lguw_end
        // the pass's tile of the operand layout: (first + n0) / 64
        s_add_u32 s56, s26, s32
        s_bfe_u32 s57, s56, 0x20004
        s_lshr_b32 s56, s56, 6
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 4, v1
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v117, 5, v0
        v_readfirstlane_b32 s52, v117
        s_mov_b32 s38, 0x03020100
        s_mov_b32 s39, 0x0c080604
        s_mov_b32 s40, 0xfdfeff00
        s_mov_b32 s41, 0xf4f8fafc
        s_mov_b32 s42, 0x04040404
        s_mov_b32 s55, 0x4b400000
        v_dual_mov_b32 v73, s55 :: v_dual_mov_b32 v74, s55
        v_dual_mov_b32 v75, s55 :: v_dual_mov_b32 v76, s55
        v_dual_mov_b32 v77, s55 :: v_dual_mov_b32 v78, s55
        v_dual_mov_b32 v79, s55 :: v_dual_mov_b32 v80, s55
        s_lshr_b32 s28, s16, 5
        // the wave's row tile: gate groups 2 ab + w (w < 2), up groups I/16 + 2 ab + w - 2
        s_lshl_b32 s43, s45, 1
        s_and_b32 s105, s52, 1
        s_add_u32 s43, s43, s105
        s_cmp_ge_u32 s52, 2
        s_cbranch_scc0 .Lguw_gate
        s_lshr_b32 s105, s17, 4
        s_add_u32 s43, s43, s105
.Lguw_gate:
        s_mul_i32 s23, s28, 272
        s_mul_i32 s23, s23, s43
        v_lshlrev_b32 v117, 6, v2
        v_lshl_add_u32 v4, v3, 2, v117
        v_add_nc_u32 v4, s23, v4
        v_lshlrev_b32 v117, 3, v2
        v_add_nc_u32 v5, 256, v117
        v_add_nc_u32 v5, s23, v5
        // a one-tile pass reads its token tile tt0 of the layout's four
        s_lshl_b32 s53, s57, 4
        v_lshl_add_u32 v6, v1, 6, s53
        s_lshl_b32 s53, s57, 2
        s_wait_alu 0xfffe
        v_lshl_add_u32 v7, v3, 4, s53
        s_mov_b64 s[34:35], s[24:25]
        s_mul_i32 s23, s56, s28
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, 2048
        s_wait_alu 0xfffe
        s_add_u32 s46, s8, s23
        s_addc_u32 s47, s9, 0
        s_mul_i32 s23, s56, s28
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, 256
        s_wait_alu 0xfffe
        s_add_u32 s48, s10, s23
        s_addc_u32 s49, s11, 0
        global_load_dword v8, v4, s[34:35] offset:0
        global_load_dword v9, v4, s[34:35] offset:128
        global_load_dwordx2 v[10:11], v5, s[34:35]
        global_load_dwordx4 v[12:15], v6, s[46:47] offset:0
        global_load_dwordx4 v[16:19], v6, s[46:47] offset:16
        global_load_dwordx4 v[20:23], v6, s[46:47] offset:32
        global_load_dwordx4 v[24:27], v6, s[46:47] offset:48
        global_load_dwordx4 v[28:31], v7, s[48:49]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s46, s46, 2048
        s_addc_u32 s47, s47, 0
        s_add_u32 s48, s48, 256
        s_addc_u32 s49, s49, 0
        s_mov_b32 s54, 0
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
        // the wave's stash: 4 KiB of the group segment, a register every 128 bytes
        s_mul_i32 s23, s52, 4096
        v_lshlrev_b32 v68, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v68, s23, v68
        s_mov_b32 s31, 0
        s_mov_b32 s50, 0
.Lguw_check:
        s_cmp_ge_u32 s31, 8
        s_cbranch_scc1 .Lguw_walked
        s_add_u32 s51, s31, 1
        s_mul_i32 s51, s51, s28
        s_lshr_b32 s51, s51, 3
        s_cmp_eq_u32 s51, s50
        s_cbranch_scc0 .Lguw_next
        s_cmp_eq_u32 s31, 0
        s_cbranch_scc1 .Lguw_fold0
        s_cmp_eq_u32 s31, 1
        s_cbranch_scc1 .Lguw_fold1
        s_cmp_eq_u32 s31, 2
        s_cbranch_scc1 .Lguw_fold2
        s_cmp_eq_u32 s31, 3
        s_cbranch_scc1 .Lguw_fold3
        s_cmp_eq_u32 s31, 4
        s_cbranch_scc1 .Lguw_fold4
        s_cmp_eq_u32 s31, 5
        s_cbranch_scc1 .Lguw_fold5
        s_cmp_eq_u32 s31, 6
        s_cbranch_scc1 .Lguw_fold6
        s_cmp_eq_u32 s31, 7
        s_cbranch_scc1 .Lguw_fold7
.Lguw_fold0:
        v_dual_mov_b32 v159, v127 :: v_dual_mov_b32 v160, v128
        v_dual_mov_b32 v161, v129 :: v_dual_mov_b32 v162, v130
        v_dual_mov_b32 v163, v131 :: v_dual_mov_b32 v164, v132
        v_dual_mov_b32 v165, v133 :: v_dual_mov_b32 v166, v134
        v_dual_mov_b32 v167, v135 :: v_dual_mov_b32 v168, v136
        v_dual_mov_b32 v169, v137 :: v_dual_mov_b32 v170, v138
        v_dual_mov_b32 v171, v139 :: v_dual_mov_b32 v172, v140
        v_dual_mov_b32 v173, v141 :: v_dual_mov_b32 v174, v142
        v_dual_mov_b32 v175, v143 :: v_dual_mov_b32 v176, v144
        v_dual_mov_b32 v177, v145 :: v_dual_mov_b32 v178, v146
        v_dual_mov_b32 v179, v147 :: v_dual_mov_b32 v180, v148
        v_dual_mov_b32 v181, v149 :: v_dual_mov_b32 v182, v150
        v_dual_mov_b32 v183, v151 :: v_dual_mov_b32 v184, v152
        v_dual_mov_b32 v185, v153 :: v_dual_mov_b32 v186, v154
        v_dual_mov_b32 v187, v155 :: v_dual_mov_b32 v188, v156
        v_dual_mov_b32 v189, v157 :: v_dual_mov_b32 v190, v158
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
.Lguw_fold1:
        v_dual_add_f32 v159, v159, v127 :: v_dual_add_f32 v160, v160, v128
        v_dual_add_f32 v161, v161, v129 :: v_dual_add_f32 v162, v162, v130
        v_dual_add_f32 v163, v163, v131 :: v_dual_add_f32 v164, v164, v132
        v_dual_add_f32 v165, v165, v133 :: v_dual_add_f32 v166, v166, v134
        v_dual_add_f32 v167, v167, v135 :: v_dual_add_f32 v168, v168, v136
        v_dual_add_f32 v169, v169, v137 :: v_dual_add_f32 v170, v170, v138
        v_dual_add_f32 v171, v171, v139 :: v_dual_add_f32 v172, v172, v140
        v_dual_add_f32 v173, v173, v141 :: v_dual_add_f32 v174, v174, v142
        v_dual_add_f32 v175, v175, v143 :: v_dual_add_f32 v176, v176, v144
        v_dual_add_f32 v177, v177, v145 :: v_dual_add_f32 v178, v178, v146
        v_dual_add_f32 v179, v179, v147 :: v_dual_add_f32 v180, v180, v148
        v_dual_add_f32 v181, v181, v149 :: v_dual_add_f32 v182, v182, v150
        v_dual_add_f32 v183, v183, v151 :: v_dual_add_f32 v184, v184, v152
        v_dual_add_f32 v185, v185, v153 :: v_dual_add_f32 v186, v186, v154
        v_dual_add_f32 v187, v187, v155 :: v_dual_add_f32 v188, v188, v156
        v_dual_add_f32 v189, v189, v157 :: v_dual_add_f32 v190, v190, v158
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
.Lguw_fold2:
        v_dual_mov_b32 v191, v127 :: v_dual_mov_b32 v192, v128
        v_dual_mov_b32 v193, v129 :: v_dual_mov_b32 v194, v130
        v_dual_mov_b32 v195, v131 :: v_dual_mov_b32 v196, v132
        v_dual_mov_b32 v197, v133 :: v_dual_mov_b32 v198, v134
        v_dual_mov_b32 v199, v135 :: v_dual_mov_b32 v200, v136
        v_dual_mov_b32 v201, v137 :: v_dual_mov_b32 v202, v138
        v_dual_mov_b32 v203, v139 :: v_dual_mov_b32 v204, v140
        v_dual_mov_b32 v205, v141 :: v_dual_mov_b32 v206, v142
        v_dual_mov_b32 v207, v143 :: v_dual_mov_b32 v208, v144
        v_dual_mov_b32 v209, v145 :: v_dual_mov_b32 v210, v146
        v_dual_mov_b32 v211, v147 :: v_dual_mov_b32 v212, v148
        v_dual_mov_b32 v213, v149 :: v_dual_mov_b32 v214, v150
        v_dual_mov_b32 v215, v151 :: v_dual_mov_b32 v216, v152
        v_dual_mov_b32 v217, v153 :: v_dual_mov_b32 v218, v154
        v_dual_mov_b32 v219, v155 :: v_dual_mov_b32 v220, v156
        v_dual_mov_b32 v221, v157 :: v_dual_mov_b32 v222, v158
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
.Lguw_fold3:
        v_dual_add_f32 v191, v191, v127 :: v_dual_add_f32 v192, v192, v128
        v_dual_add_f32 v193, v193, v129 :: v_dual_add_f32 v194, v194, v130
        v_dual_add_f32 v195, v195, v131 :: v_dual_add_f32 v196, v196, v132
        v_dual_add_f32 v197, v197, v133 :: v_dual_add_f32 v198, v198, v134
        v_dual_add_f32 v199, v199, v135 :: v_dual_add_f32 v200, v200, v136
        v_dual_add_f32 v201, v201, v137 :: v_dual_add_f32 v202, v202, v138
        v_dual_add_f32 v203, v203, v139 :: v_dual_add_f32 v204, v204, v140
        v_dual_add_f32 v205, v205, v141 :: v_dual_add_f32 v206, v206, v142
        v_dual_add_f32 v207, v207, v143 :: v_dual_add_f32 v208, v208, v144
        v_dual_add_f32 v209, v209, v145 :: v_dual_add_f32 v210, v210, v146
        v_dual_add_f32 v211, v211, v147 :: v_dual_add_f32 v212, v212, v148
        v_dual_add_f32 v213, v213, v149 :: v_dual_add_f32 v214, v214, v150
        v_dual_add_f32 v215, v215, v151 :: v_dual_add_f32 v216, v216, v152
        v_dual_add_f32 v217, v217, v153 :: v_dual_add_f32 v218, v218, v154
        v_dual_add_f32 v219, v219, v155 :: v_dual_add_f32 v220, v220, v156
        v_dual_add_f32 v221, v221, v157 :: v_dual_add_f32 v222, v222, v158
        v_dual_add_f32 v159, v159, v191 :: v_dual_add_f32 v160, v160, v192
        v_dual_add_f32 v161, v161, v193 :: v_dual_add_f32 v162, v162, v194
        v_dual_add_f32 v163, v163, v195 :: v_dual_add_f32 v164, v164, v196
        v_dual_add_f32 v165, v165, v197 :: v_dual_add_f32 v166, v166, v198
        v_dual_add_f32 v167, v167, v199 :: v_dual_add_f32 v168, v168, v200
        v_dual_add_f32 v169, v169, v201 :: v_dual_add_f32 v170, v170, v202
        v_dual_add_f32 v171, v171, v203 :: v_dual_add_f32 v172, v172, v204
        v_dual_add_f32 v173, v173, v205 :: v_dual_add_f32 v174, v174, v206
        v_dual_add_f32 v175, v175, v207 :: v_dual_add_f32 v176, v176, v208
        v_dual_add_f32 v177, v177, v209 :: v_dual_add_f32 v178, v178, v210
        v_dual_add_f32 v179, v179, v211 :: v_dual_add_f32 v180, v180, v212
        v_dual_add_f32 v181, v181, v213 :: v_dual_add_f32 v182, v182, v214
        v_dual_add_f32 v183, v183, v215 :: v_dual_add_f32 v184, v184, v216
        v_dual_add_f32 v185, v185, v217 :: v_dual_add_f32 v186, v186, v218
        v_dual_add_f32 v187, v187, v219 :: v_dual_add_f32 v188, v188, v220
        v_dual_add_f32 v189, v189, v221 :: v_dual_add_f32 v190, v190, v222
        ds_store_b32 v68, v159 offset:0
        ds_store_b32 v68, v160 offset:128
        ds_store_b32 v68, v161 offset:256
        ds_store_b32 v68, v162 offset:384
        ds_store_b32 v68, v163 offset:512
        ds_store_b32 v68, v164 offset:640
        ds_store_b32 v68, v165 offset:768
        ds_store_b32 v68, v166 offset:896
        ds_store_b32 v68, v167 offset:1024
        ds_store_b32 v68, v168 offset:1152
        ds_store_b32 v68, v169 offset:1280
        ds_store_b32 v68, v170 offset:1408
        ds_store_b32 v68, v171 offset:1536
        ds_store_b32 v68, v172 offset:1664
        ds_store_b32 v68, v173 offset:1792
        ds_store_b32 v68, v174 offset:1920
        ds_store_b32 v68, v175 offset:2048
        ds_store_b32 v68, v176 offset:2176
        ds_store_b32 v68, v177 offset:2304
        ds_store_b32 v68, v178 offset:2432
        ds_store_b32 v68, v179 offset:2560
        ds_store_b32 v68, v180 offset:2688
        ds_store_b32 v68, v181 offset:2816
        ds_store_b32 v68, v182 offset:2944
        ds_store_b32 v68, v183 offset:3072
        ds_store_b32 v68, v184 offset:3200
        ds_store_b32 v68, v185 offset:3328
        ds_store_b32 v68, v186 offset:3456
        ds_store_b32 v68, v187 offset:3584
        ds_store_b32 v68, v188 offset:3712
        ds_store_b32 v68, v189 offset:3840
        ds_store_b32 v68, v190 offset:3968
        s_wait_dscnt 0x0
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
.Lguw_fold4:
        v_dual_mov_b32 v191, v127 :: v_dual_mov_b32 v192, v128
        v_dual_mov_b32 v193, v129 :: v_dual_mov_b32 v194, v130
        v_dual_mov_b32 v195, v131 :: v_dual_mov_b32 v196, v132
        v_dual_mov_b32 v197, v133 :: v_dual_mov_b32 v198, v134
        v_dual_mov_b32 v199, v135 :: v_dual_mov_b32 v200, v136
        v_dual_mov_b32 v201, v137 :: v_dual_mov_b32 v202, v138
        v_dual_mov_b32 v203, v139 :: v_dual_mov_b32 v204, v140
        v_dual_mov_b32 v205, v141 :: v_dual_mov_b32 v206, v142
        v_dual_mov_b32 v207, v143 :: v_dual_mov_b32 v208, v144
        v_dual_mov_b32 v209, v145 :: v_dual_mov_b32 v210, v146
        v_dual_mov_b32 v211, v147 :: v_dual_mov_b32 v212, v148
        v_dual_mov_b32 v213, v149 :: v_dual_mov_b32 v214, v150
        v_dual_mov_b32 v215, v151 :: v_dual_mov_b32 v216, v152
        v_dual_mov_b32 v217, v153 :: v_dual_mov_b32 v218, v154
        v_dual_mov_b32 v219, v155 :: v_dual_mov_b32 v220, v156
        v_dual_mov_b32 v221, v157 :: v_dual_mov_b32 v222, v158
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
.Lguw_fold5:
        v_dual_add_f32 v191, v191, v127 :: v_dual_add_f32 v192, v192, v128
        v_dual_add_f32 v193, v193, v129 :: v_dual_add_f32 v194, v194, v130
        v_dual_add_f32 v195, v195, v131 :: v_dual_add_f32 v196, v196, v132
        v_dual_add_f32 v197, v197, v133 :: v_dual_add_f32 v198, v198, v134
        v_dual_add_f32 v199, v199, v135 :: v_dual_add_f32 v200, v200, v136
        v_dual_add_f32 v201, v201, v137 :: v_dual_add_f32 v202, v202, v138
        v_dual_add_f32 v203, v203, v139 :: v_dual_add_f32 v204, v204, v140
        v_dual_add_f32 v205, v205, v141 :: v_dual_add_f32 v206, v206, v142
        v_dual_add_f32 v207, v207, v143 :: v_dual_add_f32 v208, v208, v144
        v_dual_add_f32 v209, v209, v145 :: v_dual_add_f32 v210, v210, v146
        v_dual_add_f32 v211, v211, v147 :: v_dual_add_f32 v212, v212, v148
        v_dual_add_f32 v213, v213, v149 :: v_dual_add_f32 v214, v214, v150
        v_dual_add_f32 v215, v215, v151 :: v_dual_add_f32 v216, v216, v152
        v_dual_add_f32 v217, v217, v153 :: v_dual_add_f32 v218, v218, v154
        v_dual_add_f32 v219, v219, v155 :: v_dual_add_f32 v220, v220, v156
        v_dual_add_f32 v221, v221, v157 :: v_dual_add_f32 v222, v222, v158
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
.Lguw_fold6:
        v_dual_mov_b32 v159, v127 :: v_dual_mov_b32 v160, v128
        v_dual_mov_b32 v161, v129 :: v_dual_mov_b32 v162, v130
        v_dual_mov_b32 v163, v131 :: v_dual_mov_b32 v164, v132
        v_dual_mov_b32 v165, v133 :: v_dual_mov_b32 v166, v134
        v_dual_mov_b32 v167, v135 :: v_dual_mov_b32 v168, v136
        v_dual_mov_b32 v169, v137 :: v_dual_mov_b32 v170, v138
        v_dual_mov_b32 v171, v139 :: v_dual_mov_b32 v172, v140
        v_dual_mov_b32 v173, v141 :: v_dual_mov_b32 v174, v142
        v_dual_mov_b32 v175, v143 :: v_dual_mov_b32 v176, v144
        v_dual_mov_b32 v177, v145 :: v_dual_mov_b32 v178, v146
        v_dual_mov_b32 v179, v147 :: v_dual_mov_b32 v180, v148
        v_dual_mov_b32 v181, v149 :: v_dual_mov_b32 v182, v150
        v_dual_mov_b32 v183, v151 :: v_dual_mov_b32 v184, v152
        v_dual_mov_b32 v185, v153 :: v_dual_mov_b32 v186, v154
        v_dual_mov_b32 v187, v155 :: v_dual_mov_b32 v188, v156
        v_dual_mov_b32 v189, v157 :: v_dual_mov_b32 v190, v158
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
.Lguw_fold7:
        v_dual_add_f32 v159, v159, v127 :: v_dual_add_f32 v160, v160, v128
        v_dual_add_f32 v161, v161, v129 :: v_dual_add_f32 v162, v162, v130
        v_dual_add_f32 v163, v163, v131 :: v_dual_add_f32 v164, v164, v132
        v_dual_add_f32 v165, v165, v133 :: v_dual_add_f32 v166, v166, v134
        v_dual_add_f32 v167, v167, v135 :: v_dual_add_f32 v168, v168, v136
        v_dual_add_f32 v169, v169, v137 :: v_dual_add_f32 v170, v170, v138
        v_dual_add_f32 v171, v171, v139 :: v_dual_add_f32 v172, v172, v140
        v_dual_add_f32 v173, v173, v141 :: v_dual_add_f32 v174, v174, v142
        v_dual_add_f32 v175, v175, v143 :: v_dual_add_f32 v176, v176, v144
        v_dual_add_f32 v177, v177, v145 :: v_dual_add_f32 v178, v178, v146
        v_dual_add_f32 v179, v179, v147 :: v_dual_add_f32 v180, v180, v148
        v_dual_add_f32 v181, v181, v149 :: v_dual_add_f32 v182, v182, v150
        v_dual_add_f32 v183, v183, v151 :: v_dual_add_f32 v184, v184, v152
        v_dual_add_f32 v185, v185, v153 :: v_dual_add_f32 v186, v186, v154
        v_dual_add_f32 v187, v187, v155 :: v_dual_add_f32 v188, v188, v156
        v_dual_add_f32 v189, v189, v157 :: v_dual_add_f32 v190, v190, v158
        v_dual_add_f32 v191, v191, v159 :: v_dual_add_f32 v192, v192, v160
        v_dual_add_f32 v193, v193, v161 :: v_dual_add_f32 v194, v194, v162
        v_dual_add_f32 v195, v195, v163 :: v_dual_add_f32 v196, v196, v164
        v_dual_add_f32 v197, v197, v165 :: v_dual_add_f32 v198, v198, v166
        v_dual_add_f32 v199, v199, v167 :: v_dual_add_f32 v200, v200, v168
        v_dual_add_f32 v201, v201, v169 :: v_dual_add_f32 v202, v202, v170
        v_dual_add_f32 v203, v203, v171 :: v_dual_add_f32 v204, v204, v172
        v_dual_add_f32 v205, v205, v173 :: v_dual_add_f32 v206, v206, v174
        v_dual_add_f32 v207, v207, v175 :: v_dual_add_f32 v208, v208, v176
        v_dual_add_f32 v209, v209, v177 :: v_dual_add_f32 v210, v210, v178
        v_dual_add_f32 v211, v211, v179 :: v_dual_add_f32 v212, v212, v180
        v_dual_add_f32 v213, v213, v181 :: v_dual_add_f32 v214, v214, v182
        v_dual_add_f32 v215, v215, v183 :: v_dual_add_f32 v216, v216, v184
        v_dual_add_f32 v217, v217, v185 :: v_dual_add_f32 v218, v218, v186
        v_dual_add_f32 v219, v219, v187 :: v_dual_add_f32 v220, v220, v188
        v_dual_add_f32 v221, v221, v189 :: v_dual_add_f32 v222, v222, v190
        ds_load_b32 v159, v68 offset:0
        ds_load_b32 v160, v68 offset:128
        ds_load_b32 v161, v68 offset:256
        ds_load_b32 v162, v68 offset:384
        ds_load_b32 v163, v68 offset:512
        ds_load_b32 v164, v68 offset:640
        ds_load_b32 v165, v68 offset:768
        ds_load_b32 v166, v68 offset:896
        ds_load_b32 v167, v68 offset:1024
        ds_load_b32 v168, v68 offset:1152
        ds_load_b32 v169, v68 offset:1280
        ds_load_b32 v170, v68 offset:1408
        ds_load_b32 v171, v68 offset:1536
        ds_load_b32 v172, v68 offset:1664
        ds_load_b32 v173, v68 offset:1792
        ds_load_b32 v174, v68 offset:1920
        ds_load_b32 v175, v68 offset:2048
        ds_load_b32 v176, v68 offset:2176
        ds_load_b32 v177, v68 offset:2304
        ds_load_b32 v178, v68 offset:2432
        ds_load_b32 v179, v68 offset:2560
        ds_load_b32 v180, v68 offset:2688
        ds_load_b32 v181, v68 offset:2816
        ds_load_b32 v182, v68 offset:2944
        ds_load_b32 v183, v68 offset:3072
        ds_load_b32 v184, v68 offset:3200
        ds_load_b32 v185, v68 offset:3328
        ds_load_b32 v186, v68 offset:3456
        ds_load_b32 v187, v68 offset:3584
        ds_load_b32 v188, v68 offset:3712
        ds_load_b32 v189, v68 offset:3840
        ds_load_b32 v190, v68 offset:3968
        s_wait_dscnt 0x0
        v_dual_add_f32 v159, v159, v191 :: v_dual_add_f32 v160, v160, v192
        v_dual_add_f32 v161, v161, v193 :: v_dual_add_f32 v162, v162, v194
        v_dual_add_f32 v163, v163, v195 :: v_dual_add_f32 v164, v164, v196
        v_dual_add_f32 v165, v165, v197 :: v_dual_add_f32 v166, v166, v198
        v_dual_add_f32 v167, v167, v199 :: v_dual_add_f32 v168, v168, v200
        v_dual_add_f32 v169, v169, v201 :: v_dual_add_f32 v170, v170, v202
        v_dual_add_f32 v171, v171, v203 :: v_dual_add_f32 v172, v172, v204
        v_dual_add_f32 v173, v173, v205 :: v_dual_add_f32 v174, v174, v206
        v_dual_add_f32 v175, v175, v207 :: v_dual_add_f32 v176, v176, v208
        v_dual_add_f32 v177, v177, v209 :: v_dual_add_f32 v178, v178, v210
        v_dual_add_f32 v179, v179, v211 :: v_dual_add_f32 v180, v180, v212
        v_dual_add_f32 v181, v181, v213 :: v_dual_add_f32 v182, v182, v214
        v_dual_add_f32 v183, v183, v215 :: v_dual_add_f32 v184, v184, v216
        v_dual_add_f32 v185, v185, v217 :: v_dual_add_f32 v186, v186, v218
        v_dual_add_f32 v187, v187, v219 :: v_dual_add_f32 v188, v188, v220
        v_dual_add_f32 v189, v189, v221 :: v_dual_add_f32 v190, v190, v222
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        v_dual_mov_b32 v135, 0 :: v_dual_mov_b32 v136, 0
        v_dual_mov_b32 v137, 0 :: v_dual_mov_b32 v138, 0
        v_dual_mov_b32 v139, 0 :: v_dual_mov_b32 v140, 0
        v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v142, 0
        v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v144, 0
        v_dual_mov_b32 v145, 0 :: v_dual_mov_b32 v146, 0
        v_dual_mov_b32 v147, 0 :: v_dual_mov_b32 v148, 0
        v_dual_mov_b32 v149, 0 :: v_dual_mov_b32 v150, 0
        v_dual_mov_b32 v151, 0 :: v_dual_mov_b32 v152, 0
        v_dual_mov_b32 v153, 0 :: v_dual_mov_b32 v154, 0
        v_dual_mov_b32 v155, 0 :: v_dual_mov_b32 v156, 0
        v_dual_mov_b32 v157, 0 :: v_dual_mov_b32 v158, 0
        s_add_u32 s31, s31, 1
        s_branch .Lguw_check
        // the next block, from the bank its operands were loaded into
.Lguw_next:
        s_cmp_ge_u32 s50, s28
        s_cbranch_scc1 .Lguw_walked
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s54, 0
        s_cbranch_scc0 .Lguw_block1
.Lguw_block0:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Lguw_ahead0
        global_load_dword v32, v4, s[34:35] offset:0
        global_load_dword v33, v4, s[34:35] offset:128
        global_load_dwordx2 v[34:35], v5, s[34:35]
        global_load_dwordx4 v[36:39], v6, s[46:47] offset:0
        global_load_dwordx4 v[40:43], v6, s[46:47] offset:16
        global_load_dwordx4 v[44:47], v6, s[46:47] offset:32
        global_load_dwordx4 v[48:51], v6, s[46:47] offset:48
        global_load_dwordx4 v[52:55], v7, s[48:49]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s46, s46, 2048
        s_addc_u32 s47, s47, 0
        s_add_u32 s48, s48, 256
        s_addc_u32 s49, s49, 0
        s_wait_loadcnt 0x8
        s_branch .Lguw_ready0
.Lguw_ahead0:
        s_wait_loadcnt 0x0
.Lguw_ready0:
        v_and_b32 v113, 0x07070707, v8
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v8
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v56, v115, v114, v116
        v_lshrrev_b32 v116, 4, v8
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v8
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v57, v115, v114, v116
        v_and_b32 v113, 0x07070707, v9
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v9
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v58, v115, v114, v116
        v_lshrrev_b32 v116, 4, v9
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v9
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v59, v115, v114, v116
        v_bfe_u32 v117, v10, 0, 8
        v_ldexp_f32 v60, 0x00200000, v117
        v_bfe_u32 v118, v10, 8, 8
        v_ldexp_f32 v61, 0x00200000, v118
        v_bfe_u32 v117, v10, 16, 8
        v_ldexp_f32 v62, 0x00200000, v117
        v_bfe_u32 v118, v10, 24, 8
        v_ldexp_f32 v63, 0x00200000, v118
        v_bfe_u32 v117, v11, 0, 8
        v_ldexp_f32 v64, 0x00200000, v117
        v_bfe_u32 v118, v11, 8, 8
        v_ldexp_f32 v65, 0x00200000, v118
        v_bfe_u32 v117, v11, 16, 8
        v_ldexp_f32 v66, 0x00200000, v117
        v_bfe_u32 v118, v11, 24, 8
        v_ldexp_f32 v67, 0x00200000, v118
        v_dual_mov_b32 v69, v28 :: v_dual_mov_b32 v70, v29
        v_dual_mov_b32 v71, v30 :: v_dual_mov_b32 v72, v31
        v_wmma_i32_16x16x16_iu8 v[81:88], v[56:57], v[12:13], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[89:96], v[56:57], v[16:17], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[97:104], v[56:57], v[20:21], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[105:112], v[56:57], v[24:25], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[81:88], v[58:59], v[14:15], v[81:88] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[89:96], v[58:59], v[18:19], v[89:96] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[97:104], v[58:59], v[22:23], v[97:104] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[105:112], v[58:59], v[26:27], v[105:112] neg_lo:[1,1,0]
        v_dual_subrev_f32 v81, s55, v81 :: v_dual_subrev_f32 v82, s55, v82
        v_dual_subrev_f32 v83, s55, v83 :: v_dual_subrev_f32 v84, s55, v84
        v_dual_subrev_f32 v85, s55, v85 :: v_dual_subrev_f32 v86, s55, v86
        v_dual_subrev_f32 v87, s55, v87 :: v_dual_subrev_f32 v88, s55, v88
        v_dual_mul_f32 v119, v60, v28 :: v_dual_mul_f32 v120, v61, v69
        v_dual_mul_f32 v121, v62, v28 :: v_dual_mul_f32 v122, v63, v69
        v_dual_mul_f32 v123, v64, v28 :: v_dual_mul_f32 v124, v65, v69
        v_dual_mul_f32 v125, v66, v28 :: v_dual_mul_f32 v126, v67, v69
        v_dual_mul_f32 v81, v81, v119 :: v_dual_mul_f32 v82, v82, v120
        v_dual_mul_f32 v83, v83, v121 :: v_dual_mul_f32 v84, v84, v122
        v_dual_mul_f32 v85, v85, v123 :: v_dual_mul_f32 v86, v86, v124
        v_dual_mul_f32 v87, v87, v125 :: v_dual_mul_f32 v88, v88, v126
        v_dual_add_f32 v127, v127, v81 :: v_dual_add_f32 v128, v128, v82
        v_dual_add_f32 v129, v129, v83 :: v_dual_add_f32 v130, v130, v84
        v_dual_add_f32 v131, v131, v85 :: v_dual_add_f32 v132, v132, v86
        v_dual_add_f32 v133, v133, v87 :: v_dual_add_f32 v134, v134, v88
        v_dual_subrev_f32 v89, s55, v89 :: v_dual_subrev_f32 v90, s55, v90
        v_dual_subrev_f32 v91, s55, v91 :: v_dual_subrev_f32 v92, s55, v92
        v_dual_subrev_f32 v93, s55, v93 :: v_dual_subrev_f32 v94, s55, v94
        v_dual_subrev_f32 v95, s55, v95 :: v_dual_subrev_f32 v96, s55, v96
        v_dual_mul_f32 v119, v60, v29 :: v_dual_mul_f32 v120, v61, v70
        v_dual_mul_f32 v121, v62, v29 :: v_dual_mul_f32 v122, v63, v70
        v_dual_mul_f32 v123, v64, v29 :: v_dual_mul_f32 v124, v65, v70
        v_dual_mul_f32 v125, v66, v29 :: v_dual_mul_f32 v126, v67, v70
        v_dual_mul_f32 v89, v89, v119 :: v_dual_mul_f32 v90, v90, v120
        v_dual_mul_f32 v91, v91, v121 :: v_dual_mul_f32 v92, v92, v122
        v_dual_mul_f32 v93, v93, v123 :: v_dual_mul_f32 v94, v94, v124
        v_dual_mul_f32 v95, v95, v125 :: v_dual_mul_f32 v96, v96, v126
        v_dual_add_f32 v135, v135, v89 :: v_dual_add_f32 v136, v136, v90
        v_dual_add_f32 v137, v137, v91 :: v_dual_add_f32 v138, v138, v92
        v_dual_add_f32 v139, v139, v93 :: v_dual_add_f32 v140, v140, v94
        v_dual_add_f32 v141, v141, v95 :: v_dual_add_f32 v142, v142, v96
        v_dual_subrev_f32 v97, s55, v97 :: v_dual_subrev_f32 v98, s55, v98
        v_dual_subrev_f32 v99, s55, v99 :: v_dual_subrev_f32 v100, s55, v100
        v_dual_subrev_f32 v101, s55, v101 :: v_dual_subrev_f32 v102, s55, v102
        v_dual_subrev_f32 v103, s55, v103 :: v_dual_subrev_f32 v104, s55, v104
        v_dual_mul_f32 v119, v60, v30 :: v_dual_mul_f32 v120, v61, v71
        v_dual_mul_f32 v121, v62, v30 :: v_dual_mul_f32 v122, v63, v71
        v_dual_mul_f32 v123, v64, v30 :: v_dual_mul_f32 v124, v65, v71
        v_dual_mul_f32 v125, v66, v30 :: v_dual_mul_f32 v126, v67, v71
        v_dual_mul_f32 v97, v97, v119 :: v_dual_mul_f32 v98, v98, v120
        v_dual_mul_f32 v99, v99, v121 :: v_dual_mul_f32 v100, v100, v122
        v_dual_mul_f32 v101, v101, v123 :: v_dual_mul_f32 v102, v102, v124
        v_dual_mul_f32 v103, v103, v125 :: v_dual_mul_f32 v104, v104, v126
        v_dual_add_f32 v143, v143, v97 :: v_dual_add_f32 v144, v144, v98
        v_dual_add_f32 v145, v145, v99 :: v_dual_add_f32 v146, v146, v100
        v_dual_add_f32 v147, v147, v101 :: v_dual_add_f32 v148, v148, v102
        v_dual_add_f32 v149, v149, v103 :: v_dual_add_f32 v150, v150, v104
        v_dual_subrev_f32 v105, s55, v105 :: v_dual_subrev_f32 v106, s55, v106
        v_dual_subrev_f32 v107, s55, v107 :: v_dual_subrev_f32 v108, s55, v108
        v_dual_subrev_f32 v109, s55, v109 :: v_dual_subrev_f32 v110, s55, v110
        v_dual_subrev_f32 v111, s55, v111 :: v_dual_subrev_f32 v112, s55, v112
        v_dual_mul_f32 v119, v60, v31 :: v_dual_mul_f32 v120, v61, v72
        v_dual_mul_f32 v121, v62, v31 :: v_dual_mul_f32 v122, v63, v72
        v_dual_mul_f32 v123, v64, v31 :: v_dual_mul_f32 v124, v65, v72
        v_dual_mul_f32 v125, v66, v31 :: v_dual_mul_f32 v126, v67, v72
        v_dual_mul_f32 v105, v105, v119 :: v_dual_mul_f32 v106, v106, v120
        v_dual_mul_f32 v107, v107, v121 :: v_dual_mul_f32 v108, v108, v122
        v_dual_mul_f32 v109, v109, v123 :: v_dual_mul_f32 v110, v110, v124
        v_dual_mul_f32 v111, v111, v125 :: v_dual_mul_f32 v112, v112, v126
        v_dual_add_f32 v151, v151, v105 :: v_dual_add_f32 v152, v152, v106
        v_dual_add_f32 v153, v153, v107 :: v_dual_add_f32 v154, v154, v108
        v_dual_add_f32 v155, v155, v109 :: v_dual_add_f32 v156, v156, v110
        v_dual_add_f32 v157, v157, v111 :: v_dual_add_f32 v158, v158, v112
        s_add_u32 s50, s50, 1
        s_mov_b32 s54, 1
        s_branch .Lguw_check
.Lguw_block1:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Lguw_ahead1
        global_load_dword v8, v4, s[34:35] offset:0
        global_load_dword v9, v4, s[34:35] offset:128
        global_load_dwordx2 v[10:11], v5, s[34:35]
        global_load_dwordx4 v[12:15], v6, s[46:47] offset:0
        global_load_dwordx4 v[16:19], v6, s[46:47] offset:16
        global_load_dwordx4 v[20:23], v6, s[46:47] offset:32
        global_load_dwordx4 v[24:27], v6, s[46:47] offset:48
        global_load_dwordx4 v[28:31], v7, s[48:49]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s46, s46, 2048
        s_addc_u32 s47, s47, 0
        s_add_u32 s48, s48, 256
        s_addc_u32 s49, s49, 0
        s_wait_loadcnt 0x8
        s_branch .Lguw_ready1
.Lguw_ahead1:
        s_wait_loadcnt 0x0
.Lguw_ready1:
        v_and_b32 v113, 0x07070707, v32
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v32
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v56, v115, v114, v116
        v_lshrrev_b32 v116, 4, v32
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v32
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v57, v115, v114, v116
        v_and_b32 v113, 0x07070707, v33
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v33
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v58, v115, v114, v116
        v_lshrrev_b32 v116, 4, v33
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v33
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v59, v115, v114, v116
        v_bfe_u32 v117, v34, 0, 8
        v_ldexp_f32 v60, 0x00200000, v117
        v_bfe_u32 v118, v34, 8, 8
        v_ldexp_f32 v61, 0x00200000, v118
        v_bfe_u32 v117, v34, 16, 8
        v_ldexp_f32 v62, 0x00200000, v117
        v_bfe_u32 v118, v34, 24, 8
        v_ldexp_f32 v63, 0x00200000, v118
        v_bfe_u32 v117, v35, 0, 8
        v_ldexp_f32 v64, 0x00200000, v117
        v_bfe_u32 v118, v35, 8, 8
        v_ldexp_f32 v65, 0x00200000, v118
        v_bfe_u32 v117, v35, 16, 8
        v_ldexp_f32 v66, 0x00200000, v117
        v_bfe_u32 v118, v35, 24, 8
        v_ldexp_f32 v67, 0x00200000, v118
        v_dual_mov_b32 v69, v52 :: v_dual_mov_b32 v70, v53
        v_dual_mov_b32 v71, v54 :: v_dual_mov_b32 v72, v55
        v_wmma_i32_16x16x16_iu8 v[81:88], v[56:57], v[36:37], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[89:96], v[56:57], v[40:41], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[97:104], v[56:57], v[44:45], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[105:112], v[56:57], v[48:49], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[81:88], v[58:59], v[38:39], v[81:88] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[89:96], v[58:59], v[42:43], v[89:96] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[97:104], v[58:59], v[46:47], v[97:104] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[105:112], v[58:59], v[50:51], v[105:112] neg_lo:[1,1,0]
        v_dual_subrev_f32 v81, s55, v81 :: v_dual_subrev_f32 v82, s55, v82
        v_dual_subrev_f32 v83, s55, v83 :: v_dual_subrev_f32 v84, s55, v84
        v_dual_subrev_f32 v85, s55, v85 :: v_dual_subrev_f32 v86, s55, v86
        v_dual_subrev_f32 v87, s55, v87 :: v_dual_subrev_f32 v88, s55, v88
        v_dual_mul_f32 v119, v60, v52 :: v_dual_mul_f32 v120, v61, v69
        v_dual_mul_f32 v121, v62, v52 :: v_dual_mul_f32 v122, v63, v69
        v_dual_mul_f32 v123, v64, v52 :: v_dual_mul_f32 v124, v65, v69
        v_dual_mul_f32 v125, v66, v52 :: v_dual_mul_f32 v126, v67, v69
        v_dual_mul_f32 v81, v81, v119 :: v_dual_mul_f32 v82, v82, v120
        v_dual_mul_f32 v83, v83, v121 :: v_dual_mul_f32 v84, v84, v122
        v_dual_mul_f32 v85, v85, v123 :: v_dual_mul_f32 v86, v86, v124
        v_dual_mul_f32 v87, v87, v125 :: v_dual_mul_f32 v88, v88, v126
        v_dual_add_f32 v127, v127, v81 :: v_dual_add_f32 v128, v128, v82
        v_dual_add_f32 v129, v129, v83 :: v_dual_add_f32 v130, v130, v84
        v_dual_add_f32 v131, v131, v85 :: v_dual_add_f32 v132, v132, v86
        v_dual_add_f32 v133, v133, v87 :: v_dual_add_f32 v134, v134, v88
        v_dual_subrev_f32 v89, s55, v89 :: v_dual_subrev_f32 v90, s55, v90
        v_dual_subrev_f32 v91, s55, v91 :: v_dual_subrev_f32 v92, s55, v92
        v_dual_subrev_f32 v93, s55, v93 :: v_dual_subrev_f32 v94, s55, v94
        v_dual_subrev_f32 v95, s55, v95 :: v_dual_subrev_f32 v96, s55, v96
        v_dual_mul_f32 v119, v60, v53 :: v_dual_mul_f32 v120, v61, v70
        v_dual_mul_f32 v121, v62, v53 :: v_dual_mul_f32 v122, v63, v70
        v_dual_mul_f32 v123, v64, v53 :: v_dual_mul_f32 v124, v65, v70
        v_dual_mul_f32 v125, v66, v53 :: v_dual_mul_f32 v126, v67, v70
        v_dual_mul_f32 v89, v89, v119 :: v_dual_mul_f32 v90, v90, v120
        v_dual_mul_f32 v91, v91, v121 :: v_dual_mul_f32 v92, v92, v122
        v_dual_mul_f32 v93, v93, v123 :: v_dual_mul_f32 v94, v94, v124
        v_dual_mul_f32 v95, v95, v125 :: v_dual_mul_f32 v96, v96, v126
        v_dual_add_f32 v135, v135, v89 :: v_dual_add_f32 v136, v136, v90
        v_dual_add_f32 v137, v137, v91 :: v_dual_add_f32 v138, v138, v92
        v_dual_add_f32 v139, v139, v93 :: v_dual_add_f32 v140, v140, v94
        v_dual_add_f32 v141, v141, v95 :: v_dual_add_f32 v142, v142, v96
        v_dual_subrev_f32 v97, s55, v97 :: v_dual_subrev_f32 v98, s55, v98
        v_dual_subrev_f32 v99, s55, v99 :: v_dual_subrev_f32 v100, s55, v100
        v_dual_subrev_f32 v101, s55, v101 :: v_dual_subrev_f32 v102, s55, v102
        v_dual_subrev_f32 v103, s55, v103 :: v_dual_subrev_f32 v104, s55, v104
        v_dual_mul_f32 v119, v60, v54 :: v_dual_mul_f32 v120, v61, v71
        v_dual_mul_f32 v121, v62, v54 :: v_dual_mul_f32 v122, v63, v71
        v_dual_mul_f32 v123, v64, v54 :: v_dual_mul_f32 v124, v65, v71
        v_dual_mul_f32 v125, v66, v54 :: v_dual_mul_f32 v126, v67, v71
        v_dual_mul_f32 v97, v97, v119 :: v_dual_mul_f32 v98, v98, v120
        v_dual_mul_f32 v99, v99, v121 :: v_dual_mul_f32 v100, v100, v122
        v_dual_mul_f32 v101, v101, v123 :: v_dual_mul_f32 v102, v102, v124
        v_dual_mul_f32 v103, v103, v125 :: v_dual_mul_f32 v104, v104, v126
        v_dual_add_f32 v143, v143, v97 :: v_dual_add_f32 v144, v144, v98
        v_dual_add_f32 v145, v145, v99 :: v_dual_add_f32 v146, v146, v100
        v_dual_add_f32 v147, v147, v101 :: v_dual_add_f32 v148, v148, v102
        v_dual_add_f32 v149, v149, v103 :: v_dual_add_f32 v150, v150, v104
        v_dual_subrev_f32 v105, s55, v105 :: v_dual_subrev_f32 v106, s55, v106
        v_dual_subrev_f32 v107, s55, v107 :: v_dual_subrev_f32 v108, s55, v108
        v_dual_subrev_f32 v109, s55, v109 :: v_dual_subrev_f32 v110, s55, v110
        v_dual_subrev_f32 v111, s55, v111 :: v_dual_subrev_f32 v112, s55, v112
        v_dual_mul_f32 v119, v60, v55 :: v_dual_mul_f32 v120, v61, v72
        v_dual_mul_f32 v121, v62, v55 :: v_dual_mul_f32 v122, v63, v72
        v_dual_mul_f32 v123, v64, v55 :: v_dual_mul_f32 v124, v65, v72
        v_dual_mul_f32 v125, v66, v55 :: v_dual_mul_f32 v126, v67, v72
        v_dual_mul_f32 v105, v105, v119 :: v_dual_mul_f32 v106, v106, v120
        v_dual_mul_f32 v107, v107, v121 :: v_dual_mul_f32 v108, v108, v122
        v_dual_mul_f32 v109, v109, v123 :: v_dual_mul_f32 v110, v110, v124
        v_dual_mul_f32 v111, v111, v125 :: v_dual_mul_f32 v112, v112, v126
        v_dual_add_f32 v151, v151, v105 :: v_dual_add_f32 v152, v152, v106
        v_dual_add_f32 v153, v153, v107 :: v_dual_add_f32 v154, v154, v108
        v_dual_add_f32 v155, v155, v109 :: v_dual_add_f32 v156, v156, v110
        v_dual_add_f32 v157, v157, v111 :: v_dual_add_f32 v158, v158, v112
        s_add_u32 s50, s50, 1
        s_mov_b32 s54, 0
        s_branch .Lguw_check
.Lguw_walked:
        // every wave has read its stash back before the stashes become the exchange
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the lane's element (tile q, register r): token 16 q + row, j = 16 (w % 2) + 8 h + r
        v_lshlrev_b32 v117, 5, v3
        s_and_b32 s23, s52, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s23, s23, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v117, s23, v117
        v_lshl_add_u32 v117, v2, 3, v117
        v_lshlrev_b32 v117, 2, v117
        // the up waves hand their outputs to the gate waves
        s_cmp_lt_u32 s52, 2
        s_cbranch_scc1 .Lguw_handed
        ds_store_b32 v117, v159 offset:0
        ds_store_b32 v117, v160 offset:4
        ds_store_b32 v117, v161 offset:8
        ds_store_b32 v117, v162 offset:12
        ds_store_b32 v117, v163 offset:16
        ds_store_b32 v117, v164 offset:20
        ds_store_b32 v117, v165 offset:24
        ds_store_b32 v117, v166 offset:28
        ds_store_b32 v117, v167 offset:2048
        ds_store_b32 v117, v168 offset:2052
        ds_store_b32 v117, v169 offset:2056
        ds_store_b32 v117, v170 offset:2060
        ds_store_b32 v117, v171 offset:2064
        ds_store_b32 v117, v172 offset:2068
        ds_store_b32 v117, v173 offset:2072
        ds_store_b32 v117, v174 offset:2076
        ds_store_b32 v117, v175 offset:4096
        ds_store_b32 v117, v176 offset:4100
        ds_store_b32 v117, v177 offset:4104
        ds_store_b32 v117, v178 offset:4108
        ds_store_b32 v117, v179 offset:4112
        ds_store_b32 v117, v180 offset:4116
        ds_store_b32 v117, v181 offset:4120
        ds_store_b32 v117, v182 offset:4124
        ds_store_b32 v117, v183 offset:6144
        ds_store_b32 v117, v184 offset:6148
        ds_store_b32 v117, v185 offset:6152
        ds_store_b32 v117, v186 offset:6156
        ds_store_b32 v117, v187 offset:6160
        ds_store_b32 v117, v188 offset:6164
        ds_store_b32 v117, v189 offset:6168
        ds_store_b32 v117, v190 offset:6172
.Lguw_handed:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lt_u32 s52, 2
        s_cbranch_scc0 .Lguw_gated
        // a = f32(silu(g) * u), a NaN canonical, into [token][j]
        s_mov_b32 s100, 0x3f31725d
        s_mov_b32 s101, 0x3e75edb4
        s_mov_b32 s102, 0x3d648e33
        s_mov_b32 s103, 0x3c13bcbc
        s_mov_b32 s104, 0x3af4ba64
        ds_load_b32 v127, v117 offset:0
        ds_load_b32 v128, v117 offset:4
        ds_load_b32 v129, v117 offset:8
        ds_load_b32 v130, v117 offset:12
        ds_load_b32 v131, v117 offset:16
        ds_load_b32 v132, v117 offset:20
        ds_load_b32 v133, v117 offset:24
        ds_load_b32 v134, v117 offset:28
        ds_load_b32 v135, v117 offset:2048
        ds_load_b32 v136, v117 offset:2052
        ds_load_b32 v137, v117 offset:2056
        ds_load_b32 v138, v117 offset:2060
        ds_load_b32 v139, v117 offset:2064
        ds_load_b32 v140, v117 offset:2068
        ds_load_b32 v141, v117 offset:2072
        ds_load_b32 v142, v117 offset:2076
        ds_load_b32 v143, v117 offset:4096
        ds_load_b32 v144, v117 offset:4100
        ds_load_b32 v145, v117 offset:4104
        ds_load_b32 v146, v117 offset:4108
        ds_load_b32 v147, v117 offset:4112
        ds_load_b32 v148, v117 offset:4116
        ds_load_b32 v149, v117 offset:4120
        ds_load_b32 v150, v117 offset:4124
        ds_load_b32 v151, v117 offset:6144
        ds_load_b32 v152, v117 offset:6148
        ds_load_b32 v153, v117 offset:6152
        ds_load_b32 v154, v117 offset:6156
        ds_load_b32 v155, v117 offset:6160
        ds_load_b32 v156, v117 offset:6164
        ds_load_b32 v157, v117 offset:6168
        ds_load_b32 v158, v117 offset:6172
        s_wait_dscnt 0x0
        v_mul_f32 v191, 0xbfb8aa3b, v159
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v159
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v159, v196, v159
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v159, v197, v196, v159
        v_cmp_u_f32 vcc_lo, v159, v159
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v159, v159, 0x7fc00000, vcc_lo
        v_mul_f32 v159, v159, v127
        v_cmp_u_f32 vcc_lo, v159, v159
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v159, v159, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v159 offset:8192
        v_mul_f32 v191, 0xbfb8aa3b, v160
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v160
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v160, v196, v160
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v160, v197, v196, v160
        v_cmp_u_f32 vcc_lo, v160, v160
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v160, v160, 0x7fc00000, vcc_lo
        v_mul_f32 v160, v160, v128
        v_cmp_u_f32 vcc_lo, v160, v160
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v160, v160, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v160 offset:8196
        v_mul_f32 v191, 0xbfb8aa3b, v161
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v161
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v161, v196, v161
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v161, v197, v196, v161
        v_cmp_u_f32 vcc_lo, v161, v161
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v161, v161, 0x7fc00000, vcc_lo
        v_mul_f32 v161, v161, v129
        v_cmp_u_f32 vcc_lo, v161, v161
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v161, v161, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v161 offset:8200
        v_mul_f32 v191, 0xbfb8aa3b, v162
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v162
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v162, v196, v162
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v162, v197, v196, v162
        v_cmp_u_f32 vcc_lo, v162, v162
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v162, v162, 0x7fc00000, vcc_lo
        v_mul_f32 v162, v162, v130
        v_cmp_u_f32 vcc_lo, v162, v162
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v162, v162, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v162 offset:8204
        v_mul_f32 v191, 0xbfb8aa3b, v163
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v163
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v163, v196, v163
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v163, v197, v196, v163
        v_cmp_u_f32 vcc_lo, v163, v163
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v163, v163, 0x7fc00000, vcc_lo
        v_mul_f32 v163, v163, v131
        v_cmp_u_f32 vcc_lo, v163, v163
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v163, v163, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v163 offset:8208
        v_mul_f32 v191, 0xbfb8aa3b, v164
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v164
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v164, v196, v164
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v164, v197, v196, v164
        v_cmp_u_f32 vcc_lo, v164, v164
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v164, v164, 0x7fc00000, vcc_lo
        v_mul_f32 v164, v164, v132
        v_cmp_u_f32 vcc_lo, v164, v164
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v164, v164, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v164 offset:8212
        v_mul_f32 v191, 0xbfb8aa3b, v165
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v165
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v165, v196, v165
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v165, v197, v196, v165
        v_cmp_u_f32 vcc_lo, v165, v165
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v165, v165, 0x7fc00000, vcc_lo
        v_mul_f32 v165, v165, v133
        v_cmp_u_f32 vcc_lo, v165, v165
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v165, v165, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v165 offset:8216
        v_mul_f32 v191, 0xbfb8aa3b, v166
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v166
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v166, v196, v166
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v166, v197, v196, v166
        v_cmp_u_f32 vcc_lo, v166, v166
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v166, v166, 0x7fc00000, vcc_lo
        v_mul_f32 v166, v166, v134
        v_cmp_u_f32 vcc_lo, v166, v166
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v166, v166, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v166 offset:8220
        v_mul_f32 v191, 0xbfb8aa3b, v167
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v167
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v167, v196, v167
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v167, v197, v196, v167
        v_cmp_u_f32 vcc_lo, v167, v167
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v167, v167, 0x7fc00000, vcc_lo
        v_mul_f32 v167, v167, v135
        v_cmp_u_f32 vcc_lo, v167, v167
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v167, v167, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v167 offset:10240
        v_mul_f32 v191, 0xbfb8aa3b, v168
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v168
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v168, v196, v168
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v168, v197, v196, v168
        v_cmp_u_f32 vcc_lo, v168, v168
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v168, v168, 0x7fc00000, vcc_lo
        v_mul_f32 v168, v168, v136
        v_cmp_u_f32 vcc_lo, v168, v168
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v168, v168, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v168 offset:10244
        v_mul_f32 v191, 0xbfb8aa3b, v169
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v169
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v169, v196, v169
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v169, v197, v196, v169
        v_cmp_u_f32 vcc_lo, v169, v169
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v169, v169, 0x7fc00000, vcc_lo
        v_mul_f32 v169, v169, v137
        v_cmp_u_f32 vcc_lo, v169, v169
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v169, v169, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v169 offset:10248
        v_mul_f32 v191, 0xbfb8aa3b, v170
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v170
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v170, v196, v170
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v170, v197, v196, v170
        v_cmp_u_f32 vcc_lo, v170, v170
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v170, v170, 0x7fc00000, vcc_lo
        v_mul_f32 v170, v170, v138
        v_cmp_u_f32 vcc_lo, v170, v170
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v170, v170, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v170 offset:10252
        v_mul_f32 v191, 0xbfb8aa3b, v171
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v171
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v171, v196, v171
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v171, v197, v196, v171
        v_cmp_u_f32 vcc_lo, v171, v171
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v171, v171, 0x7fc00000, vcc_lo
        v_mul_f32 v171, v171, v139
        v_cmp_u_f32 vcc_lo, v171, v171
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v171, v171, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v171 offset:10256
        v_mul_f32 v191, 0xbfb8aa3b, v172
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v172
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v172, v196, v172
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v172, v197, v196, v172
        v_cmp_u_f32 vcc_lo, v172, v172
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v172, v172, 0x7fc00000, vcc_lo
        v_mul_f32 v172, v172, v140
        v_cmp_u_f32 vcc_lo, v172, v172
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v172, v172, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v172 offset:10260
        v_mul_f32 v191, 0xbfb8aa3b, v173
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v173
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v173, v196, v173
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v173, v197, v196, v173
        v_cmp_u_f32 vcc_lo, v173, v173
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v173, v173, 0x7fc00000, vcc_lo
        v_mul_f32 v173, v173, v141
        v_cmp_u_f32 vcc_lo, v173, v173
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v173, v173, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v173 offset:10264
        v_mul_f32 v191, 0xbfb8aa3b, v174
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v174
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v174, v196, v174
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v174, v197, v196, v174
        v_cmp_u_f32 vcc_lo, v174, v174
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v174, v174, 0x7fc00000, vcc_lo
        v_mul_f32 v174, v174, v142
        v_cmp_u_f32 vcc_lo, v174, v174
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v174, v174, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v174 offset:10268
        v_mul_f32 v191, 0xbfb8aa3b, v175
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v175
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v175, v196, v175
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v175, v197, v196, v175
        v_cmp_u_f32 vcc_lo, v175, v175
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v175, v175, 0x7fc00000, vcc_lo
        v_mul_f32 v175, v175, v143
        v_cmp_u_f32 vcc_lo, v175, v175
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v175, v175, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v175 offset:12288
        v_mul_f32 v191, 0xbfb8aa3b, v176
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v176
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v176, v196, v176
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v176, v197, v196, v176
        v_cmp_u_f32 vcc_lo, v176, v176
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_mul_f32 v176, v176, v144
        v_cmp_u_f32 vcc_lo, v176, v176
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v176 offset:12292
        v_mul_f32 v191, 0xbfb8aa3b, v177
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v177
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v177, v196, v177
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v177, v197, v196, v177
        v_cmp_u_f32 vcc_lo, v177, v177
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_mul_f32 v177, v177, v145
        v_cmp_u_f32 vcc_lo, v177, v177
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v177 offset:12296
        v_mul_f32 v191, 0xbfb8aa3b, v178
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v178
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v178, v196, v178
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v178, v197, v196, v178
        v_cmp_u_f32 vcc_lo, v178, v178
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v178, v178, 0x7fc00000, vcc_lo
        v_mul_f32 v178, v178, v146
        v_cmp_u_f32 vcc_lo, v178, v178
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v178, v178, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v178 offset:12300
        v_mul_f32 v191, 0xbfb8aa3b, v179
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v179
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v179, v196, v179
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v179, v197, v196, v179
        v_cmp_u_f32 vcc_lo, v179, v179
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v179, v179, 0x7fc00000, vcc_lo
        v_mul_f32 v179, v179, v147
        v_cmp_u_f32 vcc_lo, v179, v179
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v179, v179, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v179 offset:12304
        v_mul_f32 v191, 0xbfb8aa3b, v180
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v180
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v180, v196, v180
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v180, v197, v196, v180
        v_cmp_u_f32 vcc_lo, v180, v180
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v180, v180, 0x7fc00000, vcc_lo
        v_mul_f32 v180, v180, v148
        v_cmp_u_f32 vcc_lo, v180, v180
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v180, v180, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v180 offset:12308
        v_mul_f32 v191, 0xbfb8aa3b, v181
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v181
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v181, v196, v181
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v181, v197, v196, v181
        v_cmp_u_f32 vcc_lo, v181, v181
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v181, v181, 0x7fc00000, vcc_lo
        v_mul_f32 v181, v181, v149
        v_cmp_u_f32 vcc_lo, v181, v181
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v181, v181, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v181 offset:12312
        v_mul_f32 v191, 0xbfb8aa3b, v182
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v182
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v182, v196, v182
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v182, v197, v196, v182
        v_cmp_u_f32 vcc_lo, v182, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v182, v182, 0x7fc00000, vcc_lo
        v_mul_f32 v182, v182, v150
        v_cmp_u_f32 vcc_lo, v182, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v182, v182, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v182 offset:12316
        v_mul_f32 v191, 0xbfb8aa3b, v183
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v183
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v183, v196, v183
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v183, v197, v196, v183
        v_cmp_u_f32 vcc_lo, v183, v183
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v183, v183, 0x7fc00000, vcc_lo
        v_mul_f32 v183, v183, v151
        v_cmp_u_f32 vcc_lo, v183, v183
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v183, v183, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v183 offset:14336
        v_mul_f32 v191, 0xbfb8aa3b, v184
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v184
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v184, v196, v184
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v184, v197, v196, v184
        v_cmp_u_f32 vcc_lo, v184, v184
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v184, v184, 0x7fc00000, vcc_lo
        v_mul_f32 v184, v184, v152
        v_cmp_u_f32 vcc_lo, v184, v184
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v184, v184, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v184 offset:14340
        v_mul_f32 v191, 0xbfb8aa3b, v185
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v185
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v185, v196, v185
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v185, v197, v196, v185
        v_cmp_u_f32 vcc_lo, v185, v185
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v185, v185, 0x7fc00000, vcc_lo
        v_mul_f32 v185, v185, v153
        v_cmp_u_f32 vcc_lo, v185, v185
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v185, v185, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v185 offset:14344
        v_mul_f32 v191, 0xbfb8aa3b, v186
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v186
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v186, v196, v186
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v186, v197, v196, v186
        v_cmp_u_f32 vcc_lo, v186, v186
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_mul_f32 v186, v186, v154
        v_cmp_u_f32 vcc_lo, v186, v186
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v186 offset:14348
        v_mul_f32 v191, 0xbfb8aa3b, v187
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v187
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v187, v196, v187
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v187, v197, v196, v187
        v_cmp_u_f32 vcc_lo, v187, v187
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v187, v187, 0x7fc00000, vcc_lo
        v_mul_f32 v187, v187, v155
        v_cmp_u_f32 vcc_lo, v187, v187
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v187, v187, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v187 offset:14352
        v_mul_f32 v191, 0xbfb8aa3b, v188
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v188
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v188, v196, v188
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v188, v197, v196, v188
        v_cmp_u_f32 vcc_lo, v188, v188
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v188, v188, 0x7fc00000, vcc_lo
        v_mul_f32 v188, v188, v156
        v_cmp_u_f32 vcc_lo, v188, v188
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v188, v188, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v188 offset:14356
        v_mul_f32 v191, 0xbfb8aa3b, v189
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v189
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v189, v196, v189
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v189, v197, v196, v189
        v_cmp_u_f32 vcc_lo, v189, v189
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v189, v189, 0x7fc00000, vcc_lo
        v_mul_f32 v189, v189, v157
        v_cmp_u_f32 vcc_lo, v189, v189
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v189, v189, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v189 offset:14360
        v_mul_f32 v191, 0xbfb8aa3b, v190
        v_floor_f32 v192, v191
        v_sub_f32 v193, v191, v192
        v_fma_f32 v194, s104, v193, s103
        v_fma_f32 v194, v194, v193, s102
        v_fma_f32 v194, v194, v193, s101
        v_fma_f32 v194, v194, v193, s100
        v_fma_f32 v194, v194, v193, 1.0
        v_cvt_i32_f32 v192, v192
        v_ldexp_f32 v195, v194, v192
        v_cmp_le_f32 vcc_lo, 0x43000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v195, v195, 0, vcc_lo
        v_add_f32 v196, 1.0, v195
        v_div_scale_f32 v197, null, v196, v196, v190
        v_rcp_f32 v198, v197
        v_xor_b32 v197, 0x80000000, v197
        v_fma_f32 v199, v197, v198, 1.0
        v_fmac_f32 v198, v199, v198
        v_div_scale_f32 v199, vcc_lo, v190, v196, v190
        v_mul_f32 v200, v199, v198
        v_fma_f32 v201, v197, v200, v199
        v_fmac_f32 v200, v201, v198
        v_fmac_f32 v199, v197, v200
        s_wait_alu 0xfffd
        v_div_fmas_f32 v197, v199, v198, v200
        v_div_fixup_f32 v190, v197, v196, v190
        v_cmp_u_f32 vcc_lo, v190, v190
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v190, v190, 0x7fc00000, vcc_lo
        v_mul_f32 v190, v190, v158
        v_cmp_u_f32 vcc_lo, v190, v190
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v190, v190, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v190 offset:14364
.Lguw_gated:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // lane n of wave w quantizes the pass's token 32 w + n's 32 values of a
        s_cmp_lt_u32 s52, 2
        s_cbranch_scc0 .Lguw_end
        s_lshl_b32 s23, s52, 5
        s_wait_alu 0xfffe
        v_add_nc_u32 v117, s23, v1
        s_sub_u32 s23, s27, s32
        s_wait_alu 0xfffe
        s_min_u32 s23, s23, 64
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s23, v117
        s_and_saveexec_b32 s105, vcc_lo
        v_lshlrev_b32 v118, 7, v117
        ds_load_b128 v[127:130], v118 offset:8192
        ds_load_b128 v[131:134], v118 offset:8208
        ds_load_b128 v[135:138], v118 offset:8224
        ds_load_b128 v[139:142], v118 offset:8240
        ds_load_b128 v[143:146], v118 offset:8256
        ds_load_b128 v[147:150], v118 offset:8272
        ds_load_b128 v[151:154], v118 offset:8288
        ds_load_b128 v[155:158], v118 offset:8304
        s_wait_dscnt 0x0
        // m: the largest magnitude pattern; every NaN pattern is above +inf's
        v_mov_b32 v159, 0
        v_and_b32 v160, 0x7fffffff, v127
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v128
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v129
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v130
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v131
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v132
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v133
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v134
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v135
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v136
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v137
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v138
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v139
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v140
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v141
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v142
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v143
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v144
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v145
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v146
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v147
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v148
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v149
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v150
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v151
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v152
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v153
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v154
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v155
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v156
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v157
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v158
        v_max_u32 v159, v159, v160
        v_mov_b32 v162, 0x42fe0000
        v_div_scale_f32 v164, null, v162, v162, v159
        v_rcp_f32 v165, v164
        v_xor_b32 v164, 0x80000000, v164
        v_fma_f32 v166, v164, v165, 1.0
        v_fmac_f32 v165, v166, v165
        v_div_scale_f32 v166, vcc_lo, v159, v162, v159
        v_mul_f32 v167, v166, v165
        v_fma_f32 v168, v164, v167, v166
        v_fmac_f32 v167, v168, v165
        v_fmac_f32 v166, v164, v167
        s_wait_alu 0xfffd
        v_div_fmas_f32 v164, v166, v165, v167
        v_div_fixup_f32 v163, v164, v162, v159
        v_div_scale_f32 v164, null, v159, v159, v162
        v_rcp_f32 v165, v164
        v_xor_b32 v164, 0x80000000, v164
        v_fma_f32 v166, v164, v165, 1.0
        v_fmac_f32 v165, v166, v165
        v_div_scale_f32 v166, vcc_lo, v162, v159, v162
        v_mul_f32 v167, v166, v165
        v_fma_f32 v168, v164, v167, v166
        v_fmac_f32 v167, v168, v165
        v_fmac_f32 v166, v164, v167
        s_wait_alu 0xfffd
        v_div_fmas_f32 v164, v166, v165, v167
        v_div_fixup_f32 v169, v164, v159, v162
        s_mov_b32 s60, 0xc2fe0000
        v_mul_f32 v127, v127, v169
        v_rndne_f32 v127, v127
        v_med3_num_f32 v127, v127, s60, 0x42fe0000
        v_cvt_i32_f32 v127, v127
        v_mul_f32 v128, v128, v169
        v_rndne_f32 v128, v128
        v_med3_num_f32 v128, v128, s60, 0x42fe0000
        v_cvt_i32_f32 v128, v128
        v_mul_f32 v129, v129, v169
        v_rndne_f32 v129, v129
        v_med3_num_f32 v129, v129, s60, 0x42fe0000
        v_cvt_i32_f32 v129, v129
        v_mul_f32 v130, v130, v169
        v_rndne_f32 v130, v130
        v_med3_num_f32 v130, v130, s60, 0x42fe0000
        v_cvt_i32_f32 v130, v130
        v_mul_f32 v131, v131, v169
        v_rndne_f32 v131, v131
        v_med3_num_f32 v131, v131, s60, 0x42fe0000
        v_cvt_i32_f32 v131, v131
        v_mul_f32 v132, v132, v169
        v_rndne_f32 v132, v132
        v_med3_num_f32 v132, v132, s60, 0x42fe0000
        v_cvt_i32_f32 v132, v132
        v_mul_f32 v133, v133, v169
        v_rndne_f32 v133, v133
        v_med3_num_f32 v133, v133, s60, 0x42fe0000
        v_cvt_i32_f32 v133, v133
        v_mul_f32 v134, v134, v169
        v_rndne_f32 v134, v134
        v_med3_num_f32 v134, v134, s60, 0x42fe0000
        v_cvt_i32_f32 v134, v134
        v_mul_f32 v135, v135, v169
        v_rndne_f32 v135, v135
        v_med3_num_f32 v135, v135, s60, 0x42fe0000
        v_cvt_i32_f32 v135, v135
        v_mul_f32 v136, v136, v169
        v_rndne_f32 v136, v136
        v_med3_num_f32 v136, v136, s60, 0x42fe0000
        v_cvt_i32_f32 v136, v136
        v_mul_f32 v137, v137, v169
        v_rndne_f32 v137, v137
        v_med3_num_f32 v137, v137, s60, 0x42fe0000
        v_cvt_i32_f32 v137, v137
        v_mul_f32 v138, v138, v169
        v_rndne_f32 v138, v138
        v_med3_num_f32 v138, v138, s60, 0x42fe0000
        v_cvt_i32_f32 v138, v138
        v_mul_f32 v139, v139, v169
        v_rndne_f32 v139, v139
        v_med3_num_f32 v139, v139, s60, 0x42fe0000
        v_cvt_i32_f32 v139, v139
        v_mul_f32 v140, v140, v169
        v_rndne_f32 v140, v140
        v_med3_num_f32 v140, v140, s60, 0x42fe0000
        v_cvt_i32_f32 v140, v140
        v_mul_f32 v141, v141, v169
        v_rndne_f32 v141, v141
        v_med3_num_f32 v141, v141, s60, 0x42fe0000
        v_cvt_i32_f32 v141, v141
        v_mul_f32 v142, v142, v169
        v_rndne_f32 v142, v142
        v_med3_num_f32 v142, v142, s60, 0x42fe0000
        v_cvt_i32_f32 v142, v142
        v_mul_f32 v143, v143, v169
        v_rndne_f32 v143, v143
        v_med3_num_f32 v143, v143, s60, 0x42fe0000
        v_cvt_i32_f32 v143, v143
        v_mul_f32 v144, v144, v169
        v_rndne_f32 v144, v144
        v_med3_num_f32 v144, v144, s60, 0x42fe0000
        v_cvt_i32_f32 v144, v144
        v_mul_f32 v145, v145, v169
        v_rndne_f32 v145, v145
        v_med3_num_f32 v145, v145, s60, 0x42fe0000
        v_cvt_i32_f32 v145, v145
        v_mul_f32 v146, v146, v169
        v_rndne_f32 v146, v146
        v_med3_num_f32 v146, v146, s60, 0x42fe0000
        v_cvt_i32_f32 v146, v146
        v_mul_f32 v147, v147, v169
        v_rndne_f32 v147, v147
        v_med3_num_f32 v147, v147, s60, 0x42fe0000
        v_cvt_i32_f32 v147, v147
        v_mul_f32 v148, v148, v169
        v_rndne_f32 v148, v148
        v_med3_num_f32 v148, v148, s60, 0x42fe0000
        v_cvt_i32_f32 v148, v148
        v_mul_f32 v149, v149, v169
        v_rndne_f32 v149, v149
        v_med3_num_f32 v149, v149, s60, 0x42fe0000
        v_cvt_i32_f32 v149, v149
        v_mul_f32 v150, v150, v169
        v_rndne_f32 v150, v150
        v_med3_num_f32 v150, v150, s60, 0x42fe0000
        v_cvt_i32_f32 v150, v150
        v_mul_f32 v151, v151, v169
        v_rndne_f32 v151, v151
        v_med3_num_f32 v151, v151, s60, 0x42fe0000
        v_cvt_i32_f32 v151, v151
        v_mul_f32 v152, v152, v169
        v_rndne_f32 v152, v152
        v_med3_num_f32 v152, v152, s60, 0x42fe0000
        v_cvt_i32_f32 v152, v152
        v_mul_f32 v153, v153, v169
        v_rndne_f32 v153, v153
        v_med3_num_f32 v153, v153, s60, 0x42fe0000
        v_cvt_i32_f32 v153, v153
        v_mul_f32 v154, v154, v169
        v_rndne_f32 v154, v154
        v_med3_num_f32 v154, v154, s60, 0x42fe0000
        v_cvt_i32_f32 v154, v154
        v_mul_f32 v155, v155, v169
        v_rndne_f32 v155, v155
        v_med3_num_f32 v155, v155, s60, 0x42fe0000
        v_cvt_i32_f32 v155, v155
        v_mul_f32 v156, v156, v169
        v_rndne_f32 v156, v156
        v_med3_num_f32 v156, v156, s60, 0x42fe0000
        v_cvt_i32_f32 v156, v156
        v_mul_f32 v157, v157, v169
        v_rndne_f32 v157, v157
        v_med3_num_f32 v157, v157, s60, 0x42fe0000
        v_cvt_i32_f32 v157, v157
        v_mul_f32 v158, v158, v169
        v_rndne_f32 v158, v158
        v_med3_num_f32 v158, v158, s60, 0x42fe0000
        v_cvt_i32_f32 v158, v158
        v_perm_b32 v170, v128, v127, 0x0c0c0400
        v_perm_b32 v171, v130, v129, 0x04000c0c
        v_or_b32 v172, v170, v171
        v_perm_b32 v170, v132, v131, 0x0c0c0400
        v_perm_b32 v171, v134, v133, 0x04000c0c
        v_or_b32 v173, v170, v171
        v_perm_b32 v170, v136, v135, 0x0c0c0400
        v_perm_b32 v171, v138, v137, 0x04000c0c
        v_or_b32 v174, v170, v171
        v_perm_b32 v170, v140, v139, 0x0c0c0400
        v_perm_b32 v171, v142, v141, 0x04000c0c
        v_or_b32 v175, v170, v171
        v_perm_b32 v170, v144, v143, 0x0c0c0400
        v_perm_b32 v171, v146, v145, 0x04000c0c
        v_or_b32 v176, v170, v171
        v_perm_b32 v170, v148, v147, 0x0c0c0400
        v_perm_b32 v171, v150, v149, 0x04000c0c
        v_or_b32 v177, v170, v171
        v_perm_b32 v170, v152, v151, 0x0c0c0400
        v_perm_b32 v171, v154, v153, 0x04000c0c
        v_or_b32 v178, v170, v171
        v_perm_b32 v170, v156, v155, 0x0c0c0400
        v_perm_b32 v171, v158, v157, 0x04000c0c
        v_or_b32 v179, v170, v171
        // a NaN or infinite block, and a block below 2^-100
        v_cmp_le_u32 vcc_lo, 0x7f800000, v159
        s_mov_b32 s61, vcc_lo
        v_cmp_gt_u32 vcc_lo, 0x0d800000, v159
        s_mov_b32 s62, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s63, s61, s62
        v_cndmask_b32_e64 v172, v172, 0, s63
        v_cndmask_b32_e64 v173, v173, 0, s63
        v_cndmask_b32_e64 v174, v174, 0, s63
        v_cndmask_b32_e64 v175, v175, 0, s63
        v_cndmask_b32_e64 v176, v176, 0, s63
        v_cndmask_b32_e64 v177, v177, 0, s63
        v_cndmask_b32_e64 v178, v178, 0, s63
        v_cndmask_b32_e64 v179, v179, 0, s63
        v_cndmask_b32_e64 v163, v163, 0, s62
        v_cndmask_b32_e64 v163, v163, 0x7fc00000, s61
        // into the operand layout of tile S_TILE, block ab: token n = 16 tt + row of the tile
        s_lshl_b32 s43, s57, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v117, s43, v117
        v_and_b32 v118, 15, v117
        v_lshrrev_b32 v117, 4, v117
        s_mul_i32 s23, s56, s18
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, s45
        // scale: ((tile AB + ab) 16 + row) 4 + tt, a word each
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s23, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v119, s43, v118
        v_lshl_add_u32 v119, v119, 2, v117
        v_lshlrev_b32 v119, 2, v119
        global_store_dword v119, v163, s[14:15]
        // codes: ((tile AB + ab) 32 + 16 h + row) 64 + 16 tt + 8 s, eight bytes each (h, s)
        s_lshl_b32 s43, s23, 5
        s_wait_alu 0xfffe
        v_add_nc_u32 v119, s43, v118
        v_lshlrev_b32 v119, 6, v119
        v_lshl_add_u32 v119, v117, 4, v119
        global_store_dwordx2 v119, v[172:173], s[12:13] offset:0
        global_store_dwordx2 v119, v[174:175], s[12:13] offset:1024
        global_store_dwordx2 v119, v[176:177], s[12:13] offset:8
        global_store_dwordx2 v119, v[178:179], s[12:13] offset:1032
.Lguw_end:
        s_endpgm
