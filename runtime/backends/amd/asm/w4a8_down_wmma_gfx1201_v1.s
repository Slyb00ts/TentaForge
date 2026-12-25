// =============================================================================
// File: w4a8_down_wmma_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 expert down product on the matrix unit (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations in the operand layout, each block's integer exact on v_wmma_i32_16x16x16_iu8 from an accumulator of 1.5 * 2^23, f32(f32(I) * f32(d * s)) dual-issued and added in eight canonical pieces in ascending block order, folded by the balanced tree as they end; a row's bits are the vector program's; denormals kept, nothing fused, a NaN canonical.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_down_wmma_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] slots, s[6:7] the plane's offset, s[8:9] a codes and s[10:11] a scales in the operand
        // layout, s[12:13] y, s16 R, s17 K, s18 ceil(R/128), s19 its magic, s2 ceil(R/128) passes, s3
        // its magic
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx2 s[2:3], s[0:1], 0x40
        s_wait_kmcnt 0x0
        s_mov_b32 s20, ttmp9
        s_mul_hi_u32 s21, s20, s3
        s_mul_i32 s22, s21, s2
        s_sub_u32 s22, s20, s22
        s_cmp_ge_u32 s22, s2
        s_cbranch_scc0 .Ldnw_split
        s_add_u32 s21, s21, 1
        s_sub_u32 s22, s22, s2
.Ldnw_split:
        s_mul_hi_u32 s44, s22, s19
        s_mul_i32 s45, s44, s18
        s_sub_u32 s45, s22, s45
        s_cmp_ge_u32 s45, s18
        s_cbranch_scc0 .Ldnw_split2
        s_add_u32 s44, s44, 1
        s_sub_u32 s45, s45, s18
.Ldnw_split2:
        s_lshl_b32 s23, s21, 4
        s_load_dwordx4 s[24:27], s[4:5], s23
        s_wait_kmcnt 0x0
        s_lshl_b32 s32, s44, 6
        s_cmp_ge_u32 s32, s27
        s_cbranch_scc1 .Ldnw_end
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
        s_add_u32 s24, s24, s6
        s_addc_u32 s25, s25, s7
        s_lshr_b32 s28, s17, 5
        // the wave's row tile: group 8 rb + w, none past the plane's groups
        s_lshl_b32 s43, s45, 3
        s_add_u32 s43, s43, s52
        s_add_u32 s105, s16, 15
        s_lshr_b32 s105, s105, 4
        s_cmp_ge_u32 s43, s105
        s_cbranch_scc1 .Ldnw_end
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
.Ldnw_check:
        s_cmp_ge_u32 s31, 8
        s_cbranch_scc1 .Ldnw_walked
        s_add_u32 s51, s31, 1
        s_mul_i32 s51, s51, s28
        s_lshr_b32 s51, s51, 3
        s_cmp_eq_u32 s51, s50
        s_cbranch_scc0 .Ldnw_next
        s_cmp_eq_u32 s31, 0
        s_cbranch_scc1 .Ldnw_fold0
        s_cmp_eq_u32 s31, 1
        s_cbranch_scc1 .Ldnw_fold1
        s_cmp_eq_u32 s31, 2
        s_cbranch_scc1 .Ldnw_fold2
        s_cmp_eq_u32 s31, 3
        s_cbranch_scc1 .Ldnw_fold3
        s_cmp_eq_u32 s31, 4
        s_cbranch_scc1 .Ldnw_fold4
        s_cmp_eq_u32 s31, 5
        s_cbranch_scc1 .Ldnw_fold5
        s_cmp_eq_u32 s31, 6
        s_cbranch_scc1 .Ldnw_fold6
        s_cmp_eq_u32 s31, 7
        s_cbranch_scc1 .Ldnw_fold7
.Ldnw_fold0:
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
        s_branch .Ldnw_check
.Ldnw_fold1:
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
        s_branch .Ldnw_check
.Ldnw_fold2:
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
        s_branch .Ldnw_check
.Ldnw_fold3:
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
        s_branch .Ldnw_check
.Ldnw_fold4:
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
        s_branch .Ldnw_check
.Ldnw_fold5:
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
        s_branch .Ldnw_check
.Ldnw_fold6:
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
        s_branch .Ldnw_check
.Ldnw_fold7:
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
        s_branch .Ldnw_check
        // the next block, from the bank its operands were loaded into
.Ldnw_next:
        s_cmp_ge_u32 s50, s28
        s_cbranch_scc1 .Ldnw_walked
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s54, 0
        s_cbranch_scc0 .Ldnw_block1
.Ldnw_block0:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Ldnw_ahead0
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
        s_branch .Ldnw_ready0
.Ldnw_ahead0:
        s_wait_loadcnt 0x0
.Ldnw_ready0:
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
        s_branch .Ldnw_check
.Ldnw_block1:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Ldnw_ahead1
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
        s_branch .Ldnw_ready1
.Ldnw_ahead1:
        s_wait_loadcnt 0x0
.Ldnw_ready1:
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
        s_branch .Ldnw_check
.Ldnw_walked:
        // y[pair][row] for the lane's tokens and its eight rows 16 g + 8 h + r
        s_lshl_b32 s43, s43, 4
        v_add_nc_u32 v117, s32, v3
        // a token past the slot's rows writes nothing
        v_cmp_gt_u32 s53, s27, v117
        v_add_nc_u32 v117, s26, v117
        v_mul_lo_u32 v117, v117, s16
        s_wait_alu 0xfffe
        v_lshl_add_u32 v118, v2, 3, s43
        v_cmp_u_f32 vcc_lo, v159, v159
        v_cndmask_b32_e64 v159, v159, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 0, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v159, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v160, v160
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v160, v160, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 1, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v160, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v161, v161
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v161, v161, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 2, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v161, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v162, v162
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v162, v162, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 3, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v162, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v163, v163
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v163, v163, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 4, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v163, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v164, v164
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v164, v164, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 5, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v164, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v165, v165
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v165, v165, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 6, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v165, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v166, v166
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v166, v166, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 7, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v166, s[12:13]
        s_mov_b32 exec_lo, s105
        v_add_nc_u32 v117, s32, v3
        v_add_nc_u32 v117, 16, v117
        // a token past the slot's rows writes nothing
        v_cmp_gt_u32 s53, s27, v117
        v_add_nc_u32 v117, s26, v117
        v_mul_lo_u32 v117, v117, s16
        v_lshl_add_u32 v118, v2, 3, s43
        v_cmp_u_f32 vcc_lo, v167, v167
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v167, v167, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 0, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v167, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v168, v168
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v168, v168, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 1, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v168, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v169, v169
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v169, v169, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 2, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v169, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v170, v170
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v170, v170, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 3, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v170, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v171, v171
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v171, v171, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 4, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v171, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v172, v172
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v172, v172, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 5, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v172, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v173, v173
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v173, v173, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 6, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v173, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v174, v174
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v174, v174, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 7, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v174, s[12:13]
        s_mov_b32 exec_lo, s105
        v_add_nc_u32 v117, s32, v3
        v_add_nc_u32 v117, 32, v117
        // a token past the slot's rows writes nothing
        v_cmp_gt_u32 s53, s27, v117
        v_add_nc_u32 v117, s26, v117
        v_mul_lo_u32 v117, v117, s16
        v_lshl_add_u32 v118, v2, 3, s43
        v_cmp_u_f32 vcc_lo, v175, v175
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v175, v175, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 0, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v175, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v176, v176
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v176, v176, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 1, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v176, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v177, v177
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v177, v177, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 2, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v177, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v178, v178
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v178, v178, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 3, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v178, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v179, v179
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v179, v179, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 4, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v179, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v180, v180
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v180, v180, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 5, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v180, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v181, v181
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v181, v181, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 6, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v181, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v182, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v182, v182, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 7, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v182, s[12:13]
        s_mov_b32 exec_lo, s105
        v_add_nc_u32 v117, s32, v3
        v_add_nc_u32 v117, 48, v117
        // a token past the slot's rows writes nothing
        v_cmp_gt_u32 s53, s27, v117
        v_add_nc_u32 v117, s26, v117
        v_mul_lo_u32 v117, v117, s16
        v_lshl_add_u32 v118, v2, 3, s43
        v_cmp_u_f32 vcc_lo, v183, v183
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v183, v183, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 0, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v183, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v184, v184
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v184, v184, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 1, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v184, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v185, v185
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v185, v185, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 2, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v185, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v186, v186
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v186, v186, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 3, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v186, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v187, v187
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v187, v187, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 4, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v187, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v188, v188
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v188, v188, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 5, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v188, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v189, v189
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v189, v189, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 6, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v189, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v190, v190
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v190, v190, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 7, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v190, s[12:13]
        s_mov_b32 exec_lo, s105
.Ldnw_end:
        s_endpgm
