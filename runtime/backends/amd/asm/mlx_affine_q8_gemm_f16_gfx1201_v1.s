// =============================================================================
// File: mlx_affine_q8_gemm_f16_gfx1201_v1.s
// Description: gfx1201 MLX affine 8-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q8_gemm_f16_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] weights, s[8:9] activations, s10 steps, s11 rows,
        // s12/s13 the token groups' shift and mask, s24 the row interleave, s25 the group
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        // the row interleave just before the group's shift, so one load takes both
        s_load_dwordx2 s[24:25], s[0:1], 0x78
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 7
        // The step: a header of 32 >> group-shift bytes of pairs, then the codes. A row
        // group's steps sit together, so a row is its group's base and its place inside.
        s_lshr_b32 s28, 32, s25
        s_add_u32 s29, s28, 128
        s_mul_i32 s23, s10, s29
        s_lshl_b32 s23, s23, s24
        s_lshl_b32 s26, s29, s24
        s_lshl_b32 s27, 1, s24
        s_add_i32 s27, s27, -1
        // sub-blocks of 32 columns a group, less one: a group ends where these bits are clear
        s_lshl_b32 s42, 1, s25
        s_add_i32 s42, s42, -1
        // one tile of sixteen tokens: steps * 128 columns * 16 tokens * 2 bytes
        s_lshl_b32 s20, s10, 12
        // the codes of every step begin past its header
        s_add_u32 s30, s6, s28
        s_addc_u32 s31, s7, 0
        // the pair sub-block j reads: 8 * (j >> group-shift) into the step
        s_lshr_b32 s22, 0, s25
        s_lshl_b32 s22, s22, 3
        s_add_u32 s32, s6, s22
        s_addc_u32 s33, s7, 0
        s_lshr_b32 s22, 1, s25
        s_lshl_b32 s22, s22, 3
        s_add_u32 s34, s6, s22
        s_addc_u32 s35, s7, 0
        s_lshr_b32 s22, 2, s25
        s_lshl_b32 s22, s22, 3
        s_add_u32 s36, s6, s22
        s_addc_u32 s37, s7, 0
        s_lshr_b32 s22, 3, s25
        s_lshl_b32 s22, s22, 3
        s_add_u32 s38, s6, s22
        s_addc_u32 s39, s7, 0
        s_mov_b32 s22, 0x00ff00ff
        // the selectors that hand each lane its partner in the other half of the wave
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        v_and_b32 v228, 7, v2
        v_lshlrev_b32 v226, 4, v228
        v_add_u32 v226, s17, v226
        v_lshrrev_b32 v227, 3, v2
        v_mul_u32_u24 v227, 128, v227
        v_add_u32 v227, s19, v227
        v_mov_b32 v213, 0x64006400
        v_mov_b32 v214, 0xe400e400
        v_mov_b32 v215, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v228, v226, v3
        v_lshrrev_b32 v229, s24, v228
        v_mul_lo_u32 v216, s23, v229
        v_and_b32 v229, s27, v228
        v_mul_lo_u32 v229, s29, v229
        v_add_u32 v216, v216, v229
        v_mul_u32_u24 v229, 64, v4
        v_add_u32 v216, v216, v229
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v228, 3, v4
        v_add_u32 v228, v3, v228
        v_and_b32 v228, 15, v228
        v_add_u32 v228, v226, v228
        v_lshrrev_b32 v229, s24, v228
        v_mul_lo_u32 v217, s23, v229
        v_and_b32 v229, s27, v228
        v_mul_lo_u32 v229, s29, v229
        v_add_u32 v217, v217, v229
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v230, 4, v1
        v_lshrrev_b32 v231, 4, v227
        v_add_u32 v228, 0, v231
        v_mul_lo_u32 v218, s20, v228
        v_add_u32 v218, v218, v230
        v_add_u32 v228, 1, v231
        v_mul_lo_u32 v219, s20, v228
        v_add_u32 v219, v219, v230
        v_add_u32 v228, 2, v231
        v_mul_lo_u32 v220, s20, v228
        v_add_u32 v220, v220, v230
        v_add_u32 v228, 3, v231
        v_mul_lo_u32 v221, s20, v228
        v_add_u32 v221, v221, v230
        v_add_u32 v228, 4, v231
        v_mul_lo_u32 v222, s20, v228
        v_add_u32 v222, v222, v230
        v_add_u32 v228, 5, v231
        v_mul_lo_u32 v223, s20, v228
        v_add_u32 v223, v223, v230
        v_add_u32 v228, 6, v231
        v_mul_lo_u32 v224, s20, v228
        v_add_u32 v224, v224, v230
        v_add_u32 v228, 7, v231
        v_mul_lo_u32 v225, s20, v228
        v_add_u32 v225, v225, v230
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
        v_mov_b32 v200, 0
        v_mov_b32 v201, 0
        v_mov_b32 v202, 0
        v_mov_b32 v203, 0
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v216, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v216, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v216, s[30:31] offset:32
        global_load_dwordx4 v[20:23], v216, s[30:31] offset:48
        global_load_dwordx2 v[24:25], v217, s[32:33]
        global_load_dwordx2 v[26:27], v217, s[34:35]
        global_load_dwordx2 v[28:29], v217, s[36:37]
        global_load_dwordx2 v[30:31], v217, s[38:39]
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v8, s22, v213
        v_lshrrev_b32 v68, 8, v8
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v9, s22, v213
        v_lshrrev_b32 v69, 8, v9
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, 0
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, 0
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, 0
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, 0
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, 0
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, 0
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, 0
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, 0
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], 0
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], 0
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:512
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v10, s22, v213
        v_lshrrev_b32 v68, 8, v10
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v11, s22, v213
        v_lshrrev_b32 v69, 8, v11
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, v204
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, v205
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, v206
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, v207
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, v208
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, v209
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, v210
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, v211
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], v[132:139]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v212, v204, s40, s41
        v_add_f32 v204, v204, v212
        v_permlanex16_b32 v212, v205, s40, s41
        v_add_f32 v205, v205, v212
        v_permlanex16_b32 v212, v206, s40, s41
        v_add_f32 v206, v206, v212
        v_permlanex16_b32 v212, v207, s40, s41
        v_add_f32 v207, v207, v212
        v_permlanex16_b32 v212, v208, s40, s41
        v_add_f32 v208, v208, v212
        v_permlanex16_b32 v212, v209, s40, s41
        v_add_f32 v209, v209, v212
        v_permlanex16_b32 v212, v210, s40, s41
        v_add_f32 v210, v210, v212
        v_permlanex16_b32 v212, v211, s40, s41
        v_add_f32 v211, v211, v212
        v_fmac_f32_dpp v140, v24, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v24, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v24, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v24, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v24, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v24, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v24, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v24, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v25, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v25, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v25, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v25, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v25, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v25, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v25, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v25, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v24, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v24, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v24, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v24, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v24, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v24, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v24, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v24, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v25, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v25, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v25, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v25, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v25, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v25, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v25, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v25, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v24, v92 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v24, v93 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v24, v94 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v24, v95 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v24, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v24, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v24, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v24, v99 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v25, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v25, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v25, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v25, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v25, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v25, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v25, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v25, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v24, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v24, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v24, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v24, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v24, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v24, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v24, v106 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v24, v107 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v25, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v25, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v25, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v25, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v25, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v25, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v25, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v25, v207 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v24, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v24, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v24, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v24, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v24, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v24, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v24, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v24, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v25, v208 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v25, v208 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v25, v208 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v25, v208 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v25, v208 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v25, v208 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v25, v208 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v25, v208 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v24, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v24, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v24, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v24, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v24, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v24, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v24, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v24, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v25, v209 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v25, v209 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v25, v209 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v25, v209 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v25, v209 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v25, v209 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v25, v209 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v25, v209 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v24, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v24, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v24, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v24, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v24, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v24, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v24, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v24, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v25, v210 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v25, v210 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v25, v210 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v25, v210 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v25, v210 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v25, v210 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v25, v210 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v25, v210 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v24, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v24, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v24, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v24, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v24, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v24, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v24, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v24, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v25, v211 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v25, v211 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v25, v211 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v25, v211 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v25, v211 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v25, v211 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v25, v211 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v25, v211 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:1024
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:1024
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v12, s22, v213
        v_lshrrev_b32 v68, 8, v12
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v13, s22, v213
        v_lshrrev_b32 v69, 8, v13
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, 0
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, 0
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, 0
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, 0
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, 0
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, 0
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, 0
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, 0
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], 0
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, v204
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, v205
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, v206
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, v207
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, v208
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, v209
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, v210
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, v211
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], v[132:139]
.Ljoin0_1:
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:1536
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:1536
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:1536
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v14, s22, v213
        v_lshrrev_b32 v68, 8, v14
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v15, s22, v213
        v_lshrrev_b32 v69, 8, v15
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, v204
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, v205
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, v206
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, v207
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, v208
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, v209
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, v210
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, v211
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], v[132:139]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v212, v204, s40, s41
        v_add_f32 v204, v204, v212
        v_permlanex16_b32 v212, v205, s40, s41
        v_add_f32 v205, v205, v212
        v_permlanex16_b32 v212, v206, s40, s41
        v_add_f32 v206, v206, v212
        v_permlanex16_b32 v212, v207, s40, s41
        v_add_f32 v207, v207, v212
        v_permlanex16_b32 v212, v208, s40, s41
        v_add_f32 v208, v208, v212
        v_permlanex16_b32 v212, v209, s40, s41
        v_add_f32 v209, v209, v212
        v_permlanex16_b32 v212, v210, s40, s41
        v_add_f32 v210, v210, v212
        v_permlanex16_b32 v212, v211, s40, s41
        v_add_f32 v211, v211, v212
        v_fmac_f32_dpp v140, v26, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v26, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v26, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v26, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v26, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v26, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v26, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v26, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v27, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v27, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v27, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v27, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v27, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v27, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v27, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v27, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v26, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v26, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v26, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v26, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v26, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v26, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v26, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v26, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v27, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v27, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v27, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v27, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v27, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v27, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v27, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v27, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v26, v92 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v26, v93 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v26, v94 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v26, v95 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v26, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v26, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v26, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v26, v99 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v27, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v27, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v27, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v27, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v27, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v27, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v27, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v27, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v26, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v26, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v26, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v26, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v26, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v26, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v26, v106 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v26, v107 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v27, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v27, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v27, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v27, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v27, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v27, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v27, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v27, v207 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v26, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v26, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v26, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v26, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v26, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v26, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v26, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v26, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v27, v208 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v27, v208 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v27, v208 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v27, v208 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v27, v208 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v27, v208 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v27, v208 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v27, v208 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v26, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v26, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v26, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v26, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v26, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v26, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v26, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v26, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v27, v209 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v27, v209 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v27, v209 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v27, v209 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v27, v209 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v27, v209 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v27, v209 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v27, v209 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v26, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v26, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v26, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v26, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v26, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v26, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v26, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v26, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v27, v210 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v27, v210 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v27, v210 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v27, v210 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v27, v210 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v27, v210 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v27, v210 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v27, v210 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v26, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v26, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v26, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v26, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v26, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v26, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v26, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v26, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v27, v211 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v27, v211 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v27, v211 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v27, v211 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v27, v211 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v27, v211 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v27, v211 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v27, v211 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v16, s22, v213
        v_lshrrev_b32 v68, 8, v16
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v17, s22, v213
        v_lshrrev_b32 v69, 8, v17
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, 0
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, 0
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, 0
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, 0
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, 0
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, 0
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, 0
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, 0
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], 0
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, v204
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, v205
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, v206
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, v207
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, v208
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, v209
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, v210
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, v211
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], v[132:139]
.Ljoin0_2:
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:2560
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v18, s22, v213
        v_lshrrev_b32 v68, 8, v18
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v19, s22, v213
        v_lshrrev_b32 v69, 8, v19
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, v204
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, v205
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, v206
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, v207
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, v208
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, v209
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, v210
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, v211
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], v[132:139]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v212, v204, s40, s41
        v_add_f32 v204, v204, v212
        v_permlanex16_b32 v212, v205, s40, s41
        v_add_f32 v205, v205, v212
        v_permlanex16_b32 v212, v206, s40, s41
        v_add_f32 v206, v206, v212
        v_permlanex16_b32 v212, v207, s40, s41
        v_add_f32 v207, v207, v212
        v_permlanex16_b32 v212, v208, s40, s41
        v_add_f32 v208, v208, v212
        v_permlanex16_b32 v212, v209, s40, s41
        v_add_f32 v209, v209, v212
        v_permlanex16_b32 v212, v210, s40, s41
        v_add_f32 v210, v210, v212
        v_permlanex16_b32 v212, v211, s40, s41
        v_add_f32 v211, v211, v212
        v_fmac_f32_dpp v140, v28, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v28, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v28, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v28, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v28, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v28, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v28, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v28, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v29, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v29, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v29, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v29, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v29, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v29, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v29, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v29, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v28, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v28, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v28, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v28, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v28, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v28, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v28, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v28, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v29, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v29, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v29, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v29, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v29, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v29, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v29, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v29, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v28, v92 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v28, v93 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v28, v94 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v28, v95 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v28, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v28, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v28, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v28, v99 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v29, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v29, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v29, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v29, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v29, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v29, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v29, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v29, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v28, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v28, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v28, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v28, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v28, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v28, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v28, v106 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v28, v107 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v29, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v29, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v29, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v29, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v29, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v29, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v29, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v29, v207 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v28, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v28, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v28, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v28, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v28, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v28, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v28, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v28, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v29, v208 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v29, v208 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v29, v208 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v29, v208 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v29, v208 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v29, v208 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v29, v208 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v29, v208 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v28, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v28, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v28, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v28, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v28, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v28, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v28, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v28, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v29, v209 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v29, v209 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v29, v209 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v29, v209 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v29, v209 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v29, v209 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v29, v209 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v29, v209 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v28, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v28, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v28, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v28, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v28, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v28, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v28, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v28, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v29, v210 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v29, v210 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v29, v210 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v29, v210 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v29, v210 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v29, v210 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v29, v210 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v29, v210 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v28, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v28, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v28, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v28, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v28, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v28, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v28, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v28, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v29, v211 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v29, v211 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v29, v211 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v29, v211 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v29, v211 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v29, v211 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v29, v211 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v29, v211 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:3072
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:3072
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:3072
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:3072
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v20, s22, v213
        v_lshrrev_b32 v68, 8, v20
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v21, s22, v213
        v_lshrrev_b32 v69, 8, v21
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, 0
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, 0
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, 0
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, 0
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, 0
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, 0
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, 0
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, 0
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], 0
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, v204
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, v205
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, v206
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, v207
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, v208
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, v209
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, v210
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, v211
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], v[132:139]
.Ljoin0_3:
        global_load_dwordx4 v[32:35], v218, s[8:9] offset:3584
        global_load_dwordx4 v[36:39], v219, s[8:9] offset:3584
        global_load_dwordx4 v[40:43], v220, s[8:9] offset:3584
        global_load_dwordx4 v[44:47], v221, s[8:9] offset:3584
        global_load_dwordx4 v[48:51], v222, s[8:9] offset:3584
        global_load_dwordx4 v[52:55], v223, s[8:9] offset:3584
        global_load_dwordx4 v[56:59], v224, s[8:9] offset:3584
        global_load_dwordx4 v[60:63], v225, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v22, s22, v213
        v_lshrrev_b32 v68, 8, v22
        v_and_or_b32 v65, v68, s22, v213
        v_and_or_b32 v66, v23, s22, v213
        v_lshrrev_b32 v69, 8, v23
        v_and_or_b32 v67, v69, s22, v213
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v214
        v_pk_add_f16 v65, v65, v214
        v_pk_add_f16 v66, v66, v214
        v_pk_add_f16 v67, v67, v214
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v204, v32, v215, v204
        v_dot2_f32_f16 v204, v33, v215, v204
        v_dot2_f32_f16 v204, v34, v215, v204
        v_dot2_f32_f16 v204, v35, v215, v204
        v_dot2_f32_f16 v205, v36, v215, v205
        v_dot2_f32_f16 v205, v37, v215, v205
        v_dot2_f32_f16 v205, v38, v215, v205
        v_dot2_f32_f16 v205, v39, v215, v205
        v_dot2_f32_f16 v206, v40, v215, v206
        v_dot2_f32_f16 v206, v41, v215, v206
        v_dot2_f32_f16 v206, v42, v215, v206
        v_dot2_f32_f16 v206, v43, v215, v206
        v_dot2_f32_f16 v207, v44, v215, v207
        v_dot2_f32_f16 v207, v45, v215, v207
        v_dot2_f32_f16 v207, v46, v215, v207
        v_dot2_f32_f16 v207, v47, v215, v207
        v_dot2_f32_f16 v208, v48, v215, v208
        v_dot2_f32_f16 v208, v49, v215, v208
        v_dot2_f32_f16 v208, v50, v215, v208
        v_dot2_f32_f16 v208, v51, v215, v208
        v_dot2_f32_f16 v209, v52, v215, v209
        v_dot2_f32_f16 v209, v53, v215, v209
        v_dot2_f32_f16 v209, v54, v215, v209
        v_dot2_f32_f16 v209, v55, v215, v209
        v_dot2_f32_f16 v210, v56, v215, v210
        v_dot2_f32_f16 v210, v57, v215, v210
        v_dot2_f32_f16 v210, v58, v215, v210
        v_dot2_f32_f16 v210, v59, v215, v210
        v_dot2_f32_f16 v211, v60, v215, v211
        v_dot2_f32_f16 v211, v61, v215, v211
        v_dot2_f32_f16 v211, v62, v215, v211
        v_dot2_f32_f16 v211, v63, v215, v211
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[64:67], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[64:67], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[64:67], v[48:51], v[108:115]
        v_wmma_f32_16x16x16_f16 v[116:123], v[64:67], v[52:55], v[116:123]
        v_wmma_f32_16x16x16_f16 v[124:131], v[64:67], v[56:59], v[124:131]
        v_wmma_f32_16x16x16_f16 v[132:139], v[64:67], v[60:63], v[132:139]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v212, v204, s40, s41
        v_add_f32 v204, v204, v212
        v_permlanex16_b32 v212, v205, s40, s41
        v_add_f32 v205, v205, v212
        v_permlanex16_b32 v212, v206, s40, s41
        v_add_f32 v206, v206, v212
        v_permlanex16_b32 v212, v207, s40, s41
        v_add_f32 v207, v207, v212
        v_permlanex16_b32 v212, v208, s40, s41
        v_add_f32 v208, v208, v212
        v_permlanex16_b32 v212, v209, s40, s41
        v_add_f32 v209, v209, v212
        v_permlanex16_b32 v212, v210, s40, s41
        v_add_f32 v210, v210, v212
        v_permlanex16_b32 v212, v211, s40, s41
        v_add_f32 v211, v211, v212
        v_fmac_f32_dpp v140, v30, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v30, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v30, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v30, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v30, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v30, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v30, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v30, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v31, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v31, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v31, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v31, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v31, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v31, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v31, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v31, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v30, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v30, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v30, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v30, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v30, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v30, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v30, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v30, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v31, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v31, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v31, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v31, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v31, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v31, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v31, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v31, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v30, v92 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v30, v93 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v30, v94 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v30, v95 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v30, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v30, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v30, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v30, v99 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v31, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v31, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v31, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v31, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v31, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v31, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v31, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v31, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v30, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v30, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v30, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v30, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v30, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v30, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v30, v106 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v30, v107 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v31, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v31, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v31, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v31, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v31, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v31, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v31, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v31, v207 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v30, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v30, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v30, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v30, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v30, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v30, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v30, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v30, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v31, v208 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v31, v208 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v31, v208 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v31, v208 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v31, v208 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v31, v208 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v31, v208 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v31, v208 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v30, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v30, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v30, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v30, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v30, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v30, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v30, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v30, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v31, v209 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v31, v209 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v31, v209 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v31, v209 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v31, v209 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v31, v209 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v31, v209 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v31, v209 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v30, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v30, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v30, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v30, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v30, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v30, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v30, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v30, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v31, v210 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v31, v210 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v31, v210 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v31, v210 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v31, v210 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v31, v210 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v31, v210 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v31, v210 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v30, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v30, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v30, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v30, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v30, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v30, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v30, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v30, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v31, v211 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v31, v211 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v31, v211 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v31, v211 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v200, v31, v211 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v201, v31, v211 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v202, v31, v211 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v203, v31, v211 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v216, s26, v216
        v_add_u32 v217, s26, v217
        v_add_u32 v218, 4096, v218
        v_add_u32 v219, 4096, v219
        v_add_u32 v220, 4096, v220
        v_add_u32 v221, 4096, v221
        v_add_u32 v222, 4096, v222
        v_add_u32 v223, 4096, v223
        v_add_u32 v224, 4096, v224
        v_add_u32 v225, 4096, v225
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v230, 3, v4
        v_add_u32 v228, v227, v3
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[140:143], s[4:5]
        global_store_dwordx4 v228, v[144:147], s[4:5] offset:16
        v_add_u32 v228, v227, v3
        v_add_u32 v228, 16, v228
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[148:151], s[4:5]
        global_store_dwordx4 v228, v[152:155], s[4:5] offset:16
        v_add_u32 v228, v227, v3
        v_add_u32 v228, 32, v228
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[156:159], s[4:5]
        global_store_dwordx4 v228, v[160:163], s[4:5] offset:16
        v_add_u32 v228, v227, v3
        v_add_u32 v228, 48, v228
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[164:167], s[4:5]
        global_store_dwordx4 v228, v[168:171], s[4:5] offset:16
        v_add_u32 v228, v227, v3
        v_add_u32 v228, 64, v228
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[172:175], s[4:5]
        global_store_dwordx4 v228, v[176:179], s[4:5] offset:16
        v_add_u32 v228, v227, v3
        v_add_u32 v228, 80, v228
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[180:183], s[4:5]
        global_store_dwordx4 v228, v[184:187], s[4:5] offset:16
        v_add_u32 v228, v227, v3
        v_add_u32 v228, 96, v228
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[188:191], s[4:5]
        global_store_dwordx4 v228, v[192:195], s[4:5] offset:16
        v_add_u32 v228, v227, v3
        v_add_u32 v228, 112, v228
        v_mul_lo_u32 v228, s11, v228
        v_add_u32 v229, v226, v230
        v_add_u32 v228, v229, v228
        v_lshlrev_b32 v228, 2, v228
        global_store_dwordx4 v228, v[196:199], s[4:5]
        global_store_dwordx4 v228, v[200:203], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
