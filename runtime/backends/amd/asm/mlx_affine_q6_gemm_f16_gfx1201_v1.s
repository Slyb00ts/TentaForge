// =============================================================================
// File: mlx_affine_q6_gemm_f16_gfx1201_v1.s
// Description: gfx1201 MLX affine 6-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q6_gemm_f16_gfx1201_v1.s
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
        s_add_u32 s29, s28, 96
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
        // the selectors that hand each lane its partner in the other half of the wave
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        v_and_b32 v224, 7, v2
        v_lshlrev_b32 v222, 4, v224
        v_add_u32 v222, s17, v222
        v_lshrrev_b32 v223, 3, v2
        v_mul_u32_u24 v223, 128, v223
        v_add_u32 v223, s19, v223
        v_mov_b32 v209, 0x64006400
        v_mov_b32 v210, 0xe400e400
        v_mov_b32 v211, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v224, v222, v3
        v_lshrrev_b32 v225, s24, v224
        v_mul_lo_u32 v212, s23, v225
        v_and_b32 v225, s27, v224
        v_mul_lo_u32 v225, s29, v225
        v_add_u32 v212, v212, v225
        v_mul_u32_u24 v225, 48, v4
        v_add_u32 v212, v212, v225
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v224, 3, v4
        v_add_u32 v224, v3, v224
        v_and_b32 v224, 15, v224
        v_add_u32 v224, v222, v224
        v_lshrrev_b32 v225, s24, v224
        v_mul_lo_u32 v213, s23, v225
        v_and_b32 v225, s27, v224
        v_mul_lo_u32 v225, s29, v225
        v_add_u32 v213, v213, v225
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v226, 4, v1
        v_lshrrev_b32 v227, 4, v223
        v_add_u32 v224, 0, v227
        v_mul_lo_u32 v214, s20, v224
        v_add_u32 v214, v214, v226
        v_add_u32 v224, 1, v227
        v_mul_lo_u32 v215, s20, v224
        v_add_u32 v215, v215, v226
        v_add_u32 v224, 2, v227
        v_mul_lo_u32 v216, s20, v224
        v_add_u32 v216, v216, v226
        v_add_u32 v224, 3, v227
        v_mul_lo_u32 v217, s20, v224
        v_add_u32 v217, v217, v226
        v_add_u32 v224, 4, v227
        v_mul_lo_u32 v218, s20, v224
        v_add_u32 v218, v218, v226
        v_add_u32 v224, 5, v227
        v_mul_lo_u32 v219, s20, v224
        v_add_u32 v219, v219, v226
        v_add_u32 v224, 6, v227
        v_mul_lo_u32 v220, s20, v224
        v_add_u32 v220, v220, v226
        v_add_u32 v224, 7, v227
        v_mul_lo_u32 v221, s20, v224
        v_add_u32 v221, v221, v226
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
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v212, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v212, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v212, s[30:31] offset:32
        global_load_dwordx2 v[20:21], v213, s[32:33]
        global_load_dwordx2 v[22:23], v213, s[34:35]
        global_load_dwordx2 v[24:25], v213, s[36:37]
        global_load_dwordx2 v[26:27], v213, s[38:39]
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:0
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v8, 0, 6
        v_bfe_u32 v65, v8, 6, 6
        v_bfe_u32 v66, v8, 12, 6
        v_bfe_u32 v67, v8, 18, 6
        v_bfe_u32 v68, v8, 24, 6
        v_alignbit_b32 v69, v9, v8, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v9, 4, 6
        v_bfe_u32 v71, v9, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, 0
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, 0
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, 0
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, 0
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, 0
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, 0
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, 0
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, 0
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], 0
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:512
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v9, 16, 6
        v_bfe_u32 v65, v9, 22, 6
        v_alignbit_b32 v66, v10, v9, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v10, 2, 6
        v_bfe_u32 v68, v10, 8, 6
        v_bfe_u32 v69, v10, 14, 6
        v_bfe_u32 v70, v10, 20, 6
        v_bfe_u32 v71, v10, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, v200
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, v201
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, v202
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, v203
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, v204
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, v205
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, v206
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, v207
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], v[128:135]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v208, v200, s40, s41
        v_add_f32 v200, v200, v208
        v_permlanex16_b32 v208, v201, s40, s41
        v_add_f32 v201, v201, v208
        v_permlanex16_b32 v208, v202, s40, s41
        v_add_f32 v202, v202, v208
        v_permlanex16_b32 v208, v203, s40, s41
        v_add_f32 v203, v203, v208
        v_permlanex16_b32 v208, v204, s40, s41
        v_add_f32 v204, v204, v208
        v_permlanex16_b32 v208, v205, s40, s41
        v_add_f32 v205, v205, v208
        v_permlanex16_b32 v208, v206, s40, s41
        v_add_f32 v206, v206, v208
        v_permlanex16_b32 v208, v207, s40, s41
        v_add_f32 v207, v207, v208
        v_fmac_f32_dpp v136, v20, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v20, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v20, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v20, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v20, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v20, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v20, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v20, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v21, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v21, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v21, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v21, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v21, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v21, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v21, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v21, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v20, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v20, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v20, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v20, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v20, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v20, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v20, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v20, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v21, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v21, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v21, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v21, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v21, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v21, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v21, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v21, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v20, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v20, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v20, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v20, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v20, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v20, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v20, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v20, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v21, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v21, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v21, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v21, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v21, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v21, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v21, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v21, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v20, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v20, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v20, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v20, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v20, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v20, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v20, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v20, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v21, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v21, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v21, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v21, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v21, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v21, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v21, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v21, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v20, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v20, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v20, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v20, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v20, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v20, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v20, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v20, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v21, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v21, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v21, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v21, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v21, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v21, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v21, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v21, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v20, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v20, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v20, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v20, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v20, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v20, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v20, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v20, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v21, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v21, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v21, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v21, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v21, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v21, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v21, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v21, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v20, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v20, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v20, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v20, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v20, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v20, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v20, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v20, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v21, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v21, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v21, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v21, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v21, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v21, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v21, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v21, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v20, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v20, v129 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v20, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v20, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v20, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v20, v133 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v20, v134 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v20, v135 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v21, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v21, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v21, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v21, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v21, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v21, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v21, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v21, v207 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:1024
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:1024
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:1024
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v11, 0, 6
        v_bfe_u32 v65, v11, 6, 6
        v_bfe_u32 v66, v11, 12, 6
        v_bfe_u32 v67, v11, 18, 6
        v_bfe_u32 v68, v11, 24, 6
        v_alignbit_b32 v69, v12, v11, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v12, 4, 6
        v_bfe_u32 v71, v12, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, 0
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, 0
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, 0
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, 0
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, 0
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, 0
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, 0
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, 0
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, v200
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, v201
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, v202
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, v203
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, v204
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, v205
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, v206
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, v207
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], v[128:135]
.Ljoin0_1:
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:1536
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:1536
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:1536
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:1536
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v12, 16, 6
        v_bfe_u32 v65, v12, 22, 6
        v_alignbit_b32 v66, v13, v12, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v13, 2, 6
        v_bfe_u32 v68, v13, 8, 6
        v_bfe_u32 v69, v13, 14, 6
        v_bfe_u32 v70, v13, 20, 6
        v_bfe_u32 v71, v13, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, v200
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, v201
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, v202
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, v203
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, v204
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, v205
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, v206
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, v207
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], v[128:135]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v208, v200, s40, s41
        v_add_f32 v200, v200, v208
        v_permlanex16_b32 v208, v201, s40, s41
        v_add_f32 v201, v201, v208
        v_permlanex16_b32 v208, v202, s40, s41
        v_add_f32 v202, v202, v208
        v_permlanex16_b32 v208, v203, s40, s41
        v_add_f32 v203, v203, v208
        v_permlanex16_b32 v208, v204, s40, s41
        v_add_f32 v204, v204, v208
        v_permlanex16_b32 v208, v205, s40, s41
        v_add_f32 v205, v205, v208
        v_permlanex16_b32 v208, v206, s40, s41
        v_add_f32 v206, v206, v208
        v_permlanex16_b32 v208, v207, s40, s41
        v_add_f32 v207, v207, v208
        v_fmac_f32_dpp v136, v22, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v22, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v22, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v22, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v22, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v22, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v22, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v22, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v23, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v23, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v23, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v23, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v23, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v23, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v23, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v23, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v22, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v22, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v22, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v22, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v22, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v22, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v22, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v22, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v23, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v23, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v23, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v23, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v23, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v23, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v23, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v23, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v22, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v22, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v22, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v22, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v22, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v22, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v22, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v22, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v23, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v23, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v23, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v23, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v23, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v23, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v23, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v23, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v22, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v22, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v22, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v22, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v22, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v22, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v22, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v22, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v23, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v23, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v23, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v23, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v23, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v23, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v23, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v23, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v22, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v22, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v22, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v22, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v22, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v22, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v22, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v22, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v23, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v23, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v23, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v23, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v23, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v23, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v23, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v23, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v22, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v22, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v22, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v22, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v22, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v22, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v22, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v22, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v23, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v23, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v23, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v23, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v23, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v23, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v23, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v23, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v22, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v22, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v22, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v22, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v22, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v22, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v22, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v22, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v23, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v23, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v23, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v23, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v23, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v23, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v23, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v23, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v22, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v22, v129 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v22, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v22, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v22, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v22, v133 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v22, v134 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v22, v135 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v23, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v23, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v23, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v23, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v23, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v23, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v23, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v23, v207 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v14, 0, 6
        v_bfe_u32 v65, v14, 6, 6
        v_bfe_u32 v66, v14, 12, 6
        v_bfe_u32 v67, v14, 18, 6
        v_bfe_u32 v68, v14, 24, 6
        v_alignbit_b32 v69, v15, v14, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v15, 4, 6
        v_bfe_u32 v71, v15, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, 0
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, 0
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, 0
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, 0
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, 0
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, 0
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, 0
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, 0
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, v200
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, v201
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, v202
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, v203
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, v204
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, v205
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, v206
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, v207
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], v[128:135]
.Ljoin0_2:
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:2560
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:2560
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v15, 16, 6
        v_bfe_u32 v65, v15, 22, 6
        v_alignbit_b32 v66, v16, v15, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v16, 2, 6
        v_bfe_u32 v68, v16, 8, 6
        v_bfe_u32 v69, v16, 14, 6
        v_bfe_u32 v70, v16, 20, 6
        v_bfe_u32 v71, v16, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, v200
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, v201
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, v202
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, v203
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, v204
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, v205
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, v206
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, v207
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], v[128:135]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v208, v200, s40, s41
        v_add_f32 v200, v200, v208
        v_permlanex16_b32 v208, v201, s40, s41
        v_add_f32 v201, v201, v208
        v_permlanex16_b32 v208, v202, s40, s41
        v_add_f32 v202, v202, v208
        v_permlanex16_b32 v208, v203, s40, s41
        v_add_f32 v203, v203, v208
        v_permlanex16_b32 v208, v204, s40, s41
        v_add_f32 v204, v204, v208
        v_permlanex16_b32 v208, v205, s40, s41
        v_add_f32 v205, v205, v208
        v_permlanex16_b32 v208, v206, s40, s41
        v_add_f32 v206, v206, v208
        v_permlanex16_b32 v208, v207, s40, s41
        v_add_f32 v207, v207, v208
        v_fmac_f32_dpp v136, v24, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v24, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v24, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v24, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v24, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v24, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v24, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v24, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v25, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v25, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v25, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v25, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v25, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v25, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v25, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v25, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v24, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v24, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v24, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v24, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v24, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v24, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v24, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v24, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v25, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v25, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v25, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v25, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v25, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v25, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v25, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v25, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v24, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v24, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v24, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v24, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v24, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v24, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v24, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v24, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v25, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v25, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v25, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v25, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v25, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v25, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v25, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v25, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v24, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v24, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v24, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v24, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v24, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v24, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v24, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v24, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v25, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v25, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v25, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v25, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v25, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v25, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v25, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v25, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v24, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v24, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v24, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v24, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v24, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v24, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v24, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v24, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v25, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v25, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v25, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v25, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v25, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v25, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v25, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v25, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v24, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v24, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v24, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v24, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v24, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v24, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v24, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v24, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v25, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v25, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v25, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v25, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v25, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v25, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v25, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v25, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v24, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v24, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v24, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v24, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v24, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v24, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v24, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v24, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v25, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v25, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v25, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v25, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v25, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v25, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v25, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v25, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v24, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v24, v129 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v24, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v24, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v24, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v24, v133 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v24, v134 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v24, v135 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v25, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v25, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v25, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v25, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v25, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v25, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v25, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v25, v207 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:3072
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:3072
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:3072
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:3072
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:3072
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v17, 0, 6
        v_bfe_u32 v65, v17, 6, 6
        v_bfe_u32 v66, v17, 12, 6
        v_bfe_u32 v67, v17, 18, 6
        v_bfe_u32 v68, v17, 24, 6
        v_alignbit_b32 v69, v18, v17, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v18, 4, 6
        v_bfe_u32 v71, v18, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, 0
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, 0
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, 0
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, 0
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, 0
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, 0
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, 0
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, 0
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, v200
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, v201
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, v202
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, v203
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, v204
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, v205
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, v206
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, v207
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], v[128:135]
.Ljoin0_3:
        global_load_dwordx4 v[28:31], v214, s[8:9] offset:3584
        global_load_dwordx4 v[32:35], v215, s[8:9] offset:3584
        global_load_dwordx4 v[36:39], v216, s[8:9] offset:3584
        global_load_dwordx4 v[40:43], v217, s[8:9] offset:3584
        global_load_dwordx4 v[44:47], v218, s[8:9] offset:3584
        global_load_dwordx4 v[48:51], v219, s[8:9] offset:3584
        global_load_dwordx4 v[52:55], v220, s[8:9] offset:3584
        global_load_dwordx4 v[56:59], v221, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v18, 16, 6
        v_bfe_u32 v65, v18, 22, 6
        v_alignbit_b32 v66, v19, v18, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v19, 2, 6
        v_bfe_u32 v68, v19, 8, 6
        v_bfe_u32 v69, v19, 14, 6
        v_bfe_u32 v70, v19, 20, 6
        v_bfe_u32 v71, v19, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v209, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v209, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v209, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v209, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v210
        v_pk_add_f16 v61, v61, v210
        v_pk_add_f16 v62, v62, v210
        v_pk_add_f16 v63, v63, v210
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v200, v28, v211, v200
        v_dot2_f32_f16 v200, v29, v211, v200
        v_dot2_f32_f16 v200, v30, v211, v200
        v_dot2_f32_f16 v200, v31, v211, v200
        v_dot2_f32_f16 v201, v32, v211, v201
        v_dot2_f32_f16 v201, v33, v211, v201
        v_dot2_f32_f16 v201, v34, v211, v201
        v_dot2_f32_f16 v201, v35, v211, v201
        v_dot2_f32_f16 v202, v36, v211, v202
        v_dot2_f32_f16 v202, v37, v211, v202
        v_dot2_f32_f16 v202, v38, v211, v202
        v_dot2_f32_f16 v202, v39, v211, v202
        v_dot2_f32_f16 v203, v40, v211, v203
        v_dot2_f32_f16 v203, v41, v211, v203
        v_dot2_f32_f16 v203, v42, v211, v203
        v_dot2_f32_f16 v203, v43, v211, v203
        v_dot2_f32_f16 v204, v44, v211, v204
        v_dot2_f32_f16 v204, v45, v211, v204
        v_dot2_f32_f16 v204, v46, v211, v204
        v_dot2_f32_f16 v204, v47, v211, v204
        v_dot2_f32_f16 v205, v48, v211, v205
        v_dot2_f32_f16 v205, v49, v211, v205
        v_dot2_f32_f16 v205, v50, v211, v205
        v_dot2_f32_f16 v205, v51, v211, v205
        v_dot2_f32_f16 v206, v52, v211, v206
        v_dot2_f32_f16 v206, v53, v211, v206
        v_dot2_f32_f16 v206, v54, v211, v206
        v_dot2_f32_f16 v206, v55, v211, v206
        v_dot2_f32_f16 v207, v56, v211, v207
        v_dot2_f32_f16 v207, v57, v211, v207
        v_dot2_f32_f16 v207, v58, v211, v207
        v_dot2_f32_f16 v207, v59, v211, v207
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[60:63], v[36:39], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[60:63], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[60:63], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[60:63], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[60:63], v[52:55], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[60:63], v[56:59], v[128:135]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v208, v200, s40, s41
        v_add_f32 v200, v200, v208
        v_permlanex16_b32 v208, v201, s40, s41
        v_add_f32 v201, v201, v208
        v_permlanex16_b32 v208, v202, s40, s41
        v_add_f32 v202, v202, v208
        v_permlanex16_b32 v208, v203, s40, s41
        v_add_f32 v203, v203, v208
        v_permlanex16_b32 v208, v204, s40, s41
        v_add_f32 v204, v204, v208
        v_permlanex16_b32 v208, v205, s40, s41
        v_add_f32 v205, v205, v208
        v_permlanex16_b32 v208, v206, s40, s41
        v_add_f32 v206, v206, v208
        v_permlanex16_b32 v208, v207, s40, s41
        v_add_f32 v207, v207, v208
        v_fmac_f32_dpp v136, v26, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v26, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v26, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v26, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v26, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v26, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v26, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v26, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v27, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v27, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v27, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v27, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v27, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v27, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v27, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v27, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v26, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v26, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v26, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v26, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v26, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v26, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v26, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v26, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v27, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v27, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v27, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v27, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v27, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v27, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v27, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v27, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v26, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v26, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v26, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v26, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v26, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v26, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v26, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v26, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v27, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v27, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v27, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v27, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v27, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v27, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v27, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v27, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v26, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v26, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v26, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v26, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v26, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v26, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v26, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v26, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v27, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v27, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v27, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v27, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v27, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v27, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v27, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v27, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v26, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v26, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v26, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v26, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v26, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v26, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v26, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v26, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v27, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v27, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v27, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v27, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v27, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v27, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v27, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v27, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v26, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v26, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v26, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v26, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v26, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v26, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v26, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v26, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v27, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v27, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v27, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v27, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v27, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v27, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v27, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v27, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v26, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v26, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v26, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v26, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v26, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v26, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v26, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v26, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v27, v206 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v27, v206 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v27, v206 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v27, v206 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v27, v206 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v27, v206 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v27, v206 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v27, v206 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v26, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v26, v129 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v26, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v26, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v26, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v26, v133 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v26, v134 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v26, v135 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v27, v207 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v27, v207 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v27, v207 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v27, v207 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v27, v207 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v27, v207 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v198, v27, v207 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v199, v27, v207 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v212, s26, v212
        v_add_u32 v213, s26, v213
        v_add_u32 v214, 4096, v214
        v_add_u32 v215, 4096, v215
        v_add_u32 v216, 4096, v216
        v_add_u32 v217, 4096, v217
        v_add_u32 v218, 4096, v218
        v_add_u32 v219, 4096, v219
        v_add_u32 v220, 4096, v220
        v_add_u32 v221, 4096, v221
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v226, 3, v4
        v_add_u32 v224, v223, v3
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[136:139], s[4:5]
        global_store_dwordx4 v224, v[140:143], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 16, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[144:147], s[4:5]
        global_store_dwordx4 v224, v[148:151], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 32, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[152:155], s[4:5]
        global_store_dwordx4 v224, v[156:159], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 48, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[160:163], s[4:5]
        global_store_dwordx4 v224, v[164:167], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 64, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[168:171], s[4:5]
        global_store_dwordx4 v224, v[172:175], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 80, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[176:179], s[4:5]
        global_store_dwordx4 v224, v[180:183], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 96, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[184:187], s[4:5]
        global_store_dwordx4 v224, v[188:191], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 112, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[192:195], s[4:5]
        global_store_dwordx4 v224, v[196:199], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
