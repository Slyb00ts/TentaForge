// =============================================================================
// File: mlx_affine_q5_gemm_f16_gfx1201_v1.s
// Description: gfx1201 MLX affine 5-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q5_gemm_f16_gfx1201_v1.s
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
        s_add_u32 s29, s28, 80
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
        v_and_b32 v222, 7, v2
        v_lshlrev_b32 v220, 4, v222
        v_add_u32 v220, s17, v220
        v_lshrrev_b32 v221, 3, v2
        v_mul_u32_u24 v221, 128, v221
        v_add_u32 v221, s19, v221
        v_mov_b32 v207, 0x64006400
        v_mov_b32 v208, 0xe400e400
        v_mov_b32 v209, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v222, v220, v3
        v_lshrrev_b32 v223, s24, v222
        v_mul_lo_u32 v210, s23, v223
        v_and_b32 v223, s27, v222
        v_mul_lo_u32 v223, s29, v223
        v_add_u32 v210, v210, v223
        v_mul_u32_u24 v223, 40, v4
        v_add_u32 v210, v210, v223
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v222, 3, v4
        v_add_u32 v222, v3, v222
        v_and_b32 v222, 15, v222
        v_add_u32 v222, v220, v222
        v_lshrrev_b32 v223, s24, v222
        v_mul_lo_u32 v211, s23, v223
        v_and_b32 v223, s27, v222
        v_mul_lo_u32 v223, s29, v223
        v_add_u32 v211, v211, v223
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v224, 4, v1
        v_lshrrev_b32 v225, 4, v221
        v_add_u32 v222, 0, v225
        v_mul_lo_u32 v212, s20, v222
        v_add_u32 v212, v212, v224
        v_add_u32 v222, 1, v225
        v_mul_lo_u32 v213, s20, v222
        v_add_u32 v213, v213, v224
        v_add_u32 v222, 2, v225
        v_mul_lo_u32 v214, s20, v222
        v_add_u32 v214, v214, v224
        v_add_u32 v222, 3, v225
        v_mul_lo_u32 v215, s20, v222
        v_add_u32 v215, v215, v224
        v_add_u32 v222, 4, v225
        v_mul_lo_u32 v216, s20, v222
        v_add_u32 v216, v216, v224
        v_add_u32 v222, 5, v225
        v_mul_lo_u32 v217, s20, v222
        v_add_u32 v217, v217, v224
        v_add_u32 v222, 6, v225
        v_mul_lo_u32 v218, s20, v222
        v_add_u32 v218, v218, v224
        v_add_u32 v222, 7, v225
        v_mul_lo_u32 v219, s20, v222
        v_add_u32 v219, v219, v224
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
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v210, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v210, s[30:31] offset:16
        global_load_dwordx2 v[16:17], v210, s[30:31] offset:32
        global_load_dwordx2 v[18:19], v211, s[32:33]
        global_load_dwordx2 v[20:21], v211, s[34:35]
        global_load_dwordx2 v[22:23], v211, s[36:37]
        global_load_dwordx2 v[24:25], v211, s[38:39]
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:0
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:0
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:0
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:0
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:0
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:0
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:0
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v8, 0, 5
        v_bfe_u32 v63, v8, 5, 5
        v_bfe_u32 v64, v8, 10, 5
        v_bfe_u32 v65, v8, 15, 5
        v_bfe_u32 v66, v8, 20, 5
        v_bfe_u32 v67, v8, 25, 5
        v_alignbit_b32 v68, v9, v8, 30
        v_and_b32 v68, 31, v68
        v_bfe_u32 v69, v9, 3, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, 0
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, 0
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, 0
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, 0
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, 0
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, 0
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, 0
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, 0
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], 0
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], 0
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:512
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:512
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:512
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:512
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:512
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:512
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:512
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v9, 8, 5
        v_bfe_u32 v63, v9, 13, 5
        v_bfe_u32 v64, v9, 18, 5
        v_bfe_u32 v65, v9, 23, 5
        v_alignbit_b32 v66, v10, v9, 28
        v_and_b32 v66, 31, v66
        v_bfe_u32 v67, v10, 1, 5
        v_bfe_u32 v68, v10, 6, 5
        v_bfe_u32 v69, v10, 11, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, v198
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, v199
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, v200
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, v201
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, v202
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, v203
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, v204
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, v205
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], v[86:93]
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], v[94:101]
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], v[102:109]
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], v[110:117]
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], v[118:125]
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], v[126:133]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v206, v198, s40, s41
        v_add_f32 v198, v198, v206
        v_permlanex16_b32 v206, v199, s40, s41
        v_add_f32 v199, v199, v206
        v_permlanex16_b32 v206, v200, s40, s41
        v_add_f32 v200, v200, v206
        v_permlanex16_b32 v206, v201, s40, s41
        v_add_f32 v201, v201, v206
        v_permlanex16_b32 v206, v202, s40, s41
        v_add_f32 v202, v202, v206
        v_permlanex16_b32 v206, v203, s40, s41
        v_add_f32 v203, v203, v206
        v_permlanex16_b32 v206, v204, s40, s41
        v_add_f32 v204, v204, v206
        v_permlanex16_b32 v206, v205, s40, s41
        v_add_f32 v205, v205, v206
        v_fmac_f32_dpp v134, v18, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v18, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v18, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v18, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v18, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v18, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v18, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v18, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v19, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v19, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v19, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v19, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v19, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v19, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v19, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v19, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v18, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v18, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v18, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v18, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v18, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v18, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v18, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v18, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v19, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v19, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v19, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v19, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v19, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v19, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v19, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v19, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v18, v86 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v18, v87 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v18, v88 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v18, v89 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v18, v90 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v18, v91 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v18, v92 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v18, v93 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v19, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v19, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v19, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v19, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v19, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v19, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v19, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v19, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v18, v94 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v18, v95 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v18, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v18, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v18, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v18, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v18, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v18, v101 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v19, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v19, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v19, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v19, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v19, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v19, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v19, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v19, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v18, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v18, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v18, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v18, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v18, v106 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v18, v107 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v18, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v18, v109 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v19, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v19, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v19, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v19, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v19, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v19, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v19, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v19, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v18, v110 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v18, v111 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v18, v112 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v18, v113 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v18, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v18, v115 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v18, v116 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v18, v117 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v19, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v19, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v19, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v19, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v19, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v19, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v19, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v19, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v18, v118 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v18, v119 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v18, v120 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v18, v121 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v18, v122 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v18, v123 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v18, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v18, v125 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v19, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v19, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v19, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v19, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v19, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v19, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v19, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v19, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v18, v126 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v18, v127 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v18, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v18, v129 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v18, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v18, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v18, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v18, v133 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v19, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v19, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v19, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v19, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v19, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v19, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v19, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v19, v205 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:1024
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:1024
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:1024
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:1024
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:1024
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:1024
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:1024
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:1024
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v10, 16, 5
        v_bfe_u32 v63, v10, 21, 5
        v_bfe_u32 v64, v10, 26, 5
        v_alignbit_b32 v65, v11, v10, 31
        v_and_b32 v65, 31, v65
        v_bfe_u32 v66, v11, 4, 5
        v_bfe_u32 v67, v11, 9, 5
        v_bfe_u32 v68, v11, 14, 5
        v_bfe_u32 v69, v11, 19, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, 0
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, 0
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, 0
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, 0
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, 0
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, 0
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, 0
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, 0
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], 0
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, v198
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, v199
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, v200
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, v201
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, v202
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, v203
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, v204
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, v205
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], v[86:93]
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], v[94:101]
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], v[102:109]
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], v[110:117]
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], v[118:125]
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], v[126:133]
.Ljoin0_1:
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:1536
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:1536
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:1536
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:1536
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:1536
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:1536
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:1536
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v11, 24, 5
        v_alignbit_b32 v63, v12, v11, 29
        v_and_b32 v63, 31, v63
        v_bfe_u32 v64, v12, 2, 5
        v_bfe_u32 v65, v12, 7, 5
        v_bfe_u32 v66, v12, 12, 5
        v_bfe_u32 v67, v12, 17, 5
        v_bfe_u32 v68, v12, 22, 5
        v_bfe_u32 v69, v12, 27, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, v198
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, v199
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, v200
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, v201
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, v202
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, v203
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, v204
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, v205
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], v[86:93]
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], v[94:101]
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], v[102:109]
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], v[110:117]
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], v[118:125]
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], v[126:133]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v206, v198, s40, s41
        v_add_f32 v198, v198, v206
        v_permlanex16_b32 v206, v199, s40, s41
        v_add_f32 v199, v199, v206
        v_permlanex16_b32 v206, v200, s40, s41
        v_add_f32 v200, v200, v206
        v_permlanex16_b32 v206, v201, s40, s41
        v_add_f32 v201, v201, v206
        v_permlanex16_b32 v206, v202, s40, s41
        v_add_f32 v202, v202, v206
        v_permlanex16_b32 v206, v203, s40, s41
        v_add_f32 v203, v203, v206
        v_permlanex16_b32 v206, v204, s40, s41
        v_add_f32 v204, v204, v206
        v_permlanex16_b32 v206, v205, s40, s41
        v_add_f32 v205, v205, v206
        v_fmac_f32_dpp v134, v20, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v20, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v20, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v20, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v20, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v20, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v20, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v20, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v21, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v21, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v21, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v21, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v21, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v21, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v21, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v21, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v20, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v20, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v20, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v20, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v20, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v20, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v20, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v20, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v21, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v21, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v21, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v21, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v21, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v21, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v21, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v21, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v20, v86 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v20, v87 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v20, v88 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v20, v89 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v20, v90 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v20, v91 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v20, v92 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v20, v93 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v21, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v21, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v21, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v21, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v21, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v21, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v21, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v21, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v20, v94 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v20, v95 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v20, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v20, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v20, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v20, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v20, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v20, v101 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v21, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v21, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v21, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v21, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v21, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v21, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v21, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v21, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v20, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v20, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v20, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v20, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v20, v106 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v20, v107 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v20, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v20, v109 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v21, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v21, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v21, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v21, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v21, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v21, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v21, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v21, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v20, v110 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v20, v111 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v20, v112 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v20, v113 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v20, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v20, v115 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v20, v116 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v20, v117 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v21, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v21, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v21, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v21, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v21, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v21, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v21, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v21, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v20, v118 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v20, v119 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v20, v120 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v20, v121 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v20, v122 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v20, v123 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v20, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v20, v125 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v21, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v21, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v21, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v21, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v21, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v21, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v21, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v21, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v20, v126 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v20, v127 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v20, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v20, v129 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v20, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v20, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v20, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v20, v133 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v21, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v21, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v21, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v21, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v21, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v21, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v21, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v21, v205 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:2048
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:2048
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:2048
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:2048
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:2048
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:2048
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:2048
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v13, 0, 5
        v_bfe_u32 v63, v13, 5, 5
        v_bfe_u32 v64, v13, 10, 5
        v_bfe_u32 v65, v13, 15, 5
        v_bfe_u32 v66, v13, 20, 5
        v_bfe_u32 v67, v13, 25, 5
        v_alignbit_b32 v68, v14, v13, 30
        v_and_b32 v68, 31, v68
        v_bfe_u32 v69, v14, 3, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, 0
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, 0
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, 0
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, 0
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, 0
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, 0
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, 0
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, 0
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], 0
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, v198
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, v199
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, v200
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, v201
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, v202
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, v203
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, v204
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, v205
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], v[86:93]
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], v[94:101]
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], v[102:109]
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], v[110:117]
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], v[118:125]
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], v[126:133]
.Ljoin0_2:
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:2560
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:2560
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:2560
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:2560
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:2560
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:2560
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:2560
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v14, 8, 5
        v_bfe_u32 v63, v14, 13, 5
        v_bfe_u32 v64, v14, 18, 5
        v_bfe_u32 v65, v14, 23, 5
        v_alignbit_b32 v66, v15, v14, 28
        v_and_b32 v66, 31, v66
        v_bfe_u32 v67, v15, 1, 5
        v_bfe_u32 v68, v15, 6, 5
        v_bfe_u32 v69, v15, 11, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, v198
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, v199
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, v200
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, v201
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, v202
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, v203
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, v204
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, v205
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], v[86:93]
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], v[94:101]
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], v[102:109]
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], v[110:117]
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], v[118:125]
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], v[126:133]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v206, v198, s40, s41
        v_add_f32 v198, v198, v206
        v_permlanex16_b32 v206, v199, s40, s41
        v_add_f32 v199, v199, v206
        v_permlanex16_b32 v206, v200, s40, s41
        v_add_f32 v200, v200, v206
        v_permlanex16_b32 v206, v201, s40, s41
        v_add_f32 v201, v201, v206
        v_permlanex16_b32 v206, v202, s40, s41
        v_add_f32 v202, v202, v206
        v_permlanex16_b32 v206, v203, s40, s41
        v_add_f32 v203, v203, v206
        v_permlanex16_b32 v206, v204, s40, s41
        v_add_f32 v204, v204, v206
        v_permlanex16_b32 v206, v205, s40, s41
        v_add_f32 v205, v205, v206
        v_fmac_f32_dpp v134, v22, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v22, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v22, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v22, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v22, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v22, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v22, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v22, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v23, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v23, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v23, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v23, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v23, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v23, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v23, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v23, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v22, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v22, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v22, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v22, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v22, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v22, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v22, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v22, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v23, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v23, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v23, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v23, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v23, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v23, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v23, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v23, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v22, v86 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v22, v87 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v22, v88 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v22, v89 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v22, v90 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v22, v91 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v22, v92 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v22, v93 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v23, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v23, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v23, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v23, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v23, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v23, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v23, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v23, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v22, v94 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v22, v95 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v22, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v22, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v22, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v22, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v22, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v22, v101 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v23, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v23, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v23, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v23, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v23, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v23, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v23, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v23, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v22, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v22, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v22, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v22, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v22, v106 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v22, v107 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v22, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v22, v109 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v23, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v23, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v23, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v23, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v23, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v23, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v23, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v23, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v22, v110 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v22, v111 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v22, v112 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v22, v113 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v22, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v22, v115 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v22, v116 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v22, v117 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v23, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v23, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v23, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v23, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v23, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v23, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v23, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v23, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v22, v118 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v22, v119 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v22, v120 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v22, v121 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v22, v122 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v22, v123 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v22, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v22, v125 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v23, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v23, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v23, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v23, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v23, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v23, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v23, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v23, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v22, v126 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v22, v127 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v22, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v22, v129 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v22, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v22, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v22, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v22, v133 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v23, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v23, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v23, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v23, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v23, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v23, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v23, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v23, v205 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:3072
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:3072
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:3072
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:3072
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:3072
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:3072
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:3072
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:3072
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v15, 16, 5
        v_bfe_u32 v63, v15, 21, 5
        v_bfe_u32 v64, v15, 26, 5
        v_alignbit_b32 v65, v16, v15, 31
        v_and_b32 v65, 31, v65
        v_bfe_u32 v66, v16, 4, 5
        v_bfe_u32 v67, v16, 9, 5
        v_bfe_u32 v68, v16, 14, 5
        v_bfe_u32 v69, v16, 19, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, 0
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, 0
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, 0
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, 0
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, 0
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, 0
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, 0
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, 0
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], 0
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, v198
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, v199
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, v200
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, v201
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, v202
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, v203
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, v204
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, v205
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], v[86:93]
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], v[94:101]
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], v[102:109]
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], v[110:117]
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], v[118:125]
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], v[126:133]
.Ljoin0_3:
        global_load_dwordx4 v[26:29], v212, s[8:9] offset:3584
        global_load_dwordx4 v[30:33], v213, s[8:9] offset:3584
        global_load_dwordx4 v[34:37], v214, s[8:9] offset:3584
        global_load_dwordx4 v[38:41], v215, s[8:9] offset:3584
        global_load_dwordx4 v[42:45], v216, s[8:9] offset:3584
        global_load_dwordx4 v[46:49], v217, s[8:9] offset:3584
        global_load_dwordx4 v[50:53], v218, s[8:9] offset:3584
        global_load_dwordx4 v[54:57], v219, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v16, 24, 5
        v_alignbit_b32 v63, v17, v16, 29
        v_and_b32 v63, 31, v63
        v_bfe_u32 v64, v17, 2, 5
        v_bfe_u32 v65, v17, 7, 5
        v_bfe_u32 v66, v17, 12, 5
        v_bfe_u32 v67, v17, 17, 5
        v_bfe_u32 v68, v17, 22, 5
        v_bfe_u32 v69, v17, 27, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v207, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v207, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v207, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v207, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v208
        v_pk_add_f16 v59, v59, v208
        v_pk_add_f16 v60, v60, v208
        v_pk_add_f16 v61, v61, v208
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v198, v26, v209, v198
        v_dot2_f32_f16 v198, v27, v209, v198
        v_dot2_f32_f16 v198, v28, v209, v198
        v_dot2_f32_f16 v198, v29, v209, v198
        v_dot2_f32_f16 v199, v30, v209, v199
        v_dot2_f32_f16 v199, v31, v209, v199
        v_dot2_f32_f16 v199, v32, v209, v199
        v_dot2_f32_f16 v199, v33, v209, v199
        v_dot2_f32_f16 v200, v34, v209, v200
        v_dot2_f32_f16 v200, v35, v209, v200
        v_dot2_f32_f16 v200, v36, v209, v200
        v_dot2_f32_f16 v200, v37, v209, v200
        v_dot2_f32_f16 v201, v38, v209, v201
        v_dot2_f32_f16 v201, v39, v209, v201
        v_dot2_f32_f16 v201, v40, v209, v201
        v_dot2_f32_f16 v201, v41, v209, v201
        v_dot2_f32_f16 v202, v42, v209, v202
        v_dot2_f32_f16 v202, v43, v209, v202
        v_dot2_f32_f16 v202, v44, v209, v202
        v_dot2_f32_f16 v202, v45, v209, v202
        v_dot2_f32_f16 v203, v46, v209, v203
        v_dot2_f32_f16 v203, v47, v209, v203
        v_dot2_f32_f16 v203, v48, v209, v203
        v_dot2_f32_f16 v203, v49, v209, v203
        v_dot2_f32_f16 v204, v50, v209, v204
        v_dot2_f32_f16 v204, v51, v209, v204
        v_dot2_f32_f16 v204, v52, v209, v204
        v_dot2_f32_f16 v204, v53, v209, v204
        v_dot2_f32_f16 v205, v54, v209, v205
        v_dot2_f32_f16 v205, v55, v209, v205
        v_dot2_f32_f16 v205, v56, v209, v205
        v_dot2_f32_f16 v205, v57, v209, v205
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
        v_wmma_f32_16x16x16_f16 v[86:93], v[58:61], v[34:37], v[86:93]
        v_wmma_f32_16x16x16_f16 v[94:101], v[58:61], v[38:41], v[94:101]
        v_wmma_f32_16x16x16_f16 v[102:109], v[58:61], v[42:45], v[102:109]
        v_wmma_f32_16x16x16_f16 v[110:117], v[58:61], v[46:49], v[110:117]
        v_wmma_f32_16x16x16_f16 v[118:125], v[58:61], v[50:53], v[118:125]
        v_wmma_f32_16x16x16_f16 v[126:133], v[58:61], v[54:57], v[126:133]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v206, v198, s40, s41
        v_add_f32 v198, v198, v206
        v_permlanex16_b32 v206, v199, s40, s41
        v_add_f32 v199, v199, v206
        v_permlanex16_b32 v206, v200, s40, s41
        v_add_f32 v200, v200, v206
        v_permlanex16_b32 v206, v201, s40, s41
        v_add_f32 v201, v201, v206
        v_permlanex16_b32 v206, v202, s40, s41
        v_add_f32 v202, v202, v206
        v_permlanex16_b32 v206, v203, s40, s41
        v_add_f32 v203, v203, v206
        v_permlanex16_b32 v206, v204, s40, s41
        v_add_f32 v204, v204, v206
        v_permlanex16_b32 v206, v205, s40, s41
        v_add_f32 v205, v205, v206
        v_fmac_f32_dpp v134, v24, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v24, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v24, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v24, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v24, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v24, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v24, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v24, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v25, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v25, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v25, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v25, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v25, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v25, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v25, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v25, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v24, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v24, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v24, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v24, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v24, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v24, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v24, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v24, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v25, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v25, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v25, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v25, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v25, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v25, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v25, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v25, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v24, v86 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v24, v87 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v24, v88 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v24, v89 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v24, v90 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v24, v91 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v24, v92 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v24, v93 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v25, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v25, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v25, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v25, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v25, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v25, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v25, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v25, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v24, v94 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v24, v95 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v24, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v24, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v24, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v24, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v24, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v24, v101 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v25, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v25, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v25, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v25, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v25, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v25, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v25, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v25, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v24, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v24, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v24, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v24, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v24, v106 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v24, v107 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v24, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v24, v109 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v25, v202 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v25, v202 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v25, v202 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v25, v202 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v25, v202 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v25, v202 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v25, v202 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v25, v202 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v24, v110 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v24, v111 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v24, v112 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v24, v113 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v24, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v24, v115 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v24, v116 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v24, v117 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v25, v203 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v25, v203 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v25, v203 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v25, v203 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v25, v203 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v25, v203 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v25, v203 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v25, v203 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v24, v118 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v24, v119 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v24, v120 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v24, v121 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v24, v122 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v24, v123 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v24, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v24, v125 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v25, v204 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v25, v204 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v25, v204 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v25, v204 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v25, v204 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v25, v204 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v25, v204 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v25, v204 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v24, v126 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v24, v127 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v24, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v24, v129 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v24, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v24, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v24, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v24, v133 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v25, v205 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v25, v205 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v25, v205 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v25, v205 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v194, v25, v205 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v195, v25, v205 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v196, v25, v205 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v197, v25, v205 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v210, s26, v210
        v_add_u32 v211, s26, v211
        v_add_u32 v212, 4096, v212
        v_add_u32 v213, 4096, v213
        v_add_u32 v214, 4096, v214
        v_add_u32 v215, 4096, v215
        v_add_u32 v216, 4096, v216
        v_add_u32 v217, 4096, v217
        v_add_u32 v218, 4096, v218
        v_add_u32 v219, 4096, v219
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v224, 3, v4
        v_add_u32 v222, v221, v3
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[134:137], s[4:5]
        global_store_dwordx4 v222, v[138:141], s[4:5] offset:16
        v_add_u32 v222, v221, v3
        v_add_u32 v222, 16, v222
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[142:145], s[4:5]
        global_store_dwordx4 v222, v[146:149], s[4:5] offset:16
        v_add_u32 v222, v221, v3
        v_add_u32 v222, 32, v222
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[150:153], s[4:5]
        global_store_dwordx4 v222, v[154:157], s[4:5] offset:16
        v_add_u32 v222, v221, v3
        v_add_u32 v222, 48, v222
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[158:161], s[4:5]
        global_store_dwordx4 v222, v[162:165], s[4:5] offset:16
        v_add_u32 v222, v221, v3
        v_add_u32 v222, 64, v222
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[166:169], s[4:5]
        global_store_dwordx4 v222, v[170:173], s[4:5] offset:16
        v_add_u32 v222, v221, v3
        v_add_u32 v222, 80, v222
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[174:177], s[4:5]
        global_store_dwordx4 v222, v[178:181], s[4:5] offset:16
        v_add_u32 v222, v221, v3
        v_add_u32 v222, 96, v222
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[182:185], s[4:5]
        global_store_dwordx4 v222, v[186:189], s[4:5] offset:16
        v_add_u32 v222, v221, v3
        v_add_u32 v222, 112, v222
        v_mul_lo_u32 v222, s11, v222
        v_add_u32 v223, v220, v224
        v_add_u32 v222, v223, v222
        v_lshlrev_b32 v222, 2, v222
        global_store_dwordx4 v222, v[190:193], s[4:5]
        global_store_dwordx4 v222, v[194:197], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
