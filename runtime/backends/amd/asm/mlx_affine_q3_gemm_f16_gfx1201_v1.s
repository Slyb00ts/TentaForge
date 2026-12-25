// =============================================================================
// File: mlx_affine_q3_gemm_f16_gfx1201_v1.s
// Description: gfx1201 MLX affine 3-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q3_gemm_f16_gfx1201_v1.s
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
        s_add_u32 s29, s28, 48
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
        v_and_b32 v218, 7, v2
        v_lshlrev_b32 v216, 4, v218
        v_add_u32 v216, s17, v216
        v_lshrrev_b32 v217, 3, v2
        v_mul_u32_u24 v217, 128, v217
        v_add_u32 v217, s19, v217
        v_mov_b32 v203, 0x64006400
        v_mov_b32 v204, 0xe400e400
        v_mov_b32 v205, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v218, v216, v3
        v_lshrrev_b32 v219, s24, v218
        v_mul_lo_u32 v206, s23, v219
        v_and_b32 v219, s27, v218
        v_mul_lo_u32 v219, s29, v219
        v_add_u32 v206, v206, v219
        v_mul_u32_u24 v219, 24, v4
        v_add_u32 v206, v206, v219
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v218, v3, v218
        v_and_b32 v218, 15, v218
        v_add_u32 v218, v216, v218
        v_lshrrev_b32 v219, s24, v218
        v_mul_lo_u32 v207, s23, v219
        v_and_b32 v219, s27, v218
        v_mul_lo_u32 v219, s29, v219
        v_add_u32 v207, v207, v219
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v220, 4, v1
        v_lshrrev_b32 v221, 4, v217
        v_add_u32 v218, 0, v221
        v_mul_lo_u32 v208, s20, v218
        v_add_u32 v208, v208, v220
        v_add_u32 v218, 1, v221
        v_mul_lo_u32 v209, s20, v218
        v_add_u32 v209, v209, v220
        v_add_u32 v218, 2, v221
        v_mul_lo_u32 v210, s20, v218
        v_add_u32 v210, v210, v220
        v_add_u32 v218, 3, v221
        v_mul_lo_u32 v211, s20, v218
        v_add_u32 v211, v211, v220
        v_add_u32 v218, 4, v221
        v_mul_lo_u32 v212, s20, v218
        v_add_u32 v212, v212, v220
        v_add_u32 v218, 5, v221
        v_mul_lo_u32 v213, s20, v218
        v_add_u32 v213, v213, v220
        v_add_u32 v218, 6, v221
        v_mul_lo_u32 v214, s20, v218
        v_add_u32 v214, v214, v220
        v_add_u32 v218, 7, v221
        v_mul_lo_u32 v215, s20, v218
        v_add_u32 v215, v215, v220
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
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v206, s[30:31] offset:0
        global_load_dwordx2 v[12:13], v206, s[30:31] offset:16
        global_load_dwordx2 v[14:15], v207, s[32:33]
        global_load_dwordx2 v[16:17], v207, s[34:35]
        global_load_dwordx2 v[18:19], v207, s[36:37]
        global_load_dwordx2 v[20:21], v207, s[38:39]
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:0
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:0
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:0
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:0
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:0
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:0
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:0
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v8, 0, 3
        v_bfe_u32 v59, v8, 3, 3
        v_bfe_u32 v60, v8, 6, 3
        v_bfe_u32 v61, v8, 9, 3
        v_bfe_u32 v62, v8, 12, 3
        v_bfe_u32 v63, v8, 15, 3
        v_bfe_u32 v64, v8, 18, 3
        v_bfe_u32 v65, v8, 21, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, 0
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, 0
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, 0
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, 0
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, 0
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, 0
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, 0
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, 0
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], 0
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:512
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:512
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:512
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:512
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:512
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:512
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:512
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v8, 24, 3
        v_bfe_u32 v59, v8, 27, 3
        v_alignbit_b32 v60, v9, v8, 30
        v_and_b32 v60, 7, v60
        v_bfe_u32 v61, v9, 1, 3
        v_bfe_u32 v62, v9, 4, 3
        v_bfe_u32 v63, v9, 7, 3
        v_bfe_u32 v64, v9, 10, 3
        v_bfe_u32 v65, v9, 13, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, v194
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, v195
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, v196
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, v197
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, v198
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, v199
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, v200
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, v201
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], v[82:89]
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], v[90:97]
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], v[122:129]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v202, v194, s40, s41
        v_add_f32 v194, v194, v202
        v_permlanex16_b32 v202, v195, s40, s41
        v_add_f32 v195, v195, v202
        v_permlanex16_b32 v202, v196, s40, s41
        v_add_f32 v196, v196, v202
        v_permlanex16_b32 v202, v197, s40, s41
        v_add_f32 v197, v197, v202
        v_permlanex16_b32 v202, v198, s40, s41
        v_add_f32 v198, v198, v202
        v_permlanex16_b32 v202, v199, s40, s41
        v_add_f32 v199, v199, v202
        v_permlanex16_b32 v202, v200, s40, s41
        v_add_f32 v200, v200, v202
        v_permlanex16_b32 v202, v201, s40, s41
        v_add_f32 v201, v201, v202
        v_fmac_f32_dpp v130, v14, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v14, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v14, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v14, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v14, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v14, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v14, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v14, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v15, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v15, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v15, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v15, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v15, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v15, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v15, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v15, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v14, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v14, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v14, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v14, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v14, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v14, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v14, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v14, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v15, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v15, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v15, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v15, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v15, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v15, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v15, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v15, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v14, v82 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v14, v83 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v14, v84 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v14, v85 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v14, v86 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v14, v87 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v14, v88 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v14, v89 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v15, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v15, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v15, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v15, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v15, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v15, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v15, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v15, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v14, v90 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v14, v91 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v14, v92 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v14, v93 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v14, v94 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v14, v95 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v14, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v14, v97 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v15, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v15, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v15, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v15, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v15, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v15, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v15, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v15, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v14, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v14, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v14, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v14, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v14, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v14, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v14, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v14, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v15, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v15, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v15, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v15, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v15, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v15, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v15, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v15, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v14, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v14, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v14, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v14, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v14, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v14, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v14, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v14, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v15, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v15, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v15, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v15, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v15, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v15, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v15, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v15, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v14, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v14, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v14, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v14, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v14, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v14, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v14, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v14, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v15, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v15, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v15, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v15, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v15, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v15, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v15, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v15, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v14, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v14, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v14, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v14, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v14, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v14, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v14, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v14, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v15, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v15, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v15, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v15, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v15, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v15, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v15, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v15, v201 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:1024
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:1024
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:1024
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:1024
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:1024
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:1024
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:1024
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:1024
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v9, 16, 3
        v_bfe_u32 v59, v9, 19, 3
        v_bfe_u32 v60, v9, 22, 3
        v_bfe_u32 v61, v9, 25, 3
        v_bfe_u32 v62, v9, 28, 3
        v_alignbit_b32 v63, v10, v9, 31
        v_and_b32 v63, 7, v63
        v_bfe_u32 v64, v10, 2, 3
        v_bfe_u32 v65, v10, 5, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, 0
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, 0
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, 0
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, 0
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, 0
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, 0
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, 0
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, 0
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, v194
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, v195
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, v196
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, v197
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, v198
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, v199
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, v200
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, v201
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], v[82:89]
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], v[90:97]
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], v[122:129]
.Ljoin0_1:
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:1536
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:1536
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:1536
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:1536
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:1536
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:1536
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:1536
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v10, 8, 3
        v_bfe_u32 v59, v10, 11, 3
        v_bfe_u32 v60, v10, 14, 3
        v_bfe_u32 v61, v10, 17, 3
        v_bfe_u32 v62, v10, 20, 3
        v_bfe_u32 v63, v10, 23, 3
        v_bfe_u32 v64, v10, 26, 3
        v_bfe_u32 v65, v10, 29, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, v194
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, v195
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, v196
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, v197
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, v198
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, v199
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, v200
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, v201
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], v[82:89]
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], v[90:97]
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], v[122:129]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v202, v194, s40, s41
        v_add_f32 v194, v194, v202
        v_permlanex16_b32 v202, v195, s40, s41
        v_add_f32 v195, v195, v202
        v_permlanex16_b32 v202, v196, s40, s41
        v_add_f32 v196, v196, v202
        v_permlanex16_b32 v202, v197, s40, s41
        v_add_f32 v197, v197, v202
        v_permlanex16_b32 v202, v198, s40, s41
        v_add_f32 v198, v198, v202
        v_permlanex16_b32 v202, v199, s40, s41
        v_add_f32 v199, v199, v202
        v_permlanex16_b32 v202, v200, s40, s41
        v_add_f32 v200, v200, v202
        v_permlanex16_b32 v202, v201, s40, s41
        v_add_f32 v201, v201, v202
        v_fmac_f32_dpp v130, v16, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v16, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v16, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v16, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v16, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v16, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v16, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v16, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v17, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v17, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v17, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v17, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v17, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v17, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v17, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v17, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v16, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v16, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v16, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v16, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v16, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v16, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v16, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v16, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v17, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v17, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v17, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v17, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v17, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v17, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v17, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v17, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v16, v82 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v16, v83 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v16, v84 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v16, v85 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v16, v86 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v16, v87 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v16, v88 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v16, v89 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v17, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v17, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v17, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v17, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v17, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v17, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v17, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v17, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v16, v90 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v16, v91 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v16, v92 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v16, v93 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v16, v94 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v16, v95 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v16, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v16, v97 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v17, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v17, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v17, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v17, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v17, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v17, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v17, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v17, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v16, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v16, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v16, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v16, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v16, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v16, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v16, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v16, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v17, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v17, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v17, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v17, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v17, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v17, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v17, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v17, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v16, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v16, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v16, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v16, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v16, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v16, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v16, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v16, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v17, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v17, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v17, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v17, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v17, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v17, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v17, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v17, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v16, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v16, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v16, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v16, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v16, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v16, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v16, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v16, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v17, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v17, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v17, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v17, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v17, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v17, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v17, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v17, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v16, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v16, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v16, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v16, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v16, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v16, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v16, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v16, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v17, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v17, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v17, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v17, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v17, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v17, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v17, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v17, v201 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:2048
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:2048
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:2048
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:2048
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:2048
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:2048
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:2048
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v11, 0, 3
        v_bfe_u32 v59, v11, 3, 3
        v_bfe_u32 v60, v11, 6, 3
        v_bfe_u32 v61, v11, 9, 3
        v_bfe_u32 v62, v11, 12, 3
        v_bfe_u32 v63, v11, 15, 3
        v_bfe_u32 v64, v11, 18, 3
        v_bfe_u32 v65, v11, 21, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, 0
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, 0
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, 0
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, 0
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, 0
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, 0
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, 0
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, 0
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, v194
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, v195
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, v196
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, v197
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, v198
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, v199
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, v200
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, v201
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], v[82:89]
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], v[90:97]
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], v[122:129]
.Ljoin0_2:
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:2560
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:2560
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:2560
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:2560
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:2560
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:2560
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:2560
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v11, 24, 3
        v_bfe_u32 v59, v11, 27, 3
        v_alignbit_b32 v60, v12, v11, 30
        v_and_b32 v60, 7, v60
        v_bfe_u32 v61, v12, 1, 3
        v_bfe_u32 v62, v12, 4, 3
        v_bfe_u32 v63, v12, 7, 3
        v_bfe_u32 v64, v12, 10, 3
        v_bfe_u32 v65, v12, 13, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, v194
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, v195
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, v196
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, v197
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, v198
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, v199
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, v200
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, v201
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], v[82:89]
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], v[90:97]
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], v[122:129]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v202, v194, s40, s41
        v_add_f32 v194, v194, v202
        v_permlanex16_b32 v202, v195, s40, s41
        v_add_f32 v195, v195, v202
        v_permlanex16_b32 v202, v196, s40, s41
        v_add_f32 v196, v196, v202
        v_permlanex16_b32 v202, v197, s40, s41
        v_add_f32 v197, v197, v202
        v_permlanex16_b32 v202, v198, s40, s41
        v_add_f32 v198, v198, v202
        v_permlanex16_b32 v202, v199, s40, s41
        v_add_f32 v199, v199, v202
        v_permlanex16_b32 v202, v200, s40, s41
        v_add_f32 v200, v200, v202
        v_permlanex16_b32 v202, v201, s40, s41
        v_add_f32 v201, v201, v202
        v_fmac_f32_dpp v130, v18, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v18, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v18, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v18, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v18, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v18, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v18, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v18, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v19, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v19, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v19, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v19, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v19, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v19, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v19, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v19, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v18, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v18, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v18, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v18, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v18, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v18, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v18, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v18, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v19, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v19, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v19, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v19, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v19, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v19, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v19, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v19, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v18, v82 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v18, v83 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v18, v84 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v18, v85 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v18, v86 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v18, v87 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v18, v88 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v18, v89 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v19, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v19, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v19, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v19, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v19, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v19, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v19, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v19, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v18, v90 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v18, v91 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v18, v92 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v18, v93 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v18, v94 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v18, v95 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v18, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v18, v97 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v19, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v19, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v19, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v19, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v19, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v19, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v19, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v19, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v18, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v18, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v18, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v18, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v18, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v18, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v18, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v18, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v19, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v19, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v19, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v19, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v19, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v19, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v19, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v19, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v18, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v18, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v18, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v18, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v18, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v18, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v18, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v18, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v19, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v19, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v19, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v19, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v19, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v19, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v19, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v19, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v18, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v18, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v18, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v18, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v18, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v18, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v18, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v18, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v19, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v19, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v19, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v19, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v19, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v19, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v19, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v19, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v18, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v18, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v18, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v18, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v18, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v18, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v18, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v18, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v19, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v19, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v19, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v19, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v19, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v19, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v19, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v19, v201 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:3072
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:3072
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:3072
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:3072
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:3072
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:3072
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:3072
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:3072
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v12, 16, 3
        v_bfe_u32 v59, v12, 19, 3
        v_bfe_u32 v60, v12, 22, 3
        v_bfe_u32 v61, v12, 25, 3
        v_bfe_u32 v62, v12, 28, 3
        v_alignbit_b32 v63, v13, v12, 31
        v_and_b32 v63, 7, v63
        v_bfe_u32 v64, v13, 2, 3
        v_bfe_u32 v65, v13, 5, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, 0
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, 0
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, 0
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, 0
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, 0
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, 0
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, 0
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, 0
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], 0
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], 0
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, v194
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, v195
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, v196
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, v197
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, v198
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, v199
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, v200
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, v201
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], v[82:89]
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], v[90:97]
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], v[122:129]
.Ljoin0_3:
        global_load_dwordx4 v[22:25], v208, s[8:9] offset:3584
        global_load_dwordx4 v[26:29], v209, s[8:9] offset:3584
        global_load_dwordx4 v[30:33], v210, s[8:9] offset:3584
        global_load_dwordx4 v[34:37], v211, s[8:9] offset:3584
        global_load_dwordx4 v[38:41], v212, s[8:9] offset:3584
        global_load_dwordx4 v[42:45], v213, s[8:9] offset:3584
        global_load_dwordx4 v[46:49], v214, s[8:9] offset:3584
        global_load_dwordx4 v[50:53], v215, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v58, v13, 8, 3
        v_bfe_u32 v59, v13, 11, 3
        v_bfe_u32 v60, v13, 14, 3
        v_bfe_u32 v61, v13, 17, 3
        v_bfe_u32 v62, v13, 20, 3
        v_bfe_u32 v63, v13, 23, 3
        v_bfe_u32 v64, v13, 26, 3
        v_bfe_u32 v65, v13, 29, 3
        v_lshl_or_b32 v54, v60, 16, v58
        v_or_b32 v54, v203, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v203, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v203, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v203, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v204
        v_pk_add_f16 v55, v55, v204
        v_pk_add_f16 v56, v56, v204
        v_pk_add_f16 v57, v57, v204
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v194, v22, v205, v194
        v_dot2_f32_f16 v194, v23, v205, v194
        v_dot2_f32_f16 v194, v24, v205, v194
        v_dot2_f32_f16 v194, v25, v205, v194
        v_dot2_f32_f16 v195, v26, v205, v195
        v_dot2_f32_f16 v195, v27, v205, v195
        v_dot2_f32_f16 v195, v28, v205, v195
        v_dot2_f32_f16 v195, v29, v205, v195
        v_dot2_f32_f16 v196, v30, v205, v196
        v_dot2_f32_f16 v196, v31, v205, v196
        v_dot2_f32_f16 v196, v32, v205, v196
        v_dot2_f32_f16 v196, v33, v205, v196
        v_dot2_f32_f16 v197, v34, v205, v197
        v_dot2_f32_f16 v197, v35, v205, v197
        v_dot2_f32_f16 v197, v36, v205, v197
        v_dot2_f32_f16 v197, v37, v205, v197
        v_dot2_f32_f16 v198, v38, v205, v198
        v_dot2_f32_f16 v198, v39, v205, v198
        v_dot2_f32_f16 v198, v40, v205, v198
        v_dot2_f32_f16 v198, v41, v205, v198
        v_dot2_f32_f16 v199, v42, v205, v199
        v_dot2_f32_f16 v199, v43, v205, v199
        v_dot2_f32_f16 v199, v44, v205, v199
        v_dot2_f32_f16 v199, v45, v205, v199
        v_dot2_f32_f16 v200, v46, v205, v200
        v_dot2_f32_f16 v200, v47, v205, v200
        v_dot2_f32_f16 v200, v48, v205, v200
        v_dot2_f32_f16 v200, v49, v205, v200
        v_dot2_f32_f16 v201, v50, v205, v201
        v_dot2_f32_f16 v201, v51, v205, v201
        v_dot2_f32_f16 v201, v52, v205, v201
        v_dot2_f32_f16 v201, v53, v205, v201
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
        v_wmma_f32_16x16x16_f16 v[82:89], v[54:57], v[30:33], v[82:89]
        v_wmma_f32_16x16x16_f16 v[90:97], v[54:57], v[34:37], v[90:97]
        v_wmma_f32_16x16x16_f16 v[98:105], v[54:57], v[38:41], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[54:57], v[42:45], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[54:57], v[46:49], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[54:57], v[50:53], v[122:129]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v202, v194, s40, s41
        v_add_f32 v194, v194, v202
        v_permlanex16_b32 v202, v195, s40, s41
        v_add_f32 v195, v195, v202
        v_permlanex16_b32 v202, v196, s40, s41
        v_add_f32 v196, v196, v202
        v_permlanex16_b32 v202, v197, s40, s41
        v_add_f32 v197, v197, v202
        v_permlanex16_b32 v202, v198, s40, s41
        v_add_f32 v198, v198, v202
        v_permlanex16_b32 v202, v199, s40, s41
        v_add_f32 v199, v199, v202
        v_permlanex16_b32 v202, v200, s40, s41
        v_add_f32 v200, v200, v202
        v_permlanex16_b32 v202, v201, s40, s41
        v_add_f32 v201, v201, v202
        v_fmac_f32_dpp v130, v20, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v20, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v20, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v20, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v20, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v20, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v20, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v20, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v21, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v21, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v21, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v21, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v21, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v21, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v21, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v21, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v20, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v20, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v20, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v20, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v20, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v20, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v20, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v20, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v21, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v21, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v21, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v21, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v21, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v21, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v21, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v21, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v20, v82 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v20, v83 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v20, v84 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v20, v85 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v20, v86 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v20, v87 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v20, v88 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v20, v89 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v21, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v21, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v21, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v21, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v21, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v21, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v21, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v21, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v20, v90 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v20, v91 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v20, v92 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v20, v93 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v20, v94 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v20, v95 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v20, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v20, v97 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v21, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v21, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v21, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v21, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v21, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v21, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v21, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v21, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v20, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v20, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v20, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v20, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v20, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v20, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v20, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v20, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v21, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v21, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v21, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v21, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v21, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v21, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v21, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v21, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v20, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v20, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v20, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v20, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v20, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v20, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v20, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v20, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v21, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v21, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v21, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v21, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v21, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v21, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v21, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v21, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v20, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v20, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v20, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v20, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v20, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v20, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v20, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v20, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v21, v200 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v21, v200 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v21, v200 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v21, v200 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v21, v200 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v21, v200 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v21, v200 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v21, v200 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v20, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v20, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v20, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v20, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v20, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v20, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v20, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v20, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v21, v201 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v21, v201 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v21, v201 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v21, v201 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v21, v201 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v21, v201 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v192, v21, v201 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v193, v21, v201 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v206, s26, v206
        v_add_u32 v207, s26, v207
        v_add_u32 v208, 4096, v208
        v_add_u32 v209, 4096, v209
        v_add_u32 v210, 4096, v210
        v_add_u32 v211, 4096, v211
        v_add_u32 v212, 4096, v212
        v_add_u32 v213, 4096, v213
        v_add_u32 v214, 4096, v214
        v_add_u32 v215, 4096, v215
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v220, 3, v4
        v_add_u32 v218, v217, v3
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[130:133], s[4:5]
        global_store_dwordx4 v218, v[134:137], s[4:5] offset:16
        v_add_u32 v218, v217, v3
        v_add_u32 v218, 16, v218
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[138:141], s[4:5]
        global_store_dwordx4 v218, v[142:145], s[4:5] offset:16
        v_add_u32 v218, v217, v3
        v_add_u32 v218, 32, v218
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[146:149], s[4:5]
        global_store_dwordx4 v218, v[150:153], s[4:5] offset:16
        v_add_u32 v218, v217, v3
        v_add_u32 v218, 48, v218
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[154:157], s[4:5]
        global_store_dwordx4 v218, v[158:161], s[4:5] offset:16
        v_add_u32 v218, v217, v3
        v_add_u32 v218, 64, v218
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[162:165], s[4:5]
        global_store_dwordx4 v218, v[166:169], s[4:5] offset:16
        v_add_u32 v218, v217, v3
        v_add_u32 v218, 80, v218
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[170:173], s[4:5]
        global_store_dwordx4 v218, v[174:177], s[4:5] offset:16
        v_add_u32 v218, v217, v3
        v_add_u32 v218, 96, v218
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[178:181], s[4:5]
        global_store_dwordx4 v218, v[182:185], s[4:5] offset:16
        v_add_u32 v218, v217, v3
        v_add_u32 v218, 112, v218
        v_mul_lo_u32 v218, s11, v218
        v_add_u32 v219, v216, v220
        v_add_u32 v218, v219, v218
        v_lshlrev_b32 v218, 2, v218
        global_store_dwordx4 v218, v[186:189], s[4:5]
        global_store_dwordx4 v218, v[190:193], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
