// =============================================================================
// File: mlx_affine_q2_gemm_f16_gfx1201_v1.s
// Description: gfx1201 MLX affine 2-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q2_gemm_f16_gfx1201_v1.s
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
        s_add_u32 s29, s28, 32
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
        s_mov_b32 s22, 0x00030003
        // the selectors that hand each lane its partner in the other half of the wave
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        v_and_b32 v216, 7, v2
        v_lshlrev_b32 v214, 4, v216
        v_add_u32 v214, s17, v214
        v_lshrrev_b32 v215, 3, v2
        v_mul_u32_u24 v215, 128, v215
        v_add_u32 v215, s19, v215
        v_mov_b32 v201, 0x64006400
        v_mov_b32 v202, 0xe400e400
        v_mov_b32 v203, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v216, v214, v3
        v_lshrrev_b32 v217, s24, v216
        v_mul_lo_u32 v204, s23, v217
        v_and_b32 v217, s27, v216
        v_mul_lo_u32 v217, s29, v217
        v_add_u32 v204, v204, v217
        v_mul_u32_u24 v217, 16, v4
        v_add_u32 v204, v204, v217
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v216, 3, v4
        v_add_u32 v216, v3, v216
        v_and_b32 v216, 15, v216
        v_add_u32 v216, v214, v216
        v_lshrrev_b32 v217, s24, v216
        v_mul_lo_u32 v205, s23, v217
        v_and_b32 v217, s27, v216
        v_mul_lo_u32 v217, s29, v217
        v_add_u32 v205, v205, v217
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v218, 4, v1
        v_lshrrev_b32 v219, 4, v215
        v_add_u32 v216, 0, v219
        v_mul_lo_u32 v206, s20, v216
        v_add_u32 v206, v206, v218
        v_add_u32 v216, 1, v219
        v_mul_lo_u32 v207, s20, v216
        v_add_u32 v207, v207, v218
        v_add_u32 v216, 2, v219
        v_mul_lo_u32 v208, s20, v216
        v_add_u32 v208, v208, v218
        v_add_u32 v216, 3, v219
        v_mul_lo_u32 v209, s20, v216
        v_add_u32 v209, v209, v218
        v_add_u32 v216, 4, v219
        v_mul_lo_u32 v210, s20, v216
        v_add_u32 v210, v210, v218
        v_add_u32 v216, 5, v219
        v_mul_lo_u32 v211, s20, v216
        v_add_u32 v211, v211, v218
        v_add_u32 v216, 6, v219
        v_mul_lo_u32 v212, s20, v216
        v_add_u32 v212, v212, v218
        v_add_u32 v216, 7, v219
        v_mul_lo_u32 v213, s20, v216
        v_add_u32 v213, v213, v218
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
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v204, s[30:31] offset:0
        global_load_dwordx2 v[12:13], v205, s[32:33]
        global_load_dwordx2 v[14:15], v205, s[34:35]
        global_load_dwordx2 v[16:17], v205, s[36:37]
        global_load_dwordx2 v[18:19], v205, s[38:39]
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v8
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, 0
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, 0
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, 0
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, 0
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, 0
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, 0
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, 0
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, 0
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], 0
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:512
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:512
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:512
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:512
        s_wait_loadcnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v8
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, v192
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, v193
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, v194
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, v195
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, v196
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, v197
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, v198
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, v199
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], v[120:127]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v200, v192, s40, s41
        v_add_f32 v192, v192, v200
        v_permlanex16_b32 v200, v193, s40, s41
        v_add_f32 v193, v193, v200
        v_permlanex16_b32 v200, v194, s40, s41
        v_add_f32 v194, v194, v200
        v_permlanex16_b32 v200, v195, s40, s41
        v_add_f32 v195, v195, v200
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_fmac_f32_dpp v128, v12, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v12, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v12, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v12, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v12, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v12, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v12, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v12, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v13, v192 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v13, v192 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v13, v192 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v13, v192 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v13, v192 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v13, v192 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v13, v192 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v13, v192 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v12, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v12, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v12, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v12, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v12, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v12, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v12, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v12, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v13, v193 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v13, v193 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v13, v193 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v13, v193 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v13, v193 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v13, v193 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v13, v193 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v13, v193 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v12, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v12, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v12, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v12, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v12, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v12, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v12, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v12, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v13, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v13, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v13, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v13, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v13, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v13, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v13, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v13, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v12, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v12, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v12, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v12, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v12, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v12, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v12, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v12, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v13, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v13, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v13, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v13, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v13, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v13, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v13, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v13, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v12, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v12, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v12, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v12, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v12, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v12, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v12, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v12, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v13, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v13, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v13, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v13, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v13, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v13, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v13, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v13, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v12, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v12, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v12, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v12, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v12, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v12, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v12, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v12, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v13, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v13, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v13, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v13, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v13, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v13, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v13, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v13, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v12, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v12, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v12, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v12, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v12, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v12, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v12, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v12, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v13, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v13, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v13, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v13, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v13, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v13, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v13, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v13, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v12, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v12, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v12, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v12, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v12, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v12, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v12, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v12, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v13, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v13, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v13, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v13, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v13, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v13, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v13, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v13, v199 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:1024
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:1024
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:1024
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:1024
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:1024
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v9
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, 0
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, 0
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, 0
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, 0
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, 0
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, 0
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, 0
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, 0
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, v192
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, v193
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, v194
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, v195
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, v196
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, v197
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, v198
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, v199
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], v[120:127]
.Ljoin0_1:
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:1536
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:1536
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:1536
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:1536
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:1536
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:1536
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v9
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, v192
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, v193
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, v194
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, v195
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, v196
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, v197
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, v198
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, v199
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], v[120:127]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v200, v192, s40, s41
        v_add_f32 v192, v192, v200
        v_permlanex16_b32 v200, v193, s40, s41
        v_add_f32 v193, v193, v200
        v_permlanex16_b32 v200, v194, s40, s41
        v_add_f32 v194, v194, v200
        v_permlanex16_b32 v200, v195, s40, s41
        v_add_f32 v195, v195, v200
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_fmac_f32_dpp v128, v14, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v14, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v14, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v14, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v14, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v14, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v14, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v14, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v15, v192 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v15, v192 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v15, v192 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v15, v192 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v15, v192 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v15, v192 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v15, v192 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v15, v192 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v14, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v14, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v14, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v14, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v14, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v14, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v14, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v14, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v15, v193 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v15, v193 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v15, v193 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v15, v193 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v15, v193 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v15, v193 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v15, v193 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v15, v193 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v14, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v14, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v14, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v14, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v14, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v14, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v14, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v14, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v15, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v15, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v15, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v15, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v15, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v15, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v15, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v15, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v14, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v14, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v14, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v14, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v14, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v14, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v14, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v14, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v15, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v15, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v15, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v15, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v15, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v15, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v15, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v15, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v14, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v14, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v14, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v14, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v14, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v14, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v14, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v14, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v15, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v15, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v15, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v15, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v15, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v15, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v15, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v15, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v14, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v14, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v14, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v14, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v14, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v14, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v14, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v14, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v15, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v15, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v15, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v15, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v15, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v15, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v15, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v15, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v14, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v14, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v14, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v14, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v14, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v14, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v14, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v14, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v15, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v15, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v15, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v15, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v15, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v15, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v15, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v15, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v14, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v14, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v14, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v14, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v14, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v14, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v14, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v14, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v15, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v15, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v15, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v15, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v15, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v15, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v15, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v15, v199 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:2048
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:2048
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v10
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, 0
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, 0
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, 0
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, 0
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, 0
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, 0
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, 0
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, 0
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, v192
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, v193
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, v194
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, v195
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, v196
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, v197
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, v198
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, v199
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], v[120:127]
.Ljoin0_2:
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:2560
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:2560
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:2560
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:2560
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:2560
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v10
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, v192
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, v193
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, v194
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, v195
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, v196
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, v197
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, v198
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, v199
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], v[120:127]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v200, v192, s40, s41
        v_add_f32 v192, v192, v200
        v_permlanex16_b32 v200, v193, s40, s41
        v_add_f32 v193, v193, v200
        v_permlanex16_b32 v200, v194, s40, s41
        v_add_f32 v194, v194, v200
        v_permlanex16_b32 v200, v195, s40, s41
        v_add_f32 v195, v195, v200
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_fmac_f32_dpp v128, v16, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v16, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v16, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v16, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v16, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v16, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v16, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v16, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v17, v192 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v17, v192 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v17, v192 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v17, v192 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v17, v192 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v17, v192 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v17, v192 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v17, v192 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v16, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v16, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v16, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v16, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v16, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v16, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v16, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v16, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v17, v193 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v17, v193 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v17, v193 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v17, v193 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v17, v193 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v17, v193 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v17, v193 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v17, v193 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v16, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v16, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v16, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v16, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v16, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v16, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v16, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v16, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v17, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v17, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v17, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v17, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v17, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v17, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v17, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v17, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v16, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v16, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v16, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v16, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v16, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v16, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v16, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v16, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v17, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v17, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v17, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v17, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v17, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v17, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v17, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v17, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v16, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v16, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v16, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v16, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v16, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v16, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v16, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v16, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v17, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v17, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v17, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v17, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v17, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v17, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v17, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v17, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v16, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v16, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v16, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v16, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v16, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v16, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v16, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v16, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v17, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v17, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v17, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v17, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v17, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v17, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v17, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v17, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v16, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v16, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v16, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v16, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v16, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v16, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v16, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v16, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v17, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v17, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v17, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v17, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v17, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v17, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v17, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v17, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v16, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v16, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v16, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v16, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v16, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v16, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v16, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v16, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v17, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v17, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v17, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v17, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v17, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v17, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v17, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v17, v199 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:3072
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:3072
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:3072
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:3072
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:3072
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:3072
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:3072
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v11
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, 0
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, 0
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, 0
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, 0
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, 0
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, 0
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, 0
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, 0
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, v192
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, v193
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, v194
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, v195
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, v196
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, v197
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, v198
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, v199
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], v[120:127]
.Ljoin0_3:
        global_load_dwordx4 v[20:23], v206, s[8:9] offset:3584
        global_load_dwordx4 v[24:27], v207, s[8:9] offset:3584
        global_load_dwordx4 v[28:31], v208, s[8:9] offset:3584
        global_load_dwordx4 v[32:35], v209, s[8:9] offset:3584
        global_load_dwordx4 v[36:39], v210, s[8:9] offset:3584
        global_load_dwordx4 v[40:43], v211, s[8:9] offset:3584
        global_load_dwordx4 v[44:47], v212, s[8:9] offset:3584
        global_load_dwordx4 v[48:51], v213, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v11
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v201
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v201
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v201
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v201
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v202
        v_pk_add_f16 v53, v53, v202
        v_pk_add_f16 v54, v54, v202
        v_pk_add_f16 v55, v55, v202
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v192, v20, v203, v192
        v_dot2_f32_f16 v192, v21, v203, v192
        v_dot2_f32_f16 v192, v22, v203, v192
        v_dot2_f32_f16 v192, v23, v203, v192
        v_dot2_f32_f16 v193, v24, v203, v193
        v_dot2_f32_f16 v193, v25, v203, v193
        v_dot2_f32_f16 v193, v26, v203, v193
        v_dot2_f32_f16 v193, v27, v203, v193
        v_dot2_f32_f16 v194, v28, v203, v194
        v_dot2_f32_f16 v194, v29, v203, v194
        v_dot2_f32_f16 v194, v30, v203, v194
        v_dot2_f32_f16 v194, v31, v203, v194
        v_dot2_f32_f16 v195, v32, v203, v195
        v_dot2_f32_f16 v195, v33, v203, v195
        v_dot2_f32_f16 v195, v34, v203, v195
        v_dot2_f32_f16 v195, v35, v203, v195
        v_dot2_f32_f16 v196, v36, v203, v196
        v_dot2_f32_f16 v196, v37, v203, v196
        v_dot2_f32_f16 v196, v38, v203, v196
        v_dot2_f32_f16 v196, v39, v203, v196
        v_dot2_f32_f16 v197, v40, v203, v197
        v_dot2_f32_f16 v197, v41, v203, v197
        v_dot2_f32_f16 v197, v42, v203, v197
        v_dot2_f32_f16 v197, v43, v203, v197
        v_dot2_f32_f16 v198, v44, v203, v198
        v_dot2_f32_f16 v198, v45, v203, v198
        v_dot2_f32_f16 v198, v46, v203, v198
        v_dot2_f32_f16 v198, v47, v203, v198
        v_dot2_f32_f16 v199, v48, v203, v199
        v_dot2_f32_f16 v199, v49, v203, v199
        v_dot2_f32_f16 v199, v50, v203, v199
        v_dot2_f32_f16 v199, v51, v203, v199
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[52:55], v[28:31], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[52:55], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[52:55], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[52:55], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[44:47], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[48:51], v[120:127]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v200, v192, s40, s41
        v_add_f32 v192, v192, v200
        v_permlanex16_b32 v200, v193, s40, s41
        v_add_f32 v193, v193, v200
        v_permlanex16_b32 v200, v194, s40, s41
        v_add_f32 v194, v194, v200
        v_permlanex16_b32 v200, v195, s40, s41
        v_add_f32 v195, v195, v200
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_fmac_f32_dpp v128, v18, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v18, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v18, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v18, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v18, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v18, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v18, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v18, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v19, v192 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v19, v192 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v19, v192 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v19, v192 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v19, v192 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v19, v192 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v19, v192 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v19, v192 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v18, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v18, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v18, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v18, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v18, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v18, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v18, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v18, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v19, v193 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v19, v193 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v19, v193 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v19, v193 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v19, v193 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v19, v193 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v19, v193 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v19, v193 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v18, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v18, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v18, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v18, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v18, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v18, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v18, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v18, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v19, v194 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v19, v194 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v19, v194 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v19, v194 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v19, v194 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v19, v194 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v19, v194 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v19, v194 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v18, v88 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v18, v89 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v18, v90 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v18, v91 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v18, v92 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v18, v93 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v18, v94 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v18, v95 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v19, v195 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v19, v195 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v19, v195 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v19, v195 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v19, v195 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v19, v195 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v19, v195 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v19, v195 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v18, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v18, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v18, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v18, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v18, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v18, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v18, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v18, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v19, v196 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v19, v196 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v19, v196 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v19, v196 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v19, v196 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v19, v196 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v19, v196 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v19, v196 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v18, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v18, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v18, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v18, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v18, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v18, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v18, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v18, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v168, v19, v197 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v169, v19, v197 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v170, v19, v197 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v171, v19, v197 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v172, v19, v197 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v173, v19, v197 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v174, v19, v197 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v175, v19, v197 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v18, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v18, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v18, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v18, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v18, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v18, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v18, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v18, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v176, v19, v198 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v177, v19, v198 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v178, v19, v198 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v179, v19, v198 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v180, v19, v198 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v181, v19, v198 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v182, v19, v198 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v183, v19, v198 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v18, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v18, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v18, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v18, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v18, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v18, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v18, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v18, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v184, v19, v199 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v185, v19, v199 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v186, v19, v199 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v187, v19, v199 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v188, v19, v199 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v189, v19, v199 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v190, v19, v199 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v191, v19, v199 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v204, s26, v204
        v_add_u32 v205, s26, v205
        v_add_u32 v206, 4096, v206
        v_add_u32 v207, 4096, v207
        v_add_u32 v208, 4096, v208
        v_add_u32 v209, 4096, v209
        v_add_u32 v210, 4096, v210
        v_add_u32 v211, 4096, v211
        v_add_u32 v212, 4096, v212
        v_add_u32 v213, 4096, v213
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v218, 3, v4
        v_add_u32 v216, v215, v3
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[128:131], s[4:5]
        global_store_dwordx4 v216, v[132:135], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 16, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[136:139], s[4:5]
        global_store_dwordx4 v216, v[140:143], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 32, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[144:147], s[4:5]
        global_store_dwordx4 v216, v[148:151], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 48, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[152:155], s[4:5]
        global_store_dwordx4 v216, v[156:159], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 64, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[160:163], s[4:5]
        global_store_dwordx4 v216, v[164:167], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 80, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[168:171], s[4:5]
        global_store_dwordx4 v216, v[172:175], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 96, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[176:179], s[4:5]
        global_store_dwordx4 v216, v[180:183], s[4:5] offset:16
        v_add_u32 v216, v215, v3
        v_add_u32 v216, 112, v216
        v_mul_lo_u32 v216, s11, v216
        v_add_u32 v217, v214, v218
        v_add_u32 v216, v217, v216
        v_lshlrev_b32 v216, 2, v216
        global_store_dwordx4 v216, v[184:187], s[4:5]
        global_store_dwordx4 v216, v[188:191], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
