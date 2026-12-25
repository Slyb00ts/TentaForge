// =============================================================================
// File: mlx_affine_q5_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 MLX affine 5-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q5_gemm_f16_t16_gfx1201_v1.s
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
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 4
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
        v_and_b32 v146, 1, v2
        v_lshlrev_b32 v144, 4, v146
        v_add_u32 v144, s17, v144
        v_lshrrev_b32 v145, 1, v2
        v_mul_u32_u24 v145, 16, v145
        v_add_u32 v145, s19, v145
        v_mov_b32 v138, 0x64006400
        v_mov_b32 v139, 0xe400e400
        v_mov_b32 v140, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v146, v144, v3
        v_lshrrev_b32 v147, s24, v146
        v_mul_lo_u32 v141, s23, v147
        v_and_b32 v147, s27, v146
        v_mul_lo_u32 v147, s29, v147
        v_add_u32 v141, v141, v147
        v_mul_u32_u24 v147, 40, v4
        v_add_u32 v141, v141, v147
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v146, 3, v4
        v_add_u32 v146, v3, v146
        v_and_b32 v146, 15, v146
        v_add_u32 v146, v144, v146
        v_lshrrev_b32 v147, s24, v146
        v_mul_lo_u32 v142, s23, v147
        v_and_b32 v147, s27, v146
        v_mul_lo_u32 v147, s29, v147
        v_add_u32 v142, v142, v147
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v148, 4, v1
        v_lshrrev_b32 v149, 4, v145
        v_add_u32 v146, 0, v149
        v_mul_lo_u32 v143, s20, v146
        v_add_u32 v143, v143, v148
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        s_mov_b32 s21, 0
        // **The step's loads are issued a step ahead.** A step is one round of loads
        // and one wait; with the next step's loads in flight while this one is spent,
        // the wait is for loads issued a whole step earlier.
        global_load_dwordx4 v[8:11], v141, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v141, s[30:31] offset:16
        global_load_dwordx2 v[16:17], v141, s[30:31] offset:32
        global_load_dwordx2 v[28:29], v142, s[32:33]
        global_load_dwordx2 v[30:31], v142, s[34:35]
        global_load_dwordx2 v[32:33], v142, s[36:37]
        global_load_dwordx2 v[34:35], v142, s[38:39]
        global_load_dwordx4 v[44:47], v143, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v143, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v143, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v143, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v143, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v143, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v143, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v143, s[8:9] offset:3584
        v_add_u32 v141, s26, v141
        v_add_u32 v142, s26, v142
        v_add_u32 v143, 4096, v143
.Lphase0:
        s_wait_alu 0xfffe
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast0
        global_load_dwordx4 v[18:21], v141, s[30:31] offset:0
        global_load_dwordx4 v[22:25], v141, s[30:31] offset:16
        global_load_dwordx2 v[26:27], v141, s[30:31] offset:32
        global_load_dwordx2 v[36:37], v142, s[32:33]
        global_load_dwordx2 v[38:39], v142, s[34:35]
        global_load_dwordx2 v[40:41], v142, s[36:37]
        global_load_dwordx2 v[42:43], v142, s[38:39]
        global_load_dwordx4 v[76:79], v143, s[8:9] offset:0
        global_load_dwordx4 v[80:83], v143, s[8:9] offset:512
        global_load_dwordx4 v[84:87], v143, s[8:9] offset:1024
        global_load_dwordx4 v[88:91], v143, s[8:9] offset:1536
        global_load_dwordx4 v[92:95], v143, s[8:9] offset:2048
        global_load_dwordx4 v[96:99], v143, s[8:9] offset:2560
        global_load_dwordx4 v[100:103], v143, s[8:9] offset:3072
        global_load_dwordx4 v[104:107], v143, s[8:9] offset:3584
        v_add_u32 v141, s26, v141
        v_add_u32 v142, s26, v142
        v_add_u32 v143, 4096, v143
        s_wait_loadcnt 0xf
        s_branch .Lready0
.Llast0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v8, 0, 5
        v_bfe_u32 v113, v8, 5, 5
        v_bfe_u32 v114, v8, 10, 5
        v_bfe_u32 v115, v8, 15, 5
        v_bfe_u32 v116, v8, 20, 5
        v_bfe_u32 v117, v8, 25, 5
        v_alignbit_b32 v118, v9, v8, 30
        v_and_b32 v118, 31, v118
        v_bfe_u32 v119, v9, 3, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v44, v140, 0
        v_dot2_f32_f16 v136, v45, v140, v136
        v_dot2_f32_f16 v136, v46, v140, v136
        v_dot2_f32_f16 v136, v47, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[44:47], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v9, 8, 5
        v_bfe_u32 v113, v9, 13, 5
        v_bfe_u32 v114, v9, 18, 5
        v_bfe_u32 v115, v9, 23, 5
        v_alignbit_b32 v116, v10, v9, 28
        v_and_b32 v116, 31, v116
        v_bfe_u32 v117, v10, 1, 5
        v_bfe_u32 v118, v10, 6, 5
        v_bfe_u32 v119, v10, 11, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v48, v140, v136
        v_dot2_f32_f16 v136, v49, v140, v136
        v_dot2_f32_f16 v136, v50, v140, v136
        v_dot2_f32_f16 v136, v51, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[48:51], v[120:127]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v28, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v28, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v28, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v28, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v28, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v28, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v28, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v28, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v29, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v29, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v29, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v29, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v29, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v29, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v29, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v29, v136 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v10, 16, 5
        v_bfe_u32 v113, v10, 21, 5
        v_bfe_u32 v114, v10, 26, 5
        v_alignbit_b32 v115, v11, v10, 31
        v_and_b32 v115, 31, v115
        v_bfe_u32 v116, v11, 4, 5
        v_bfe_u32 v117, v11, 9, 5
        v_bfe_u32 v118, v11, 14, 5
        v_bfe_u32 v119, v11, 19, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v52, v140, 0
        v_dot2_f32_f16 v136, v53, v140, v136
        v_dot2_f32_f16 v136, v54, v140, v136
        v_dot2_f32_f16 v136, v55, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[52:55], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v52, v140, v136
        v_dot2_f32_f16 v136, v53, v140, v136
        v_dot2_f32_f16 v136, v54, v140, v136
        v_dot2_f32_f16 v136, v55, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[52:55], v[120:127]
.Ljoin0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v11, 24, 5
        v_alignbit_b32 v113, v12, v11, 29
        v_and_b32 v113, 31, v113
        v_bfe_u32 v114, v12, 2, 5
        v_bfe_u32 v115, v12, 7, 5
        v_bfe_u32 v116, v12, 12, 5
        v_bfe_u32 v117, v12, 17, 5
        v_bfe_u32 v118, v12, 22, 5
        v_bfe_u32 v119, v12, 27, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v56, v140, v136
        v_dot2_f32_f16 v136, v57, v140, v136
        v_dot2_f32_f16 v136, v58, v140, v136
        v_dot2_f32_f16 v136, v59, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[56:59], v[120:127]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v30, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v30, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v30, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v30, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v30, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v30, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v30, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v30, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v31, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v31, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v31, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v31, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v31, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v31, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v31, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v31, v136 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v13, 0, 5
        v_bfe_u32 v113, v13, 5, 5
        v_bfe_u32 v114, v13, 10, 5
        v_bfe_u32 v115, v13, 15, 5
        v_bfe_u32 v116, v13, 20, 5
        v_bfe_u32 v117, v13, 25, 5
        v_alignbit_b32 v118, v14, v13, 30
        v_and_b32 v118, 31, v118
        v_bfe_u32 v119, v14, 3, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v60, v140, 0
        v_dot2_f32_f16 v136, v61, v140, v136
        v_dot2_f32_f16 v136, v62, v140, v136
        v_dot2_f32_f16 v136, v63, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[60:63], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v60, v140, v136
        v_dot2_f32_f16 v136, v61, v140, v136
        v_dot2_f32_f16 v136, v62, v140, v136
        v_dot2_f32_f16 v136, v63, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[60:63], v[120:127]
.Ljoin0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v14, 8, 5
        v_bfe_u32 v113, v14, 13, 5
        v_bfe_u32 v114, v14, 18, 5
        v_bfe_u32 v115, v14, 23, 5
        v_alignbit_b32 v116, v15, v14, 28
        v_and_b32 v116, 31, v116
        v_bfe_u32 v117, v15, 1, 5
        v_bfe_u32 v118, v15, 6, 5
        v_bfe_u32 v119, v15, 11, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v64, v140, v136
        v_dot2_f32_f16 v136, v65, v140, v136
        v_dot2_f32_f16 v136, v66, v140, v136
        v_dot2_f32_f16 v136, v67, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[64:67], v[120:127]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v32, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v32, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v32, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v32, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v32, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v32, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v32, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v32, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v33, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v33, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v33, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v33, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v33, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v33, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v33, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v33, v136 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v15, 16, 5
        v_bfe_u32 v113, v15, 21, 5
        v_bfe_u32 v114, v15, 26, 5
        v_alignbit_b32 v115, v16, v15, 31
        v_and_b32 v115, 31, v115
        v_bfe_u32 v116, v16, 4, 5
        v_bfe_u32 v117, v16, 9, 5
        v_bfe_u32 v118, v16, 14, 5
        v_bfe_u32 v119, v16, 19, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v68, v140, 0
        v_dot2_f32_f16 v136, v69, v140, v136
        v_dot2_f32_f16 v136, v70, v140, v136
        v_dot2_f32_f16 v136, v71, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[68:71], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v68, v140, v136
        v_dot2_f32_f16 v136, v69, v140, v136
        v_dot2_f32_f16 v136, v70, v140, v136
        v_dot2_f32_f16 v136, v71, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[68:71], v[120:127]
.Ljoin0_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v16, 24, 5
        v_alignbit_b32 v113, v17, v16, 29
        v_and_b32 v113, 31, v113
        v_bfe_u32 v114, v17, 2, 5
        v_bfe_u32 v115, v17, 7, 5
        v_bfe_u32 v116, v17, 12, 5
        v_bfe_u32 v117, v17, 17, 5
        v_bfe_u32 v118, v17, 22, 5
        v_bfe_u32 v119, v17, 27, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v72, v140, v136
        v_dot2_f32_f16 v136, v73, v140, v136
        v_dot2_f32_f16 v136, v74, v140, v136
        v_dot2_f32_f16 v136, v75, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[72:75], v[120:127]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v34, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v34, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v34, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v34, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v34, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v34, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v34, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v34, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v35, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v35, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v35, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v35, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v35, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v35, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v35, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v35, v136 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Ldone
.Lphase1:
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast1
        global_load_dwordx4 v[8:11], v141, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v141, s[30:31] offset:16
        global_load_dwordx2 v[16:17], v141, s[30:31] offset:32
        global_load_dwordx2 v[28:29], v142, s[32:33]
        global_load_dwordx2 v[30:31], v142, s[34:35]
        global_load_dwordx2 v[32:33], v142, s[36:37]
        global_load_dwordx2 v[34:35], v142, s[38:39]
        global_load_dwordx4 v[44:47], v143, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v143, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v143, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v143, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v143, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v143, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v143, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v143, s[8:9] offset:3584
        v_add_u32 v141, s26, v141
        v_add_u32 v142, s26, v142
        v_add_u32 v143, 4096, v143
        s_wait_loadcnt 0xf
        s_branch .Lready1
.Llast1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v18, 0, 5
        v_bfe_u32 v113, v18, 5, 5
        v_bfe_u32 v114, v18, 10, 5
        v_bfe_u32 v115, v18, 15, 5
        v_bfe_u32 v116, v18, 20, 5
        v_bfe_u32 v117, v18, 25, 5
        v_alignbit_b32 v118, v19, v18, 30
        v_and_b32 v118, 31, v118
        v_bfe_u32 v119, v19, 3, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v76, v140, 0
        v_dot2_f32_f16 v136, v77, v140, v136
        v_dot2_f32_f16 v136, v78, v140, v136
        v_dot2_f32_f16 v136, v79, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[76:79], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v19, 8, 5
        v_bfe_u32 v113, v19, 13, 5
        v_bfe_u32 v114, v19, 18, 5
        v_bfe_u32 v115, v19, 23, 5
        v_alignbit_b32 v116, v20, v19, 28
        v_and_b32 v116, 31, v116
        v_bfe_u32 v117, v20, 1, 5
        v_bfe_u32 v118, v20, 6, 5
        v_bfe_u32 v119, v20, 11, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v80, v140, v136
        v_dot2_f32_f16 v136, v81, v140, v136
        v_dot2_f32_f16 v136, v82, v140, v136
        v_dot2_f32_f16 v136, v83, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[80:83], v[120:127]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v36, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v36, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v36, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v36, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v36, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v36, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v36, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v36, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v37, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v37, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v37, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v37, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v37, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v37, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v37, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v37, v136 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v20, 16, 5
        v_bfe_u32 v113, v20, 21, 5
        v_bfe_u32 v114, v20, 26, 5
        v_alignbit_b32 v115, v21, v20, 31
        v_and_b32 v115, 31, v115
        v_bfe_u32 v116, v21, 4, 5
        v_bfe_u32 v117, v21, 9, 5
        v_bfe_u32 v118, v21, 14, 5
        v_bfe_u32 v119, v21, 19, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v84, v140, 0
        v_dot2_f32_f16 v136, v85, v140, v136
        v_dot2_f32_f16 v136, v86, v140, v136
        v_dot2_f32_f16 v136, v87, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[84:87], 0
        s_branch .Ljoin1_1
.Lcarry1_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v84, v140, v136
        v_dot2_f32_f16 v136, v85, v140, v136
        v_dot2_f32_f16 v136, v86, v140, v136
        v_dot2_f32_f16 v136, v87, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[84:87], v[120:127]
.Ljoin1_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v21, 24, 5
        v_alignbit_b32 v113, v22, v21, 29
        v_and_b32 v113, 31, v113
        v_bfe_u32 v114, v22, 2, 5
        v_bfe_u32 v115, v22, 7, 5
        v_bfe_u32 v116, v22, 12, 5
        v_bfe_u32 v117, v22, 17, 5
        v_bfe_u32 v118, v22, 22, 5
        v_bfe_u32 v119, v22, 27, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v88, v140, v136
        v_dot2_f32_f16 v136, v89, v140, v136
        v_dot2_f32_f16 v136, v90, v140, v136
        v_dot2_f32_f16 v136, v91, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[88:91], v[120:127]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v38, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v38, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v38, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v38, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v38, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v38, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v38, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v38, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v39, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v39, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v39, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v39, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v39, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v39, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v39, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v39, v136 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v23, 0, 5
        v_bfe_u32 v113, v23, 5, 5
        v_bfe_u32 v114, v23, 10, 5
        v_bfe_u32 v115, v23, 15, 5
        v_bfe_u32 v116, v23, 20, 5
        v_bfe_u32 v117, v23, 25, 5
        v_alignbit_b32 v118, v24, v23, 30
        v_and_b32 v118, 31, v118
        v_bfe_u32 v119, v24, 3, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v92, v140, 0
        v_dot2_f32_f16 v136, v93, v140, v136
        v_dot2_f32_f16 v136, v94, v140, v136
        v_dot2_f32_f16 v136, v95, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[92:95], 0
        s_branch .Ljoin1_2
.Lcarry1_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v92, v140, v136
        v_dot2_f32_f16 v136, v93, v140, v136
        v_dot2_f32_f16 v136, v94, v140, v136
        v_dot2_f32_f16 v136, v95, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[92:95], v[120:127]
.Ljoin1_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v24, 8, 5
        v_bfe_u32 v113, v24, 13, 5
        v_bfe_u32 v114, v24, 18, 5
        v_bfe_u32 v115, v24, 23, 5
        v_alignbit_b32 v116, v25, v24, 28
        v_and_b32 v116, 31, v116
        v_bfe_u32 v117, v25, 1, 5
        v_bfe_u32 v118, v25, 6, 5
        v_bfe_u32 v119, v25, 11, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v96, v140, v136
        v_dot2_f32_f16 v136, v97, v140, v136
        v_dot2_f32_f16 v136, v98, v140, v136
        v_dot2_f32_f16 v136, v99, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[96:99], v[120:127]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v40, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v40, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v40, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v40, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v40, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v40, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v40, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v40, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v41, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v41, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v41, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v41, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v41, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v41, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v41, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v41, v136 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v25, 16, 5
        v_bfe_u32 v113, v25, 21, 5
        v_bfe_u32 v114, v25, 26, 5
        v_alignbit_b32 v115, v26, v25, 31
        v_and_b32 v115, 31, v115
        v_bfe_u32 v116, v26, 4, 5
        v_bfe_u32 v117, v26, 9, 5
        v_bfe_u32 v118, v26, 14, 5
        v_bfe_u32 v119, v26, 19, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v100, v140, 0
        v_dot2_f32_f16 v136, v101, v140, v136
        v_dot2_f32_f16 v136, v102, v140, v136
        v_dot2_f32_f16 v136, v103, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[100:103], 0
        s_branch .Ljoin1_3
.Lcarry1_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v100, v140, v136
        v_dot2_f32_f16 v136, v101, v140, v136
        v_dot2_f32_f16 v136, v102, v140, v136
        v_dot2_f32_f16 v136, v103, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[100:103], v[120:127]
.Ljoin1_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v112, v26, 24, 5
        v_alignbit_b32 v113, v27, v26, 29
        v_and_b32 v113, 31, v113
        v_bfe_u32 v114, v27, 2, 5
        v_bfe_u32 v115, v27, 7, 5
        v_bfe_u32 v116, v27, 12, 5
        v_bfe_u32 v117, v27, 17, 5
        v_bfe_u32 v118, v27, 22, 5
        v_bfe_u32 v119, v27, 27, 5
        v_lshl_or_b32 v108, v114, 16, v112
        v_or_b32 v108, v138, v108
        v_lshl_or_b32 v109, v115, 16, v113
        v_or_b32 v109, v138, v109
        v_lshl_or_b32 v110, v118, 16, v116
        v_or_b32 v110, v138, v110
        v_lshl_or_b32 v111, v119, 16, v117
        v_or_b32 v111, v138, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v108, v108, v139
        v_pk_add_f16 v109, v109, v139
        v_pk_add_f16 v110, v110, v139
        v_pk_add_f16 v111, v111, v139
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v136, v104, v140, v136
        v_dot2_f32_f16 v136, v105, v140, v136
        v_dot2_f32_f16 v136, v106, v140, v136
        v_dot2_f32_f16 v136, v107, v140, v136
        v_wmma_f32_16x16x16_f16 v[120:127], v[108:111], v[104:107], v[120:127]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v137, v136, s40, s41
        v_add_f32 v136, v136, v137
        v_fmac_f32_dpp v128, v42, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v42, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v42, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v42, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v42, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v42, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v42, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v42, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v43, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v43, v136 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v43, v136 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v43, v136 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v43, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v43, v136 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v43, v136 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v43, v136 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lphase0
.Ldone:
        // the result, token major
        v_lshlrev_b32 v148, 3, v4
        v_add_u32 v146, v145, v3
        v_mul_lo_u32 v146, s11, v146
        v_add_u32 v147, v144, v148
        v_add_u32 v146, v147, v146
        v_lshlrev_b32 v146, 2, v146
        global_store_dwordx4 v146, v[128:131], s[4:5]
        global_store_dwordx4 v146, v[132:135], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
