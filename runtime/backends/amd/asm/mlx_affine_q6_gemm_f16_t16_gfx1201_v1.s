// =============================================================================
// File: mlx_affine_q6_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 MLX affine 6-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q6_gemm_f16_t16_gfx1201_v1.s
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
        v_and_b32 v150, 1, v2
        v_lshlrev_b32 v148, 4, v150
        v_add_u32 v148, s17, v148
        v_lshrrev_b32 v149, 1, v2
        v_mul_u32_u24 v149, 16, v149
        v_add_u32 v149, s19, v149
        v_mov_b32 v142, 0x64006400
        v_mov_b32 v143, 0xe400e400
        v_mov_b32 v144, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v150, v148, v3
        v_lshrrev_b32 v151, s24, v150
        v_mul_lo_u32 v145, s23, v151
        v_and_b32 v151, s27, v150
        v_mul_lo_u32 v151, s29, v151
        v_add_u32 v145, v145, v151
        v_mul_u32_u24 v151, 48, v4
        v_add_u32 v145, v145, v151
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v150, 3, v4
        v_add_u32 v150, v3, v150
        v_and_b32 v150, 15, v150
        v_add_u32 v150, v148, v150
        v_lshrrev_b32 v151, s24, v150
        v_mul_lo_u32 v146, s23, v151
        v_and_b32 v151, s27, v150
        v_mul_lo_u32 v151, s29, v151
        v_add_u32 v146, v146, v151
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v152, 4, v1
        v_lshrrev_b32 v153, 4, v149
        v_add_u32 v150, 0, v153
        v_mul_lo_u32 v147, s20, v150
        v_add_u32 v147, v147, v152
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        s_mov_b32 s21, 0
        // **The step's loads are issued a step ahead.** A step is one round of loads
        // and one wait; with the next step's loads in flight while this one is spent,
        // the wait is for loads issued a whole step earlier.
        global_load_dwordx4 v[8:11], v145, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v145, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v145, s[30:31] offset:32
        global_load_dwordx2 v[32:33], v146, s[32:33]
        global_load_dwordx2 v[34:35], v146, s[34:35]
        global_load_dwordx2 v[36:37], v146, s[36:37]
        global_load_dwordx2 v[38:39], v146, s[38:39]
        global_load_dwordx4 v[48:51], v147, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v147, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v147, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v147, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v147, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v147, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v147, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v147, s[8:9] offset:3584
        v_add_u32 v145, s26, v145
        v_add_u32 v146, s26, v146
        v_add_u32 v147, 4096, v147
.Lphase0:
        s_wait_alu 0xfffe
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast0
        global_load_dwordx4 v[20:23], v145, s[30:31] offset:0
        global_load_dwordx4 v[24:27], v145, s[30:31] offset:16
        global_load_dwordx4 v[28:31], v145, s[30:31] offset:32
        global_load_dwordx2 v[40:41], v146, s[32:33]
        global_load_dwordx2 v[42:43], v146, s[34:35]
        global_load_dwordx2 v[44:45], v146, s[36:37]
        global_load_dwordx2 v[46:47], v146, s[38:39]
        global_load_dwordx4 v[80:83], v147, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v147, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v147, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v147, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v147, s[8:9] offset:2048
        global_load_dwordx4 v[100:103], v147, s[8:9] offset:2560
        global_load_dwordx4 v[104:107], v147, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v147, s[8:9] offset:3584
        v_add_u32 v145, s26, v145
        v_add_u32 v146, s26, v146
        v_add_u32 v147, 4096, v147
        s_wait_loadcnt 0xf
        s_branch .Lready0
.Llast0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v8, 0, 6
        v_bfe_u32 v117, v8, 6, 6
        v_bfe_u32 v118, v8, 12, 6
        v_bfe_u32 v119, v8, 18, 6
        v_bfe_u32 v120, v8, 24, 6
        v_alignbit_b32 v121, v9, v8, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v9, 4, 6
        v_bfe_u32 v123, v9, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v48, v144, 0
        v_dot2_f32_f16 v140, v49, v144, v140
        v_dot2_f32_f16 v140, v50, v144, v140
        v_dot2_f32_f16 v140, v51, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[48:51], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v9, 16, 6
        v_bfe_u32 v117, v9, 22, 6
        v_alignbit_b32 v118, v10, v9, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v10, 2, 6
        v_bfe_u32 v120, v10, 8, 6
        v_bfe_u32 v121, v10, 14, 6
        v_bfe_u32 v122, v10, 20, 6
        v_bfe_u32 v123, v10, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v52, v144, v140
        v_dot2_f32_f16 v140, v53, v144, v140
        v_dot2_f32_f16 v140, v54, v144, v140
        v_dot2_f32_f16 v140, v55, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[52:55], v[124:131]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v32, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v32, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v32, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v32, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v32, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v32, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v32, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v32, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v33, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v33, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v33, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v33, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v33, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v33, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v33, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v33, v140 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v11, 0, 6
        v_bfe_u32 v117, v11, 6, 6
        v_bfe_u32 v118, v11, 12, 6
        v_bfe_u32 v119, v11, 18, 6
        v_bfe_u32 v120, v11, 24, 6
        v_alignbit_b32 v121, v12, v11, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v12, 4, 6
        v_bfe_u32 v123, v12, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v56, v144, 0
        v_dot2_f32_f16 v140, v57, v144, v140
        v_dot2_f32_f16 v140, v58, v144, v140
        v_dot2_f32_f16 v140, v59, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[56:59], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v56, v144, v140
        v_dot2_f32_f16 v140, v57, v144, v140
        v_dot2_f32_f16 v140, v58, v144, v140
        v_dot2_f32_f16 v140, v59, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[56:59], v[124:131]
.Ljoin0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v12, 16, 6
        v_bfe_u32 v117, v12, 22, 6
        v_alignbit_b32 v118, v13, v12, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v13, 2, 6
        v_bfe_u32 v120, v13, 8, 6
        v_bfe_u32 v121, v13, 14, 6
        v_bfe_u32 v122, v13, 20, 6
        v_bfe_u32 v123, v13, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v60, v144, v140
        v_dot2_f32_f16 v140, v61, v144, v140
        v_dot2_f32_f16 v140, v62, v144, v140
        v_dot2_f32_f16 v140, v63, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[60:63], v[124:131]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v34, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v34, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v34, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v34, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v34, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v34, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v34, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v34, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v35, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v35, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v35, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v35, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v35, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v35, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v35, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v35, v140 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v14, 0, 6
        v_bfe_u32 v117, v14, 6, 6
        v_bfe_u32 v118, v14, 12, 6
        v_bfe_u32 v119, v14, 18, 6
        v_bfe_u32 v120, v14, 24, 6
        v_alignbit_b32 v121, v15, v14, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v15, 4, 6
        v_bfe_u32 v123, v15, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v64, v144, 0
        v_dot2_f32_f16 v140, v65, v144, v140
        v_dot2_f32_f16 v140, v66, v144, v140
        v_dot2_f32_f16 v140, v67, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[64:67], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v64, v144, v140
        v_dot2_f32_f16 v140, v65, v144, v140
        v_dot2_f32_f16 v140, v66, v144, v140
        v_dot2_f32_f16 v140, v67, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[64:67], v[124:131]
.Ljoin0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v15, 16, 6
        v_bfe_u32 v117, v15, 22, 6
        v_alignbit_b32 v118, v16, v15, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v16, 2, 6
        v_bfe_u32 v120, v16, 8, 6
        v_bfe_u32 v121, v16, 14, 6
        v_bfe_u32 v122, v16, 20, 6
        v_bfe_u32 v123, v16, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v68, v144, v140
        v_dot2_f32_f16 v140, v69, v144, v140
        v_dot2_f32_f16 v140, v70, v144, v140
        v_dot2_f32_f16 v140, v71, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[68:71], v[124:131]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v36, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v36, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v36, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v36, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v36, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v36, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v36, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v36, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v37, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v37, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v37, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v37, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v37, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v37, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v37, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v37, v140 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v17, 0, 6
        v_bfe_u32 v117, v17, 6, 6
        v_bfe_u32 v118, v17, 12, 6
        v_bfe_u32 v119, v17, 18, 6
        v_bfe_u32 v120, v17, 24, 6
        v_alignbit_b32 v121, v18, v17, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v18, 4, 6
        v_bfe_u32 v123, v18, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v72, v144, 0
        v_dot2_f32_f16 v140, v73, v144, v140
        v_dot2_f32_f16 v140, v74, v144, v140
        v_dot2_f32_f16 v140, v75, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[72:75], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v72, v144, v140
        v_dot2_f32_f16 v140, v73, v144, v140
        v_dot2_f32_f16 v140, v74, v144, v140
        v_dot2_f32_f16 v140, v75, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[72:75], v[124:131]
.Ljoin0_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v18, 16, 6
        v_bfe_u32 v117, v18, 22, 6
        v_alignbit_b32 v118, v19, v18, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v19, 2, 6
        v_bfe_u32 v120, v19, 8, 6
        v_bfe_u32 v121, v19, 14, 6
        v_bfe_u32 v122, v19, 20, 6
        v_bfe_u32 v123, v19, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v76, v144, v140
        v_dot2_f32_f16 v140, v77, v144, v140
        v_dot2_f32_f16 v140, v78, v144, v140
        v_dot2_f32_f16 v140, v79, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[76:79], v[124:131]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v38, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v38, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v38, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v38, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v38, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v38, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v38, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v38, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v39, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v39, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v39, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v39, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v39, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v39, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v39, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v39, v140 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Ldone
.Lphase1:
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast1
        global_load_dwordx4 v[8:11], v145, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v145, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v145, s[30:31] offset:32
        global_load_dwordx2 v[32:33], v146, s[32:33]
        global_load_dwordx2 v[34:35], v146, s[34:35]
        global_load_dwordx2 v[36:37], v146, s[36:37]
        global_load_dwordx2 v[38:39], v146, s[38:39]
        global_load_dwordx4 v[48:51], v147, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v147, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v147, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v147, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v147, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v147, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v147, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v147, s[8:9] offset:3584
        v_add_u32 v145, s26, v145
        v_add_u32 v146, s26, v146
        v_add_u32 v147, 4096, v147
        s_wait_loadcnt 0xf
        s_branch .Lready1
.Llast1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v20, 0, 6
        v_bfe_u32 v117, v20, 6, 6
        v_bfe_u32 v118, v20, 12, 6
        v_bfe_u32 v119, v20, 18, 6
        v_bfe_u32 v120, v20, 24, 6
        v_alignbit_b32 v121, v21, v20, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v21, 4, 6
        v_bfe_u32 v123, v21, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v80, v144, 0
        v_dot2_f32_f16 v140, v81, v144, v140
        v_dot2_f32_f16 v140, v82, v144, v140
        v_dot2_f32_f16 v140, v83, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[80:83], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v21, 16, 6
        v_bfe_u32 v117, v21, 22, 6
        v_alignbit_b32 v118, v22, v21, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v22, 2, 6
        v_bfe_u32 v120, v22, 8, 6
        v_bfe_u32 v121, v22, 14, 6
        v_bfe_u32 v122, v22, 20, 6
        v_bfe_u32 v123, v22, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v84, v144, v140
        v_dot2_f32_f16 v140, v85, v144, v140
        v_dot2_f32_f16 v140, v86, v144, v140
        v_dot2_f32_f16 v140, v87, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[84:87], v[124:131]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v40, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v40, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v40, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v40, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v40, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v40, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v40, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v40, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v41, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v41, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v41, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v41, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v41, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v41, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v41, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v41, v140 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v23, 0, 6
        v_bfe_u32 v117, v23, 6, 6
        v_bfe_u32 v118, v23, 12, 6
        v_bfe_u32 v119, v23, 18, 6
        v_bfe_u32 v120, v23, 24, 6
        v_alignbit_b32 v121, v24, v23, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v24, 4, 6
        v_bfe_u32 v123, v24, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v88, v144, 0
        v_dot2_f32_f16 v140, v89, v144, v140
        v_dot2_f32_f16 v140, v90, v144, v140
        v_dot2_f32_f16 v140, v91, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[88:91], 0
        s_branch .Ljoin1_1
.Lcarry1_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v88, v144, v140
        v_dot2_f32_f16 v140, v89, v144, v140
        v_dot2_f32_f16 v140, v90, v144, v140
        v_dot2_f32_f16 v140, v91, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[88:91], v[124:131]
.Ljoin1_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v24, 16, 6
        v_bfe_u32 v117, v24, 22, 6
        v_alignbit_b32 v118, v25, v24, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v25, 2, 6
        v_bfe_u32 v120, v25, 8, 6
        v_bfe_u32 v121, v25, 14, 6
        v_bfe_u32 v122, v25, 20, 6
        v_bfe_u32 v123, v25, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v92, v144, v140
        v_dot2_f32_f16 v140, v93, v144, v140
        v_dot2_f32_f16 v140, v94, v144, v140
        v_dot2_f32_f16 v140, v95, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[92:95], v[124:131]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v42, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v42, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v42, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v42, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v42, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v42, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v42, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v42, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v43, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v43, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v43, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v43, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v43, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v43, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v43, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v43, v140 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v26, 0, 6
        v_bfe_u32 v117, v26, 6, 6
        v_bfe_u32 v118, v26, 12, 6
        v_bfe_u32 v119, v26, 18, 6
        v_bfe_u32 v120, v26, 24, 6
        v_alignbit_b32 v121, v27, v26, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v27, 4, 6
        v_bfe_u32 v123, v27, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v96, v144, 0
        v_dot2_f32_f16 v140, v97, v144, v140
        v_dot2_f32_f16 v140, v98, v144, v140
        v_dot2_f32_f16 v140, v99, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[96:99], 0
        s_branch .Ljoin1_2
.Lcarry1_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v96, v144, v140
        v_dot2_f32_f16 v140, v97, v144, v140
        v_dot2_f32_f16 v140, v98, v144, v140
        v_dot2_f32_f16 v140, v99, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[96:99], v[124:131]
.Ljoin1_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v27, 16, 6
        v_bfe_u32 v117, v27, 22, 6
        v_alignbit_b32 v118, v28, v27, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v28, 2, 6
        v_bfe_u32 v120, v28, 8, 6
        v_bfe_u32 v121, v28, 14, 6
        v_bfe_u32 v122, v28, 20, 6
        v_bfe_u32 v123, v28, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v100, v144, v140
        v_dot2_f32_f16 v140, v101, v144, v140
        v_dot2_f32_f16 v140, v102, v144, v140
        v_dot2_f32_f16 v140, v103, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[100:103], v[124:131]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v44, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v44, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v44, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v44, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v44, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v44, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v44, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v44, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v45, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v45, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v45, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v45, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v45, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v45, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v45, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v45, v140 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v29, 0, 6
        v_bfe_u32 v117, v29, 6, 6
        v_bfe_u32 v118, v29, 12, 6
        v_bfe_u32 v119, v29, 18, 6
        v_bfe_u32 v120, v29, 24, 6
        v_alignbit_b32 v121, v30, v29, 30
        v_and_b32 v121, 63, v121
        v_bfe_u32 v122, v30, 4, 6
        v_bfe_u32 v123, v30, 10, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v104, v144, 0
        v_dot2_f32_f16 v140, v105, v144, v140
        v_dot2_f32_f16 v140, v106, v144, v140
        v_dot2_f32_f16 v140, v107, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[104:107], 0
        s_branch .Ljoin1_3
.Lcarry1_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v104, v144, v140
        v_dot2_f32_f16 v140, v105, v144, v140
        v_dot2_f32_f16 v140, v106, v144, v140
        v_dot2_f32_f16 v140, v107, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[104:107], v[124:131]
.Ljoin1_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v116, v30, 16, 6
        v_bfe_u32 v117, v30, 22, 6
        v_alignbit_b32 v118, v31, v30, 28
        v_and_b32 v118, 63, v118
        v_bfe_u32 v119, v31, 2, 6
        v_bfe_u32 v120, v31, 8, 6
        v_bfe_u32 v121, v31, 14, 6
        v_bfe_u32 v122, v31, 20, 6
        v_bfe_u32 v123, v31, 26, 6
        v_lshl_or_b32 v112, v118, 16, v116
        v_or_b32 v112, v142, v112
        v_lshl_or_b32 v113, v119, 16, v117
        v_or_b32 v113, v142, v113
        v_lshl_or_b32 v114, v122, 16, v120
        v_or_b32 v114, v142, v114
        v_lshl_or_b32 v115, v123, 16, v121
        v_or_b32 v115, v142, v115
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v112, v112, v143
        v_pk_add_f16 v113, v113, v143
        v_pk_add_f16 v114, v114, v143
        v_pk_add_f16 v115, v115, v143
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v140, v108, v144, v140
        v_dot2_f32_f16 v140, v109, v144, v140
        v_dot2_f32_f16 v140, v110, v144, v140
        v_dot2_f32_f16 v140, v111, v144, v140
        v_wmma_f32_16x16x16_f16 v[124:131], v[112:115], v[108:111], v[124:131]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v141, v140, s40, s41
        v_add_f32 v140, v140, v141
        v_fmac_f32_dpp v132, v46, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v46, v125 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v46, v126 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v46, v127 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v46, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v46, v129 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v46, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v46, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v47, v140 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v47, v140 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v47, v140 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v47, v140 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v47, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v47, v140 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v47, v140 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v47, v140 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lphase0
.Ldone:
        // the result, token major
        v_lshlrev_b32 v152, 3, v4
        v_add_u32 v150, v149, v3
        v_mul_lo_u32 v150, s11, v150
        v_add_u32 v151, v148, v152
        v_add_u32 v150, v151, v150
        v_lshlrev_b32 v150, 2, v150
        global_store_dwordx4 v150, v[132:135], s[4:5]
        global_store_dwordx4 v150, v[136:139], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
