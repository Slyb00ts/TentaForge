// =============================================================================
// File: mlx_affine_q8_gemm_f16_t1c_gfx1201_v1.s
// Description: gfx1201 MLX affine 8-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q8_gemm_f16_t1c_gfx1201_v1.s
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
        v_and_b32 v158, 1, v2
        v_lshlrev_b32 v156, 4, v158
        v_add_u32 v156, s17, v156
        v_lshrrev_b32 v157, 1, v2
        v_mul_u32_u24 v157, 16, v157
        v_add_u32 v157, s19, v157
        v_mov_b32 v150, 0x64006400
        v_mov_b32 v151, 0xe400e400
        v_mov_b32 v152, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v158, v156, v3
        v_lshrrev_b32 v159, s24, v158
        v_mul_lo_u32 v153, s23, v159
        v_and_b32 v159, s27, v158
        v_mul_lo_u32 v159, s29, v159
        v_add_u32 v153, v153, v159
        v_mul_u32_u24 v159, 64, v4
        v_add_u32 v153, v153, v159
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v158, 3, v4
        v_add_u32 v158, v3, v158
        v_and_b32 v158, 15, v158
        v_add_u32 v158, v156, v158
        v_lshrrev_b32 v159, s24, v158
        v_mul_lo_u32 v154, s23, v159
        v_and_b32 v159, s27, v158
        v_mul_lo_u32 v159, s29, v159
        v_add_u32 v154, v154, v159
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        // Token zero's: every lane of a half reads lane 16 * half's bytes.
        v_lshlrev_b32 v160, 8, v4
        v_lshrrev_b32 v161, 4, v157
        v_add_u32 v158, 0, v161
        v_mul_lo_u32 v155, s20, v158
        v_add_u32 v155, v155, v160
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_mov_b32 v144, 0
        v_mov_b32 v145, 0
        v_mov_b32 v146, 0
        v_mov_b32 v147, 0
        s_mov_b32 s21, 0
        // **The step's loads are issued a step ahead.** A step is one round of loads
        // and one wait; with the next step's loads in flight while this one is spent,
        // the wait is for loads issued a whole step earlier.
        global_load_dwordx4 v[8:11], v153, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v153, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v153, s[30:31] offset:32
        global_load_dwordx4 v[20:23], v153, s[30:31] offset:48
        global_load_dwordx2 v[40:41], v154, s[32:33]
        global_load_dwordx2 v[42:43], v154, s[34:35]
        global_load_dwordx2 v[44:45], v154, s[36:37]
        global_load_dwordx2 v[46:47], v154, s[38:39]
        global_load_dwordx4 v[56:59], v155, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v155, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v155, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v155, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v155, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v155, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v155, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v155, s[8:9] offset:3584
        v_add_u32 v153, s26, v153
        v_add_u32 v154, s26, v154
        v_add_u32 v155, 4096, v155
.Lphase0:
        s_wait_alu 0xfffe
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast0
        global_load_dwordx4 v[24:27], v153, s[30:31] offset:0
        global_load_dwordx4 v[28:31], v153, s[30:31] offset:16
        global_load_dwordx4 v[32:35], v153, s[30:31] offset:32
        global_load_dwordx4 v[36:39], v153, s[30:31] offset:48
        global_load_dwordx2 v[48:49], v154, s[32:33]
        global_load_dwordx2 v[50:51], v154, s[34:35]
        global_load_dwordx2 v[52:53], v154, s[36:37]
        global_load_dwordx2 v[54:55], v154, s[38:39]
        global_load_dwordx4 v[88:91], v155, s[8:9] offset:0
        global_load_dwordx4 v[92:95], v155, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v155, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v155, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v155, s[8:9] offset:2048
        global_load_dwordx4 v[108:111], v155, s[8:9] offset:2560
        global_load_dwordx4 v[112:115], v155, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v155, s[8:9] offset:3584
        v_add_u32 v153, s26, v153
        v_add_u32 v154, s26, v154
        v_add_u32 v155, 4096, v155
        s_wait_loadcnt 0x10
        s_branch .Lready0
.Llast0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready0:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v8, s22, v150
        v_lshrrev_b32 v124, 8, v8
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v9, s22, v150
        v_lshrrev_b32 v125, 8, v9
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v56, v152, 0
        v_dot2_f32_f16 v148, v57, v152, v148
        v_dot2_f32_f16 v148, v58, v152, v148
        v_dot2_f32_f16 v148, v59, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[56:59], 0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v10, s22, v150
        v_lshrrev_b32 v124, 8, v10
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v11, s22, v150
        v_lshrrev_b32 v125, 8, v11
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v60, v152, v148
        v_dot2_f32_f16 v148, v61, v152, v148
        v_dot2_f32_f16 v148, v62, v152, v148
        v_dot2_f32_f16 v148, v63, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[60:63], v[132:139]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v40, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v40, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v40, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v40, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v40, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v40, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v40, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v40, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v41, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v41, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v41, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v41, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v41, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v41, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v41, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v41, v148 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v12, s22, v150
        v_lshrrev_b32 v124, 8, v12
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v13, s22, v150
        v_lshrrev_b32 v125, 8, v13
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v64, v152, 0
        v_dot2_f32_f16 v148, v65, v152, v148
        v_dot2_f32_f16 v148, v66, v152, v148
        v_dot2_f32_f16 v148, v67, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[64:67], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v64, v152, v148
        v_dot2_f32_f16 v148, v65, v152, v148
        v_dot2_f32_f16 v148, v66, v152, v148
        v_dot2_f32_f16 v148, v67, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[64:67], v[132:139]
.Ljoin0_1:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v14, s22, v150
        v_lshrrev_b32 v124, 8, v14
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v15, s22, v150
        v_lshrrev_b32 v125, 8, v15
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v68, v152, v148
        v_dot2_f32_f16 v148, v69, v152, v148
        v_dot2_f32_f16 v148, v70, v152, v148
        v_dot2_f32_f16 v148, v71, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[68:71], v[132:139]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v42, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v42, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v42, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v42, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v42, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v42, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v42, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v42, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v43, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v43, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v43, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v43, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v43, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v43, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v43, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v43, v148 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v16, s22, v150
        v_lshrrev_b32 v124, 8, v16
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v17, s22, v150
        v_lshrrev_b32 v125, 8, v17
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v72, v152, 0
        v_dot2_f32_f16 v148, v73, v152, v148
        v_dot2_f32_f16 v148, v74, v152, v148
        v_dot2_f32_f16 v148, v75, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[72:75], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v72, v152, v148
        v_dot2_f32_f16 v148, v73, v152, v148
        v_dot2_f32_f16 v148, v74, v152, v148
        v_dot2_f32_f16 v148, v75, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[72:75], v[132:139]
.Ljoin0_2:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v18, s22, v150
        v_lshrrev_b32 v124, 8, v18
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v19, s22, v150
        v_lshrrev_b32 v125, 8, v19
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v76, v152, v148
        v_dot2_f32_f16 v148, v77, v152, v148
        v_dot2_f32_f16 v148, v78, v152, v148
        v_dot2_f32_f16 v148, v79, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[76:79], v[132:139]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v44, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v44, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v44, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v44, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v44, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v44, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v44, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v44, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v45, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v45, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v45, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v45, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v45, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v45, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v45, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v45, v148 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v20, s22, v150
        v_lshrrev_b32 v124, 8, v20
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v21, s22, v150
        v_lshrrev_b32 v125, 8, v21
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v80, v152, 0
        v_dot2_f32_f16 v148, v81, v152, v148
        v_dot2_f32_f16 v148, v82, v152, v148
        v_dot2_f32_f16 v148, v83, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[80:83], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v80, v152, v148
        v_dot2_f32_f16 v148, v81, v152, v148
        v_dot2_f32_f16 v148, v82, v152, v148
        v_dot2_f32_f16 v148, v83, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[80:83], v[132:139]
.Ljoin0_3:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v22, s22, v150
        v_lshrrev_b32 v124, 8, v22
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v23, s22, v150
        v_lshrrev_b32 v125, 8, v23
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v84, v152, v148
        v_dot2_f32_f16 v148, v85, v152, v148
        v_dot2_f32_f16 v148, v86, v152, v148
        v_dot2_f32_f16 v148, v87, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[84:87], v[132:139]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v46, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v46, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v46, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v46, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v46, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v46, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v46, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v46, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v47, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v47, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v47, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v47, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v47, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v47, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v47, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v47, v148 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Ldone
.Lphase1:
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast1
        global_load_dwordx4 v[8:11], v153, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v153, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v153, s[30:31] offset:32
        global_load_dwordx4 v[20:23], v153, s[30:31] offset:48
        global_load_dwordx2 v[40:41], v154, s[32:33]
        global_load_dwordx2 v[42:43], v154, s[34:35]
        global_load_dwordx2 v[44:45], v154, s[36:37]
        global_load_dwordx2 v[46:47], v154, s[38:39]
        global_load_dwordx4 v[56:59], v155, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v155, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v155, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v155, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v155, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v155, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v155, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v155, s[8:9] offset:3584
        v_add_u32 v153, s26, v153
        v_add_u32 v154, s26, v154
        v_add_u32 v155, 4096, v155
        s_wait_loadcnt 0x10
        s_branch .Lready1
.Llast1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready1:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v24, s22, v150
        v_lshrrev_b32 v124, 8, v24
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v25, s22, v150
        v_lshrrev_b32 v125, 8, v25
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v88, v152, 0
        v_dot2_f32_f16 v148, v89, v152, v148
        v_dot2_f32_f16 v148, v90, v152, v148
        v_dot2_f32_f16 v148, v91, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[88:91], 0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v26, s22, v150
        v_lshrrev_b32 v124, 8, v26
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v27, s22, v150
        v_lshrrev_b32 v125, 8, v27
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v92, v152, v148
        v_dot2_f32_f16 v148, v93, v152, v148
        v_dot2_f32_f16 v148, v94, v152, v148
        v_dot2_f32_f16 v148, v95, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[92:95], v[132:139]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v48, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v48, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v48, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v48, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v48, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v48, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v48, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v48, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v49, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v49, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v49, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v49, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v49, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v49, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v49, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v49, v148 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_0:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v28, s22, v150
        v_lshrrev_b32 v124, 8, v28
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v29, s22, v150
        v_lshrrev_b32 v125, 8, v29
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v96, v152, 0
        v_dot2_f32_f16 v148, v97, v152, v148
        v_dot2_f32_f16 v148, v98, v152, v148
        v_dot2_f32_f16 v148, v99, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[96:99], 0
        s_branch .Ljoin1_1
.Lcarry1_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v96, v152, v148
        v_dot2_f32_f16 v148, v97, v152, v148
        v_dot2_f32_f16 v148, v98, v152, v148
        v_dot2_f32_f16 v148, v99, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[96:99], v[132:139]
.Ljoin1_1:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v30, s22, v150
        v_lshrrev_b32 v124, 8, v30
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v31, s22, v150
        v_lshrrev_b32 v125, 8, v31
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v100, v152, v148
        v_dot2_f32_f16 v148, v101, v152, v148
        v_dot2_f32_f16 v148, v102, v152, v148
        v_dot2_f32_f16 v148, v103, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[100:103], v[132:139]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v50, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v50, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v50, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v50, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v50, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v50, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v50, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v50, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v51, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v51, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v51, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v51, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v51, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v51, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v51, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v51, v148 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_1:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v32, s22, v150
        v_lshrrev_b32 v124, 8, v32
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v33, s22, v150
        v_lshrrev_b32 v125, 8, v33
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v104, v152, 0
        v_dot2_f32_f16 v148, v105, v152, v148
        v_dot2_f32_f16 v148, v106, v152, v148
        v_dot2_f32_f16 v148, v107, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[104:107], 0
        s_branch .Ljoin1_2
.Lcarry1_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v104, v152, v148
        v_dot2_f32_f16 v148, v105, v152, v148
        v_dot2_f32_f16 v148, v106, v152, v148
        v_dot2_f32_f16 v148, v107, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[104:107], v[132:139]
.Ljoin1_2:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v34, s22, v150
        v_lshrrev_b32 v124, 8, v34
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v35, s22, v150
        v_lshrrev_b32 v125, 8, v35
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v108, v152, v148
        v_dot2_f32_f16 v148, v109, v152, v148
        v_dot2_f32_f16 v148, v110, v152, v148
        v_dot2_f32_f16 v148, v111, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[108:111], v[132:139]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v52, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v52, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v52, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v52, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v52, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v52, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v52, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v52, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v53, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v53, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v53, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v53, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v53, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v53, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v53, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v53, v148 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_2:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v36, s22, v150
        v_lshrrev_b32 v124, 8, v36
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v37, s22, v150
        v_lshrrev_b32 v125, 8, v37
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v112, v152, 0
        v_dot2_f32_f16 v148, v113, v152, v148
        v_dot2_f32_f16 v148, v114, v152, v148
        v_dot2_f32_f16 v148, v115, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[112:115], 0
        s_branch .Ljoin1_3
.Lcarry1_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v112, v152, v148
        v_dot2_f32_f16 v148, v113, v152, v148
        v_dot2_f32_f16 v148, v114, v152, v148
        v_dot2_f32_f16 v148, v115, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[112:115], v[132:139]
.Ljoin1_3:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v120, v38, s22, v150
        v_lshrrev_b32 v124, 8, v38
        v_and_or_b32 v121, v124, s22, v150
        v_and_or_b32 v122, v39, s22, v150
        v_lshrrev_b32 v125, 8, v39
        v_and_or_b32 v123, v125, s22, v150
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v120, v120, v151
        v_pk_add_f16 v121, v121, v151
        v_pk_add_f16 v122, v122, v151
        v_pk_add_f16 v123, v123, v151
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v148, v116, v152, v148
        v_dot2_f32_f16 v148, v117, v152, v148
        v_dot2_f32_f16 v148, v118, v152, v148
        v_dot2_f32_f16 v148, v119, v152, v148
        v_wmma_f32_16x16x16_f16 v[132:139], v[120:123], v[116:119], v[132:139]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_fmac_f32_dpp v140, v54, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v54, v133 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v54, v134 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v54, v135 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v54, v136 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v54, v137 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v54, v138 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v54, v139 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v55, v148 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v55, v148 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v55, v148 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v55, v148 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v55, v148 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v55, v148 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v55, v148 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v55, v148 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lphase0
.Ldone:
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v160, 3, v4
        v_add_u32 v158, v157, v3
        v_mul_lo_u32 v158, s11, v158
        v_add_u32 v159, v156, v160
        v_add_u32 v158, v159, v158
        v_lshlrev_b32 v158, 2, v158
        global_store_dwordx4 v158, v[140:143], s[4:5]
        global_store_dwordx4 v158, v[144:147], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
