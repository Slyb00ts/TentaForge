// =============================================================================
// File: mlx_affine_q3_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 MLX affine 3-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q3_gemm_f16_t16_gfx1201_v1.s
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
        v_and_b32 v138, 1, v2
        v_lshlrev_b32 v136, 4, v138
        v_add_u32 v136, s17, v136
        v_lshrrev_b32 v137, 1, v2
        v_mul_u32_u24 v137, 16, v137
        v_add_u32 v137, s19, v137
        v_mov_b32 v130, 0x64006400
        v_mov_b32 v131, 0xe400e400
        v_mov_b32 v132, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v138, v136, v3
        v_lshrrev_b32 v139, s24, v138
        v_mul_lo_u32 v133, s23, v139
        v_and_b32 v139, s27, v138
        v_mul_lo_u32 v139, s29, v139
        v_add_u32 v133, v133, v139
        v_mul_u32_u24 v139, 24, v4
        v_add_u32 v133, v133, v139
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v138, 3, v4
        v_add_u32 v138, v3, v138
        v_and_b32 v138, 15, v138
        v_add_u32 v138, v136, v138
        v_lshrrev_b32 v139, s24, v138
        v_mul_lo_u32 v134, s23, v139
        v_and_b32 v139, s27, v138
        v_mul_lo_u32 v139, s29, v139
        v_add_u32 v134, v134, v139
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v140, 4, v1
        v_lshrrev_b32 v141, 4, v137
        v_add_u32 v138, 0, v141
        v_mul_lo_u32 v135, s20, v138
        v_add_u32 v135, v135, v140
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        s_mov_b32 s21, 0
        // **The step's loads are issued a step ahead.** A step is one round of loads
        // and one wait; with the next step's loads in flight while this one is spent,
        // the wait is for loads issued a whole step earlier.
        global_load_dwordx4 v[8:11], v133, s[30:31] offset:0
        global_load_dwordx2 v[12:13], v133, s[30:31] offset:16
        global_load_dwordx2 v[20:21], v134, s[32:33]
        global_load_dwordx2 v[22:23], v134, s[34:35]
        global_load_dwordx2 v[24:25], v134, s[36:37]
        global_load_dwordx2 v[26:27], v134, s[38:39]
        global_load_dwordx4 v[36:39], v135, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v135, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v135, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v135, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v135, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v135, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v135, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v135, s[8:9] offset:3584
        v_add_u32 v133, s26, v133
        v_add_u32 v134, s26, v134
        v_add_u32 v135, 4096, v135
.Lphase0:
        s_wait_alu 0xfffe
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast0
        global_load_dwordx4 v[14:17], v133, s[30:31] offset:0
        global_load_dwordx2 v[18:19], v133, s[30:31] offset:16
        global_load_dwordx2 v[28:29], v134, s[32:33]
        global_load_dwordx2 v[30:31], v134, s[34:35]
        global_load_dwordx2 v[32:33], v134, s[36:37]
        global_load_dwordx2 v[34:35], v134, s[38:39]
        global_load_dwordx4 v[68:71], v135, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v135, s[8:9] offset:512
        global_load_dwordx4 v[76:79], v135, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v135, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v135, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v135, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v135, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v135, s[8:9] offset:3584
        v_add_u32 v133, s26, v133
        v_add_u32 v134, s26, v134
        v_add_u32 v135, 4096, v135
        s_wait_loadcnt 0xe
        s_branch .Lready0
.Llast0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v8, 0, 3
        v_bfe_u32 v105, v8, 3, 3
        v_bfe_u32 v106, v8, 6, 3
        v_bfe_u32 v107, v8, 9, 3
        v_bfe_u32 v108, v8, 12, 3
        v_bfe_u32 v109, v8, 15, 3
        v_bfe_u32 v110, v8, 18, 3
        v_bfe_u32 v111, v8, 21, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v36, v132, 0
        v_dot2_f32_f16 v128, v37, v132, v128
        v_dot2_f32_f16 v128, v38, v132, v128
        v_dot2_f32_f16 v128, v39, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[36:39], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v8, 24, 3
        v_bfe_u32 v105, v8, 27, 3
        v_alignbit_b32 v106, v9, v8, 30
        v_and_b32 v106, 7, v106
        v_bfe_u32 v107, v9, 1, 3
        v_bfe_u32 v108, v9, 4, 3
        v_bfe_u32 v109, v9, 7, 3
        v_bfe_u32 v110, v9, 10, 3
        v_bfe_u32 v111, v9, 13, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v40, v132, v128
        v_dot2_f32_f16 v128, v41, v132, v128
        v_dot2_f32_f16 v128, v42, v132, v128
        v_dot2_f32_f16 v128, v43, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[40:43], v[112:119]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v20, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v20, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v20, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v20, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v20, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v20, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v20, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v20, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v21, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v21, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v21, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v21, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v21, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v21, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v21, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v21, v128 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v9, 16, 3
        v_bfe_u32 v105, v9, 19, 3
        v_bfe_u32 v106, v9, 22, 3
        v_bfe_u32 v107, v9, 25, 3
        v_bfe_u32 v108, v9, 28, 3
        v_alignbit_b32 v109, v10, v9, 31
        v_and_b32 v109, 7, v109
        v_bfe_u32 v110, v10, 2, 3
        v_bfe_u32 v111, v10, 5, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v44, v132, 0
        v_dot2_f32_f16 v128, v45, v132, v128
        v_dot2_f32_f16 v128, v46, v132, v128
        v_dot2_f32_f16 v128, v47, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[44:47], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v44, v132, v128
        v_dot2_f32_f16 v128, v45, v132, v128
        v_dot2_f32_f16 v128, v46, v132, v128
        v_dot2_f32_f16 v128, v47, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[44:47], v[112:119]
.Ljoin0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v10, 8, 3
        v_bfe_u32 v105, v10, 11, 3
        v_bfe_u32 v106, v10, 14, 3
        v_bfe_u32 v107, v10, 17, 3
        v_bfe_u32 v108, v10, 20, 3
        v_bfe_u32 v109, v10, 23, 3
        v_bfe_u32 v110, v10, 26, 3
        v_bfe_u32 v111, v10, 29, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v48, v132, v128
        v_dot2_f32_f16 v128, v49, v132, v128
        v_dot2_f32_f16 v128, v50, v132, v128
        v_dot2_f32_f16 v128, v51, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[48:51], v[112:119]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v22, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v22, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v22, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v22, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v22, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v22, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v22, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v22, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v23, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v23, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v23, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v23, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v23, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v23, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v23, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v23, v128 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v11, 0, 3
        v_bfe_u32 v105, v11, 3, 3
        v_bfe_u32 v106, v11, 6, 3
        v_bfe_u32 v107, v11, 9, 3
        v_bfe_u32 v108, v11, 12, 3
        v_bfe_u32 v109, v11, 15, 3
        v_bfe_u32 v110, v11, 18, 3
        v_bfe_u32 v111, v11, 21, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v52, v132, 0
        v_dot2_f32_f16 v128, v53, v132, v128
        v_dot2_f32_f16 v128, v54, v132, v128
        v_dot2_f32_f16 v128, v55, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[52:55], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v52, v132, v128
        v_dot2_f32_f16 v128, v53, v132, v128
        v_dot2_f32_f16 v128, v54, v132, v128
        v_dot2_f32_f16 v128, v55, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[52:55], v[112:119]
.Ljoin0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v11, 24, 3
        v_bfe_u32 v105, v11, 27, 3
        v_alignbit_b32 v106, v12, v11, 30
        v_and_b32 v106, 7, v106
        v_bfe_u32 v107, v12, 1, 3
        v_bfe_u32 v108, v12, 4, 3
        v_bfe_u32 v109, v12, 7, 3
        v_bfe_u32 v110, v12, 10, 3
        v_bfe_u32 v111, v12, 13, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v56, v132, v128
        v_dot2_f32_f16 v128, v57, v132, v128
        v_dot2_f32_f16 v128, v58, v132, v128
        v_dot2_f32_f16 v128, v59, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[56:59], v[112:119]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v24, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v24, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v24, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v24, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v24, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v24, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v24, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v24, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v25, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v25, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v25, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v25, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v25, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v25, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v25, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v25, v128 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v12, 16, 3
        v_bfe_u32 v105, v12, 19, 3
        v_bfe_u32 v106, v12, 22, 3
        v_bfe_u32 v107, v12, 25, 3
        v_bfe_u32 v108, v12, 28, 3
        v_alignbit_b32 v109, v13, v12, 31
        v_and_b32 v109, 7, v109
        v_bfe_u32 v110, v13, 2, 3
        v_bfe_u32 v111, v13, 5, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v60, v132, 0
        v_dot2_f32_f16 v128, v61, v132, v128
        v_dot2_f32_f16 v128, v62, v132, v128
        v_dot2_f32_f16 v128, v63, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[60:63], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v60, v132, v128
        v_dot2_f32_f16 v128, v61, v132, v128
        v_dot2_f32_f16 v128, v62, v132, v128
        v_dot2_f32_f16 v128, v63, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[60:63], v[112:119]
.Ljoin0_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v13, 8, 3
        v_bfe_u32 v105, v13, 11, 3
        v_bfe_u32 v106, v13, 14, 3
        v_bfe_u32 v107, v13, 17, 3
        v_bfe_u32 v108, v13, 20, 3
        v_bfe_u32 v109, v13, 23, 3
        v_bfe_u32 v110, v13, 26, 3
        v_bfe_u32 v111, v13, 29, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v64, v132, v128
        v_dot2_f32_f16 v128, v65, v132, v128
        v_dot2_f32_f16 v128, v66, v132, v128
        v_dot2_f32_f16 v128, v67, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[64:67], v[112:119]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v26, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v26, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v26, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v26, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v26, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v26, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v26, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v26, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v27, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v27, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v27, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v27, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v27, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v27, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v27, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v27, v128 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Ldone
.Lphase1:
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast1
        global_load_dwordx4 v[8:11], v133, s[30:31] offset:0
        global_load_dwordx2 v[12:13], v133, s[30:31] offset:16
        global_load_dwordx2 v[20:21], v134, s[32:33]
        global_load_dwordx2 v[22:23], v134, s[34:35]
        global_load_dwordx2 v[24:25], v134, s[36:37]
        global_load_dwordx2 v[26:27], v134, s[38:39]
        global_load_dwordx4 v[36:39], v135, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v135, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v135, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v135, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v135, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v135, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v135, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v135, s[8:9] offset:3584
        v_add_u32 v133, s26, v133
        v_add_u32 v134, s26, v134
        v_add_u32 v135, 4096, v135
        s_wait_loadcnt 0xe
        s_branch .Lready1
.Llast1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v14, 0, 3
        v_bfe_u32 v105, v14, 3, 3
        v_bfe_u32 v106, v14, 6, 3
        v_bfe_u32 v107, v14, 9, 3
        v_bfe_u32 v108, v14, 12, 3
        v_bfe_u32 v109, v14, 15, 3
        v_bfe_u32 v110, v14, 18, 3
        v_bfe_u32 v111, v14, 21, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v68, v132, 0
        v_dot2_f32_f16 v128, v69, v132, v128
        v_dot2_f32_f16 v128, v70, v132, v128
        v_dot2_f32_f16 v128, v71, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[68:71], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v14, 24, 3
        v_bfe_u32 v105, v14, 27, 3
        v_alignbit_b32 v106, v15, v14, 30
        v_and_b32 v106, 7, v106
        v_bfe_u32 v107, v15, 1, 3
        v_bfe_u32 v108, v15, 4, 3
        v_bfe_u32 v109, v15, 7, 3
        v_bfe_u32 v110, v15, 10, 3
        v_bfe_u32 v111, v15, 13, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v72, v132, v128
        v_dot2_f32_f16 v128, v73, v132, v128
        v_dot2_f32_f16 v128, v74, v132, v128
        v_dot2_f32_f16 v128, v75, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[72:75], v[112:119]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v28, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v28, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v28, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v28, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v28, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v28, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v28, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v28, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v29, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v29, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v29, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v29, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v29, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v29, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v29, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v29, v128 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v15, 16, 3
        v_bfe_u32 v105, v15, 19, 3
        v_bfe_u32 v106, v15, 22, 3
        v_bfe_u32 v107, v15, 25, 3
        v_bfe_u32 v108, v15, 28, 3
        v_alignbit_b32 v109, v16, v15, 31
        v_and_b32 v109, 7, v109
        v_bfe_u32 v110, v16, 2, 3
        v_bfe_u32 v111, v16, 5, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v76, v132, 0
        v_dot2_f32_f16 v128, v77, v132, v128
        v_dot2_f32_f16 v128, v78, v132, v128
        v_dot2_f32_f16 v128, v79, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[76:79], 0
        s_branch .Ljoin1_1
.Lcarry1_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v76, v132, v128
        v_dot2_f32_f16 v128, v77, v132, v128
        v_dot2_f32_f16 v128, v78, v132, v128
        v_dot2_f32_f16 v128, v79, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[76:79], v[112:119]
.Ljoin1_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v16, 8, 3
        v_bfe_u32 v105, v16, 11, 3
        v_bfe_u32 v106, v16, 14, 3
        v_bfe_u32 v107, v16, 17, 3
        v_bfe_u32 v108, v16, 20, 3
        v_bfe_u32 v109, v16, 23, 3
        v_bfe_u32 v110, v16, 26, 3
        v_bfe_u32 v111, v16, 29, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v80, v132, v128
        v_dot2_f32_f16 v128, v81, v132, v128
        v_dot2_f32_f16 v128, v82, v132, v128
        v_dot2_f32_f16 v128, v83, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[80:83], v[112:119]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v30, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v30, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v30, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v30, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v30, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v30, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v30, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v30, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v31, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v31, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v31, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v31, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v31, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v31, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v31, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v31, v128 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v17, 0, 3
        v_bfe_u32 v105, v17, 3, 3
        v_bfe_u32 v106, v17, 6, 3
        v_bfe_u32 v107, v17, 9, 3
        v_bfe_u32 v108, v17, 12, 3
        v_bfe_u32 v109, v17, 15, 3
        v_bfe_u32 v110, v17, 18, 3
        v_bfe_u32 v111, v17, 21, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v84, v132, 0
        v_dot2_f32_f16 v128, v85, v132, v128
        v_dot2_f32_f16 v128, v86, v132, v128
        v_dot2_f32_f16 v128, v87, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[84:87], 0
        s_branch .Ljoin1_2
.Lcarry1_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v84, v132, v128
        v_dot2_f32_f16 v128, v85, v132, v128
        v_dot2_f32_f16 v128, v86, v132, v128
        v_dot2_f32_f16 v128, v87, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[84:87], v[112:119]
.Ljoin1_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v17, 24, 3
        v_bfe_u32 v105, v17, 27, 3
        v_alignbit_b32 v106, v18, v17, 30
        v_and_b32 v106, 7, v106
        v_bfe_u32 v107, v18, 1, 3
        v_bfe_u32 v108, v18, 4, 3
        v_bfe_u32 v109, v18, 7, 3
        v_bfe_u32 v110, v18, 10, 3
        v_bfe_u32 v111, v18, 13, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v88, v132, v128
        v_dot2_f32_f16 v128, v89, v132, v128
        v_dot2_f32_f16 v128, v90, v132, v128
        v_dot2_f32_f16 v128, v91, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[88:91], v[112:119]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v32, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v32, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v32, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v32, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v32, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v32, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v32, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v32, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v33, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v33, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v33, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v33, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v33, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v33, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v33, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v33, v128 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v18, 16, 3
        v_bfe_u32 v105, v18, 19, 3
        v_bfe_u32 v106, v18, 22, 3
        v_bfe_u32 v107, v18, 25, 3
        v_bfe_u32 v108, v18, 28, 3
        v_alignbit_b32 v109, v19, v18, 31
        v_and_b32 v109, 7, v109
        v_bfe_u32 v110, v19, 2, 3
        v_bfe_u32 v111, v19, 5, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v92, v132, 0
        v_dot2_f32_f16 v128, v93, v132, v128
        v_dot2_f32_f16 v128, v94, v132, v128
        v_dot2_f32_f16 v128, v95, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[92:95], 0
        s_branch .Ljoin1_3
.Lcarry1_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v92, v132, v128
        v_dot2_f32_f16 v128, v93, v132, v128
        v_dot2_f32_f16 v128, v94, v132, v128
        v_dot2_f32_f16 v128, v95, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[92:95], v[112:119]
.Ljoin1_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v104, v19, 8, 3
        v_bfe_u32 v105, v19, 11, 3
        v_bfe_u32 v106, v19, 14, 3
        v_bfe_u32 v107, v19, 17, 3
        v_bfe_u32 v108, v19, 20, 3
        v_bfe_u32 v109, v19, 23, 3
        v_bfe_u32 v110, v19, 26, 3
        v_bfe_u32 v111, v19, 29, 3
        v_lshl_or_b32 v100, v106, 16, v104
        v_or_b32 v100, v130, v100
        v_lshl_or_b32 v101, v107, 16, v105
        v_or_b32 v101, v130, v101
        v_lshl_or_b32 v102, v110, 16, v108
        v_or_b32 v102, v130, v102
        v_lshl_or_b32 v103, v111, 16, v109
        v_or_b32 v103, v130, v103
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v100, v100, v131
        v_pk_add_f16 v101, v101, v131
        v_pk_add_f16 v102, v102, v131
        v_pk_add_f16 v103, v103, v131
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v128, v96, v132, v128
        v_dot2_f32_f16 v128, v97, v132, v128
        v_dot2_f32_f16 v128, v98, v132, v128
        v_dot2_f32_f16 v128, v99, v132, v128
        v_wmma_f32_16x16x16_f16 v[112:119], v[100:103], v[96:99], v[112:119]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v129, v128, s40, s41
        v_add_f32 v128, v128, v129
        v_fmac_f32_dpp v120, v34, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v34, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v34, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v34, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v34, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v34, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v34, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v34, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v35, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v35, v128 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v35, v128 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v35, v128 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v35, v128 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v35, v128 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v35, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v35, v128 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lphase0
.Ldone:
        // the result, token major
        v_lshlrev_b32 v140, 3, v4
        v_add_u32 v138, v137, v3
        v_mul_lo_u32 v138, s11, v138
        v_add_u32 v139, v136, v140
        v_add_u32 v138, v139, v138
        v_lshlrev_b32 v138, 2, v138
        global_store_dwordx4 v138, v[120:123], s[4:5]
        global_store_dwordx4 v138, v[124:127], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
