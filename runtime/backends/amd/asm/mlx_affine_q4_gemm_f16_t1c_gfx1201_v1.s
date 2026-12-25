// =============================================================================
// File: mlx_affine_q4_gemm_f16_t1c_gfx1201_v1.s
// Description: gfx1201 MLX affine 4-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q4_gemm_f16_t1c_gfx1201_v1.s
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
        s_add_u32 s29, s28, 64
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
        v_and_b32 v142, 1, v2
        v_lshlrev_b32 v140, 4, v142
        v_add_u32 v140, s17, v140
        v_lshrrev_b32 v141, 1, v2
        v_mul_u32_u24 v141, 16, v141
        v_add_u32 v141, s19, v141
        v_mov_b32 v134, 0x64006400
        v_mov_b32 v135, 0xe400e400
        v_mov_b32 v136, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v142, v140, v3
        v_lshrrev_b32 v143, s24, v142
        v_mul_lo_u32 v137, s23, v143
        v_and_b32 v143, s27, v142
        v_mul_lo_u32 v143, s29, v143
        v_add_u32 v137, v137, v143
        v_mul_u32_u24 v143, 32, v4
        v_add_u32 v137, v137, v143
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v142, 3, v4
        v_add_u32 v142, v3, v142
        v_and_b32 v142, 15, v142
        v_add_u32 v142, v140, v142
        v_lshrrev_b32 v143, s24, v142
        v_mul_lo_u32 v138, s23, v143
        v_and_b32 v143, s27, v142
        v_mul_lo_u32 v143, s29, v143
        v_add_u32 v138, v138, v143
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        // Token zero's: every lane of a half reads lane 16 * half's bytes.
        v_lshlrev_b32 v144, 8, v4
        v_lshrrev_b32 v145, 4, v141
        v_add_u32 v142, 0, v145
        v_mul_lo_u32 v139, s20, v142
        v_add_u32 v139, v139, v144
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        s_mov_b32 s21, 0
        // **The step's loads are issued a step ahead.** A step is one round of loads
        // and one wait; with the next step's loads in flight while this one is spent,
        // the wait is for loads issued a whole step earlier.
        global_load_dwordx4 v[8:11], v137, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v137, s[30:31] offset:16
        global_load_dwordx2 v[24:25], v138, s[32:33]
        global_load_dwordx2 v[26:27], v138, s[34:35]
        global_load_dwordx2 v[28:29], v138, s[36:37]
        global_load_dwordx2 v[30:31], v138, s[38:39]
        global_load_dwordx4 v[40:43], v139, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v139, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v139, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v139, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v139, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v139, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v139, s[8:9] offset:3584
        v_add_u32 v137, s26, v137
        v_add_u32 v138, s26, v138
        v_add_u32 v139, 4096, v139
.Lphase0:
        s_wait_alu 0xfffe
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast0
        global_load_dwordx4 v[16:19], v137, s[30:31] offset:0
        global_load_dwordx4 v[20:23], v137, s[30:31] offset:16
        global_load_dwordx2 v[32:33], v138, s[32:33]
        global_load_dwordx2 v[34:35], v138, s[34:35]
        global_load_dwordx2 v[36:37], v138, s[36:37]
        global_load_dwordx2 v[38:39], v138, s[38:39]
        global_load_dwordx4 v[72:75], v139, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v139, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v139, s[8:9] offset:1024
        global_load_dwordx4 v[84:87], v139, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v139, s[8:9] offset:2048
        global_load_dwordx4 v[92:95], v139, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v139, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v139, s[8:9] offset:3584
        v_add_u32 v137, s26, v137
        v_add_u32 v138, s26, v138
        v_add_u32 v139, 4096, v139
        s_wait_loadcnt 0xe
        s_branch .Lready0
.Llast0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready0:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v8
        v_lshrrev_b32 v109, 4, v8
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v40, v136, 0
        v_dot2_f32_f16 v132, v41, v136, v132
        v_dot2_f32_f16 v132, v42, v136, v132
        v_dot2_f32_f16 v132, v43, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[40:43], 0
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v9
        v_lshrrev_b32 v109, 4, v9
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v44, v136, v132
        v_dot2_f32_f16 v132, v45, v136, v132
        v_dot2_f32_f16 v132, v46, v136, v132
        v_dot2_f32_f16 v132, v47, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[44:47], v[116:123]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v24, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v24, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v24, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v24, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v24, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v24, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v24, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v24, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v25, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v25, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v25, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v25, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v25, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v25, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v25, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v25, v132 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v10
        v_lshrrev_b32 v109, 4, v10
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v48, v136, 0
        v_dot2_f32_f16 v132, v49, v136, v132
        v_dot2_f32_f16 v132, v50, v136, v132
        v_dot2_f32_f16 v132, v51, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[48:51], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v48, v136, v132
        v_dot2_f32_f16 v132, v49, v136, v132
        v_dot2_f32_f16 v132, v50, v136, v132
        v_dot2_f32_f16 v132, v51, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[48:51], v[116:123]
.Ljoin0_1:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v11
        v_lshrrev_b32 v109, 4, v11
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v52, v136, v132
        v_dot2_f32_f16 v132, v53, v136, v132
        v_dot2_f32_f16 v132, v54, v136, v132
        v_dot2_f32_f16 v132, v55, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[52:55], v[116:123]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v26, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v26, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v26, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v26, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v26, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v26, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v26, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v26, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v27, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v27, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v27, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v27, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v27, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v27, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v27, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v27, v132 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v12
        v_lshrrev_b32 v109, 4, v12
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v56, v136, 0
        v_dot2_f32_f16 v132, v57, v136, v132
        v_dot2_f32_f16 v132, v58, v136, v132
        v_dot2_f32_f16 v132, v59, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[56:59], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v56, v136, v132
        v_dot2_f32_f16 v132, v57, v136, v132
        v_dot2_f32_f16 v132, v58, v136, v132
        v_dot2_f32_f16 v132, v59, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[56:59], v[116:123]
.Ljoin0_2:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v13
        v_lshrrev_b32 v109, 4, v13
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v60, v136, v132
        v_dot2_f32_f16 v132, v61, v136, v132
        v_dot2_f32_f16 v132, v62, v136, v132
        v_dot2_f32_f16 v132, v63, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[60:63], v[116:123]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v28, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v28, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v28, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v28, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v28, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v28, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v28, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v28, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v29, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v29, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v29, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v29, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v29, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v29, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v29, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v29, v132 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v14
        v_lshrrev_b32 v109, 4, v14
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v64, v136, 0
        v_dot2_f32_f16 v132, v65, v136, v132
        v_dot2_f32_f16 v132, v66, v136, v132
        v_dot2_f32_f16 v132, v67, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[64:67], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v64, v136, v132
        v_dot2_f32_f16 v132, v65, v136, v132
        v_dot2_f32_f16 v132, v66, v136, v132
        v_dot2_f32_f16 v132, v67, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[64:67], v[116:123]
.Ljoin0_3:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v15
        v_lshrrev_b32 v109, 4, v15
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v68, v136, v132
        v_dot2_f32_f16 v132, v69, v136, v132
        v_dot2_f32_f16 v132, v70, v136, v132
        v_dot2_f32_f16 v132, v71, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[68:71], v[116:123]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v30, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v30, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v30, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v30, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v30, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v30, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v30, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v30, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v31, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v31, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v31, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v31, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v31, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v31, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v31, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v31, v132 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Ldone
.Lphase1:
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast1
        global_load_dwordx4 v[8:11], v137, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v137, s[30:31] offset:16
        global_load_dwordx2 v[24:25], v138, s[32:33]
        global_load_dwordx2 v[26:27], v138, s[34:35]
        global_load_dwordx2 v[28:29], v138, s[36:37]
        global_load_dwordx2 v[30:31], v138, s[38:39]
        global_load_dwordx4 v[40:43], v139, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v139, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v139, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v139, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v139, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v139, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v139, s[8:9] offset:3584
        v_add_u32 v137, s26, v137
        v_add_u32 v138, s26, v138
        v_add_u32 v139, 4096, v139
        s_wait_loadcnt 0xe
        s_branch .Lready1
.Llast1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready1:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v16
        v_lshrrev_b32 v109, 4, v16
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v72, v136, 0
        v_dot2_f32_f16 v132, v73, v136, v132
        v_dot2_f32_f16 v132, v74, v136, v132
        v_dot2_f32_f16 v132, v75, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[72:75], 0
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v17
        v_lshrrev_b32 v109, 4, v17
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v76, v136, v132
        v_dot2_f32_f16 v132, v77, v136, v132
        v_dot2_f32_f16 v132, v78, v136, v132
        v_dot2_f32_f16 v132, v79, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[76:79], v[116:123]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v32, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v32, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v32, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v32, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v32, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v32, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v32, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v32, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v33, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v33, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v33, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v33, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v33, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v33, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v33, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v33, v132 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_0:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v18
        v_lshrrev_b32 v109, 4, v18
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v80, v136, 0
        v_dot2_f32_f16 v132, v81, v136, v132
        v_dot2_f32_f16 v132, v82, v136, v132
        v_dot2_f32_f16 v132, v83, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[80:83], 0
        s_branch .Ljoin1_1
.Lcarry1_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v80, v136, v132
        v_dot2_f32_f16 v132, v81, v136, v132
        v_dot2_f32_f16 v132, v82, v136, v132
        v_dot2_f32_f16 v132, v83, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[80:83], v[116:123]
.Ljoin1_1:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v19
        v_lshrrev_b32 v109, 4, v19
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v84, v136, v132
        v_dot2_f32_f16 v132, v85, v136, v132
        v_dot2_f32_f16 v132, v86, v136, v132
        v_dot2_f32_f16 v132, v87, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[84:87], v[116:123]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v34, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v34, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v34, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v34, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v34, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v34, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v34, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v34, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v35, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v35, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v35, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v35, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v35, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v35, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v35, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v35, v132 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_1:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v20
        v_lshrrev_b32 v109, 4, v20
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v88, v136, 0
        v_dot2_f32_f16 v132, v89, v136, v132
        v_dot2_f32_f16 v132, v90, v136, v132
        v_dot2_f32_f16 v132, v91, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[88:91], 0
        s_branch .Ljoin1_2
.Lcarry1_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v88, v136, v132
        v_dot2_f32_f16 v132, v89, v136, v132
        v_dot2_f32_f16 v132, v90, v136, v132
        v_dot2_f32_f16 v132, v91, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[88:91], v[116:123]
.Ljoin1_2:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v21
        v_lshrrev_b32 v109, 4, v21
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v92, v136, v132
        v_dot2_f32_f16 v132, v93, v136, v132
        v_dot2_f32_f16 v132, v94, v136, v132
        v_dot2_f32_f16 v132, v95, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[92:95], v[116:123]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v36, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v36, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v36, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v36, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v36, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v36, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v36, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v36, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v37, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v37, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v37, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v37, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v37, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v37, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v37, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v37, v132 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_2:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v22
        v_lshrrev_b32 v109, 4, v22
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v96, v136, 0
        v_dot2_f32_f16 v132, v97, v136, v132
        v_dot2_f32_f16 v132, v98, v136, v132
        v_dot2_f32_f16 v132, v99, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[96:99], 0
        s_branch .Ljoin1_3
.Lcarry1_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v96, v136, v132
        v_dot2_f32_f16 v132, v97, v136, v132
        v_dot2_f32_f16 v132, v98, v136, v132
        v_dot2_f32_f16 v132, v99, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[96:99], v[116:123]
.Ljoin1_3:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v108, 0x0f0f0f0f, v23
        v_lshrrev_b32 v109, 4, v23
        v_and_b32 v109, 0x0f0f0f0f, v109
        v_perm_b32 v104, v134, v108, 0x05010500
        v_perm_b32 v105, v134, v109, 0x05010500
        v_perm_b32 v106, v134, v108, 0x05030502
        v_perm_b32 v107, v134, v109, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v104, v104, v135
        v_pk_add_f16 v105, v105, v135
        v_pk_add_f16 v106, v106, v135
        v_pk_add_f16 v107, v107, v135
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v132, v100, v136, v132
        v_dot2_f32_f16 v132, v101, v136, v132
        v_dot2_f32_f16 v132, v102, v136, v132
        v_dot2_f32_f16 v132, v103, v136, v132
        v_wmma_f32_16x16x16_f16 v[116:123], v[104:107], v[100:103], v[116:123]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v133, v132, s40, s41
        v_add_f32 v132, v132, v133
        v_fmac_f32_dpp v124, v38, v116 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v38, v117 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v38, v118 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v38, v119 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v38, v120 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v38, v121 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v38, v122 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v38, v123 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v39, v132 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v39, v132 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v39, v132 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v39, v132 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v39, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v39, v132 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v39, v132 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v39, v132 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lphase0
.Ldone:
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v144, 3, v4
        v_add_u32 v142, v141, v3
        v_mul_lo_u32 v142, s11, v142
        v_add_u32 v143, v140, v144
        v_add_u32 v142, v143, v142
        v_lshlrev_b32 v142, 2, v142
        global_store_dwordx4 v142, v[124:127], s[4:5]
        global_store_dwordx4 v142, v[128:131], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
