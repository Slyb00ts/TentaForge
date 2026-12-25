// =============================================================================
// File: mlx_affine_q2_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 MLX affine 2-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q2_gemm_f16_t16_gfx1201_v1.s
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
        v_and_b32 v134, 1, v2
        v_lshlrev_b32 v132, 4, v134
        v_add_u32 v132, s17, v132
        v_lshrrev_b32 v133, 1, v2
        v_mul_u32_u24 v133, 16, v133
        v_add_u32 v133, s19, v133
        v_mov_b32 v126, 0x64006400
        v_mov_b32 v127, 0xe400e400
        v_mov_b32 v128, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v134, v132, v3
        v_lshrrev_b32 v135, s24, v134
        v_mul_lo_u32 v129, s23, v135
        v_and_b32 v135, s27, v134
        v_mul_lo_u32 v135, s29, v135
        v_add_u32 v129, v129, v135
        v_mul_u32_u24 v135, 16, v4
        v_add_u32 v129, v129, v135
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v134, 3, v4
        v_add_u32 v134, v3, v134
        v_and_b32 v134, 15, v134
        v_add_u32 v134, v132, v134
        v_lshrrev_b32 v135, s24, v134
        v_mul_lo_u32 v130, s23, v135
        v_and_b32 v135, s27, v134
        v_mul_lo_u32 v135, s29, v135
        v_add_u32 v130, v130, v135
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v136, 4, v1
        v_lshrrev_b32 v137, 4, v133
        v_add_u32 v134, 0, v137
        v_mul_lo_u32 v131, s20, v134
        v_add_u32 v131, v131, v136
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        s_mov_b32 s21, 0
        // **The step's loads are issued a step ahead.** A step is one round of loads
        // and one wait; with the next step's loads in flight while this one is spent,
        // the wait is for loads issued a whole step earlier.
        global_load_dwordx4 v[8:11], v129, s[30:31] offset:0
        global_load_dwordx2 v[16:17], v130, s[32:33]
        global_load_dwordx2 v[18:19], v130, s[34:35]
        global_load_dwordx2 v[20:21], v130, s[36:37]
        global_load_dwordx2 v[22:23], v130, s[38:39]
        global_load_dwordx4 v[32:35], v131, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v131, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v131, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v131, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v131, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v131, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v131, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v131, s[8:9] offset:3584
        v_add_u32 v129, s26, v129
        v_add_u32 v130, s26, v130
        v_add_u32 v131, 4096, v131
.Lphase0:
        s_wait_alu 0xfffe
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast0
        global_load_dwordx4 v[12:15], v129, s[30:31] offset:0
        global_load_dwordx2 v[24:25], v130, s[32:33]
        global_load_dwordx2 v[26:27], v130, s[34:35]
        global_load_dwordx2 v[28:29], v130, s[36:37]
        global_load_dwordx2 v[30:31], v130, s[38:39]
        global_load_dwordx4 v[64:67], v131, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v131, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v131, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v131, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v131, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v131, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v131, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v131, s[8:9] offset:3584
        v_add_u32 v129, s26, v129
        v_add_u32 v130, s26, v130
        v_add_u32 v131, 4096, v131
        s_wait_loadcnt 0xd
        s_branch .Lready0
.Llast0:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready0:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v8
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v32, v128, 0
        v_dot2_f32_f16 v124, v33, v128, v124
        v_dot2_f32_f16 v124, v34, v128, v124
        v_dot2_f32_f16 v124, v35, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[32:35], 0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v8
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v36, v128, v124
        v_dot2_f32_f16 v124, v37, v128, v124
        v_dot2_f32_f16 v124, v38, v128, v124
        v_dot2_f32_f16 v124, v39, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[36:39], v[108:115]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v16, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v16, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v16, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v16, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v16, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v16, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v16, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v16, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v17, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v17, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v17, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v17, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v17, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v17, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v17, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v17, v124 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v9
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v40, v128, 0
        v_dot2_f32_f16 v124, v41, v128, v124
        v_dot2_f32_f16 v124, v42, v128, v124
        v_dot2_f32_f16 v124, v43, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[40:43], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v40, v128, v124
        v_dot2_f32_f16 v124, v41, v128, v124
        v_dot2_f32_f16 v124, v42, v128, v124
        v_dot2_f32_f16 v124, v43, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[40:43], v[108:115]
.Ljoin0_1:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v9
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v44, v128, v124
        v_dot2_f32_f16 v124, v45, v128, v124
        v_dot2_f32_f16 v124, v46, v128, v124
        v_dot2_f32_f16 v124, v47, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[44:47], v[108:115]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v18, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v18, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v18, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v18, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v18, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v18, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v18, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v18, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v19, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v19, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v19, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v19, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v19, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v19, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v19, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v19, v124 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v10
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v48, v128, 0
        v_dot2_f32_f16 v124, v49, v128, v124
        v_dot2_f32_f16 v124, v50, v128, v124
        v_dot2_f32_f16 v124, v51, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[48:51], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v48, v128, v124
        v_dot2_f32_f16 v124, v49, v128, v124
        v_dot2_f32_f16 v124, v50, v128, v124
        v_dot2_f32_f16 v124, v51, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[48:51], v[108:115]
.Ljoin0_2:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v10
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v52, v128, v124
        v_dot2_f32_f16 v124, v53, v128, v124
        v_dot2_f32_f16 v124, v54, v128, v124
        v_dot2_f32_f16 v124, v55, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[52:55], v[108:115]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v20, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v20, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v20, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v20, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v20, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v20, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v20, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v20, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v21, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v21, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v21, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v21, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v21, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v21, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v21, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v21, v124 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v11
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v56, v128, 0
        v_dot2_f32_f16 v124, v57, v128, v124
        v_dot2_f32_f16 v124, v58, v128, v124
        v_dot2_f32_f16 v124, v59, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[56:59], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v56, v128, v124
        v_dot2_f32_f16 v124, v57, v128, v124
        v_dot2_f32_f16 v124, v58, v128, v124
        v_dot2_f32_f16 v124, v59, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[56:59], v[108:115]
.Ljoin0_3:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v11
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v60, v128, v124
        v_dot2_f32_f16 v124, v61, v128, v124
        v_dot2_f32_f16 v124, v62, v128, v124
        v_dot2_f32_f16 v124, v63, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[60:63], v[108:115]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v22, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v22, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v22, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v22, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v22, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v22, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v22, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v22, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v23, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v23, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v23, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v23, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v23, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v23, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v23, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v23, v124 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Ldone
.Lphase1:
        s_add_u32 s44, s21, 1
        s_cmp_lt_u32 s44, s10
        s_cbranch_scc0 .Llast1
        global_load_dwordx4 v[8:11], v129, s[30:31] offset:0
        global_load_dwordx2 v[16:17], v130, s[32:33]
        global_load_dwordx2 v[18:19], v130, s[34:35]
        global_load_dwordx2 v[20:21], v130, s[36:37]
        global_load_dwordx2 v[22:23], v130, s[38:39]
        global_load_dwordx4 v[32:35], v131, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v131, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v131, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v131, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v131, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v131, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v131, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v131, s[8:9] offset:3584
        v_add_u32 v129, s26, v129
        v_add_u32 v130, s26, v130
        v_add_u32 v131, 4096, v131
        s_wait_loadcnt 0xd
        s_branch .Lready1
.Llast1:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lready1:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v12
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v64, v128, 0
        v_dot2_f32_f16 v124, v65, v128, v124
        v_dot2_f32_f16 v124, v66, v128, v124
        v_dot2_f32_f16 v124, v67, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[64:67], 0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v12
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v68, v128, v124
        v_dot2_f32_f16 v124, v69, v128, v124
        v_dot2_f32_f16 v124, v70, v128, v124
        v_dot2_f32_f16 v124, v71, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[68:71], v[108:115]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v24, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v24, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v24, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v24, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v24, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v24, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v24, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v24, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v25, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v25, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v25, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v25, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v25, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v25, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v25, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v25, v124 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_0:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v13
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v72, v128, 0
        v_dot2_f32_f16 v124, v73, v128, v124
        v_dot2_f32_f16 v124, v74, v128, v124
        v_dot2_f32_f16 v124, v75, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[72:75], 0
        s_branch .Ljoin1_1
.Lcarry1_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v72, v128, v124
        v_dot2_f32_f16 v124, v73, v128, v124
        v_dot2_f32_f16 v124, v74, v128, v124
        v_dot2_f32_f16 v124, v75, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[72:75], v[108:115]
.Ljoin1_1:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v13
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v76, v128, v124
        v_dot2_f32_f16 v124, v77, v128, v124
        v_dot2_f32_f16 v124, v78, v128, v124
        v_dot2_f32_f16 v124, v79, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[76:79], v[108:115]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v26, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v26, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v26, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v26, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v26, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v26, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v26, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v26, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v27, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v27, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v27, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v27, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v27, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v27, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v27, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v27, v124 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_1:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v14
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v80, v128, 0
        v_dot2_f32_f16 v124, v81, v128, v124
        v_dot2_f32_f16 v124, v82, v128, v124
        v_dot2_f32_f16 v124, v83, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[80:83], 0
        s_branch .Ljoin1_2
.Lcarry1_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v80, v128, v124
        v_dot2_f32_f16 v124, v81, v128, v124
        v_dot2_f32_f16 v124, v82, v128, v124
        v_dot2_f32_f16 v124, v83, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[80:83], v[108:115]
.Ljoin1_2:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v14
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v84, v128, v124
        v_dot2_f32_f16 v124, v85, v128, v124
        v_dot2_f32_f16 v124, v86, v128, v124
        v_dot2_f32_f16 v124, v87, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[84:87], v[108:115]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep1_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v28, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v28, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v28, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v28, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v28, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v28, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v28, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v28, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v29, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v29, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v29, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v29, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v29, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v29, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v29, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v29, v124 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep1_2:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v100, 0xffff, v15
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry1_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v88, v128, 0
        v_dot2_f32_f16 v124, v89, v128, v124
        v_dot2_f32_f16 v124, v90, v128, v124
        v_dot2_f32_f16 v124, v91, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[88:91], 0
        s_branch .Ljoin1_3
.Lcarry1_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v88, v128, v124
        v_dot2_f32_f16 v124, v89, v128, v124
        v_dot2_f32_f16 v124, v90, v128, v124
        v_dot2_f32_f16 v124, v91, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[88:91], v[108:115]
.Ljoin1_3:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v100, 16, v15
        v_lshl_or_b32 v100, v100, 12, v100
        v_and_or_b32 v96, v100, s22, v126
        v_lshrrev_b32 v101, 2, v100
        v_and_or_b32 v97, v101, s22, v126
        v_lshrrev_b32 v102, 8, v100
        v_and_or_b32 v98, v102, s22, v126
        v_lshrrev_b32 v103, 10, v100
        v_and_or_b32 v99, v103, s22, v126
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v96, v96, v127
        v_pk_add_f16 v97, v97, v127
        v_pk_add_f16 v98, v98, v127
        v_pk_add_f16 v99, v99, v127
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v124, v92, v128, v124
        v_dot2_f32_f16 v124, v93, v128, v124
        v_dot2_f32_f16 v124, v94, v128, v124
        v_dot2_f32_f16 v124, v95, v128, v124
        v_wmma_f32_16x16x16_f16 v[108:115], v[96:99], v[92:95], v[108:115]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v125, v124, s40, s41
        v_add_f32 v124, v124, v125
        v_fmac_f32_dpp v116, v30, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v30, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v30, v110 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v30, v111 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v30, v112 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v30, v113 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v30, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v30, v115 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v31, v124 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v31, v124 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v31, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v31, v124 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v31, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v31, v124 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v31, v124 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v31, v124 row_share:7 row_mask:0xf bank_mask:0xf
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lphase0
.Ldone:
        // the result, token major
        v_lshlrev_b32 v136, 3, v4
        v_add_u32 v134, v133, v3
        v_mul_lo_u32 v134, s11, v134
        v_add_u32 v135, v132, v136
        v_add_u32 v134, v135, v134
        v_lshlrev_b32 v134, 2, v134
        global_store_dwordx4 v134, v[116:119], s[4:5]
        global_store_dwordx4 v134, v[120:123], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
