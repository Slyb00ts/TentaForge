// =============================================================================
// File: mlx_affine_q4_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 MLX affine 4-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q4_gemm_f16_t32_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v112, 1, v2
        v_lshlrev_b32 v110, 4, v112
        v_add_u32 v110, s17, v110
        v_lshrrev_b32 v111, 1, v2
        v_mul_u32_u24 v111, 32, v111
        v_add_u32 v111, s19, v111
        v_mov_b32 v103, 0x64006400
        v_mov_b32 v104, 0xe400e400
        v_mov_b32 v105, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v112, v110, v3
        v_lshrrev_b32 v113, s24, v112
        v_mul_lo_u32 v106, s23, v113
        v_and_b32 v113, s27, v112
        v_mul_lo_u32 v113, s29, v113
        v_add_u32 v106, v106, v113
        v_mul_u32_u24 v113, 32, v4
        v_add_u32 v106, v106, v113
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v112, 3, v4
        v_add_u32 v112, v3, v112
        v_and_b32 v112, 15, v112
        v_add_u32 v112, v110, v112
        v_lshrrev_b32 v113, s24, v112
        v_mul_lo_u32 v107, s23, v113
        v_and_b32 v113, s27, v112
        v_mul_lo_u32 v113, s29, v113
        v_add_u32 v107, v107, v113
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v114, 4, v1
        v_lshrrev_b32 v115, 4, v111
        v_add_u32 v112, 0, v115
        v_mul_lo_u32 v108, s20, v112
        v_add_u32 v108, v108, v114
        v_add_u32 v112, 1, v115
        v_mul_lo_u32 v109, s20, v112
        v_add_u32 v109, v109, v114
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v106, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v106, s[30:31] offset:16
        global_load_dwordx2 v[16:17], v107, s[32:33]
        global_load_dwordx2 v[18:19], v107, s[34:35]
        global_load_dwordx2 v[20:21], v107, s[36:37]
        global_load_dwordx2 v[22:23], v107, s[38:39]
        global_load_dwordx4 v[24:27], v108, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v109, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v108, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v109, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v108, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v109, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v108, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v109, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v8
        v_lshrrev_b32 v61, 4, v8
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v24, v105, 0
        v_dot2_f32_f16 v100, v25, v105, v100
        v_dot2_f32_f16 v100, v26, v105, v100
        v_dot2_f32_f16 v100, v27, v105, v100
        v_dot2_f32_f16 v101, v28, v105, 0
        v_dot2_f32_f16 v101, v29, v105, v101
        v_dot2_f32_f16 v101, v30, v105, v101
        v_dot2_f32_f16 v101, v31, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[24:27], 0
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[28:31], 0
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v9
        v_lshrrev_b32 v61, 4, v9
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v32, v105, v100
        v_dot2_f32_f16 v100, v33, v105, v100
        v_dot2_f32_f16 v100, v34, v105, v100
        v_dot2_f32_f16 v100, v35, v105, v100
        v_dot2_f32_f16 v101, v36, v105, v101
        v_dot2_f32_f16 v101, v37, v105, v101
        v_dot2_f32_f16 v101, v38, v105, v101
        v_dot2_f32_f16 v101, v39, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[32:35], v[68:75]
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[36:39], v[76:83]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v102, v100, s40, s41
        v_add_f32 v100, v100, v102
        v_permlanex16_b32 v102, v101, s40, s41
        v_add_f32 v101, v101, v102
        v_fmac_f32_dpp v84, v16, v68 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v16, v69 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v16, v70 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v16, v71 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v16, v72 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v16, v73 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v16, v74 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v16, v75 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v17, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v17, v100 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v17, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v17, v100 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v17, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v17, v100 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v17, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v17, v100 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v16, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v16, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v16, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v16, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v16, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v16, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v16, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v16, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v17, v101 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v17, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v17, v101 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v17, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v17, v101 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v17, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v17, v101 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v17, v101 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v10
        v_lshrrev_b32 v61, 4, v10
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v40, v105, 0
        v_dot2_f32_f16 v100, v41, v105, v100
        v_dot2_f32_f16 v100, v42, v105, v100
        v_dot2_f32_f16 v100, v43, v105, v100
        v_dot2_f32_f16 v101, v44, v105, 0
        v_dot2_f32_f16 v101, v45, v105, v101
        v_dot2_f32_f16 v101, v46, v105, v101
        v_dot2_f32_f16 v101, v47, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[44:47], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v40, v105, v100
        v_dot2_f32_f16 v100, v41, v105, v100
        v_dot2_f32_f16 v100, v42, v105, v100
        v_dot2_f32_f16 v100, v43, v105, v100
        v_dot2_f32_f16 v101, v44, v105, v101
        v_dot2_f32_f16 v101, v45, v105, v101
        v_dot2_f32_f16 v101, v46, v105, v101
        v_dot2_f32_f16 v101, v47, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[40:43], v[68:75]
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[44:47], v[76:83]
.Ljoin0_1:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v11
        v_lshrrev_b32 v61, 4, v11
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v48, v105, v100
        v_dot2_f32_f16 v100, v49, v105, v100
        v_dot2_f32_f16 v100, v50, v105, v100
        v_dot2_f32_f16 v100, v51, v105, v100
        v_dot2_f32_f16 v101, v52, v105, v101
        v_dot2_f32_f16 v101, v53, v105, v101
        v_dot2_f32_f16 v101, v54, v105, v101
        v_dot2_f32_f16 v101, v55, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[48:51], v[68:75]
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[52:55], v[76:83]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v102, v100, s40, s41
        v_add_f32 v100, v100, v102
        v_permlanex16_b32 v102, v101, s40, s41
        v_add_f32 v101, v101, v102
        v_fmac_f32_dpp v84, v18, v68 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v18, v69 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v18, v70 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v18, v71 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v18, v72 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v18, v73 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v18, v74 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v18, v75 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v19, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v19, v100 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v19, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v19, v100 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v19, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v19, v100 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v19, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v19, v100 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v18, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v18, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v18, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v18, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v18, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v18, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v18, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v18, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v19, v101 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v19, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v19, v101 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v19, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v19, v101 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v19, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v19, v101 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v19, v101 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[24:27], v108, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v109, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v108, s[8:9] offset:2560
        global_load_dwordx4 v[36:39], v109, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v108, s[8:9] offset:3072
        global_load_dwordx4 v[44:47], v109, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v108, s[8:9] offset:3584
        global_load_dwordx4 v[52:55], v109, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v12
        v_lshrrev_b32 v61, 4, v12
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v24, v105, 0
        v_dot2_f32_f16 v100, v25, v105, v100
        v_dot2_f32_f16 v100, v26, v105, v100
        v_dot2_f32_f16 v100, v27, v105, v100
        v_dot2_f32_f16 v101, v28, v105, 0
        v_dot2_f32_f16 v101, v29, v105, v101
        v_dot2_f32_f16 v101, v30, v105, v101
        v_dot2_f32_f16 v101, v31, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[24:27], 0
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[28:31], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v24, v105, v100
        v_dot2_f32_f16 v100, v25, v105, v100
        v_dot2_f32_f16 v100, v26, v105, v100
        v_dot2_f32_f16 v100, v27, v105, v100
        v_dot2_f32_f16 v101, v28, v105, v101
        v_dot2_f32_f16 v101, v29, v105, v101
        v_dot2_f32_f16 v101, v30, v105, v101
        v_dot2_f32_f16 v101, v31, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[24:27], v[68:75]
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[28:31], v[76:83]
.Ljoin0_2:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v13
        v_lshrrev_b32 v61, 4, v13
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v32, v105, v100
        v_dot2_f32_f16 v100, v33, v105, v100
        v_dot2_f32_f16 v100, v34, v105, v100
        v_dot2_f32_f16 v100, v35, v105, v100
        v_dot2_f32_f16 v101, v36, v105, v101
        v_dot2_f32_f16 v101, v37, v105, v101
        v_dot2_f32_f16 v101, v38, v105, v101
        v_dot2_f32_f16 v101, v39, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[32:35], v[68:75]
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[36:39], v[76:83]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v102, v100, s40, s41
        v_add_f32 v100, v100, v102
        v_permlanex16_b32 v102, v101, s40, s41
        v_add_f32 v101, v101, v102
        v_fmac_f32_dpp v84, v20, v68 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v20, v69 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v20, v70 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v20, v71 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v20, v72 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v20, v73 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v20, v74 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v20, v75 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v21, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v21, v100 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v21, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v21, v100 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v21, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v21, v100 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v21, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v21, v100 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v20, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v20, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v20, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v20, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v20, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v20, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v20, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v20, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v21, v101 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v21, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v21, v101 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v21, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v21, v101 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v21, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v21, v101 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v21, v101 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v14
        v_lshrrev_b32 v61, 4, v14
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v40, v105, 0
        v_dot2_f32_f16 v100, v41, v105, v100
        v_dot2_f32_f16 v100, v42, v105, v100
        v_dot2_f32_f16 v100, v43, v105, v100
        v_dot2_f32_f16 v101, v44, v105, 0
        v_dot2_f32_f16 v101, v45, v105, v101
        v_dot2_f32_f16 v101, v46, v105, v101
        v_dot2_f32_f16 v101, v47, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[44:47], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v40, v105, v100
        v_dot2_f32_f16 v100, v41, v105, v100
        v_dot2_f32_f16 v100, v42, v105, v100
        v_dot2_f32_f16 v100, v43, v105, v100
        v_dot2_f32_f16 v101, v44, v105, v101
        v_dot2_f32_f16 v101, v45, v105, v101
        v_dot2_f32_f16 v101, v46, v105, v101
        v_dot2_f32_f16 v101, v47, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[40:43], v[68:75]
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[44:47], v[76:83]
.Ljoin0_3:
        // the even codes are the low nibbles, the odd ones the high: each byte of
        // those two words is a code, placed under the seed's exponent by a byte select
        v_and_b32 v60, 0x0f0f0f0f, v15
        v_lshrrev_b32 v61, 4, v15
        v_and_b32 v61, 0x0f0f0f0f, v61
        v_perm_b32 v56, v103, v60, 0x05010500
        v_perm_b32 v57, v103, v61, 0x05010500
        v_perm_b32 v58, v103, v60, 0x05030502
        v_perm_b32 v59, v103, v61, 0x05030502
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v56, v56, v104
        v_pk_add_f16 v57, v57, v104
        v_pk_add_f16 v58, v58, v104
        v_pk_add_f16 v59, v59, v104
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v100, v48, v105, v100
        v_dot2_f32_f16 v100, v49, v105, v100
        v_dot2_f32_f16 v100, v50, v105, v100
        v_dot2_f32_f16 v100, v51, v105, v100
        v_dot2_f32_f16 v101, v52, v105, v101
        v_dot2_f32_f16 v101, v53, v105, v101
        v_dot2_f32_f16 v101, v54, v105, v101
        v_dot2_f32_f16 v101, v55, v105, v101
        v_wmma_f32_16x16x16_f16 v[68:75], v[56:59], v[48:51], v[68:75]
        v_wmma_f32_16x16x16_f16 v[76:83], v[56:59], v[52:55], v[76:83]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v102, v100, s40, s41
        v_add_f32 v100, v100, v102
        v_permlanex16_b32 v102, v101, s40, s41
        v_add_f32 v101, v101, v102
        v_fmac_f32_dpp v84, v22, v68 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v22, v69 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v22, v70 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v22, v71 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v22, v72 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v22, v73 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v22, v74 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v22, v75 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v23, v100 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v23, v100 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v23, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v23, v100 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v23, v100 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v23, v100 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v23, v100 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v23, v100 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v22, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v22, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v22, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v22, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v22, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v22, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v22, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v22, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v23, v101 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v23, v101 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v23, v101 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v23, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v23, v101 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v23, v101 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v23, v101 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v23, v101 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v106, s26, v106
        v_add_u32 v107, s26, v107
        v_add_u32 v108, 4096, v108
        v_add_u32 v109, 4096, v109
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v114, 3, v4
        v_add_u32 v112, v111, v3
        v_mul_lo_u32 v112, s11, v112
        v_add_u32 v113, v110, v114
        v_add_u32 v112, v113, v112
        v_lshlrev_b32 v112, 2, v112
        global_store_dwordx4 v112, v[84:87], s[4:5]
        global_store_dwordx4 v112, v[88:91], s[4:5] offset:16
        v_add_u32 v112, v111, v3
        v_add_u32 v112, 16, v112
        v_mul_lo_u32 v112, s11, v112
        v_add_u32 v113, v110, v114
        v_add_u32 v112, v113, v112
        v_lshlrev_b32 v112, 2, v112
        global_store_dwordx4 v112, v[92:95], s[4:5]
        global_store_dwordx4 v112, v[96:99], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
