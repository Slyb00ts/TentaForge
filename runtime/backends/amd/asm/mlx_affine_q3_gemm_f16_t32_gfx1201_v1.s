// =============================================================================
// File: mlx_affine_q3_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 MLX affine 3-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q3_gemm_f16_t32_gfx1201_v1.s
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
        v_and_b32 v110, 1, v2
        v_lshlrev_b32 v108, 4, v110
        v_add_u32 v108, s17, v108
        v_lshrrev_b32 v109, 1, v2
        v_mul_u32_u24 v109, 32, v109
        v_add_u32 v109, s19, v109
        v_mov_b32 v101, 0x64006400
        v_mov_b32 v102, 0xe400e400
        v_mov_b32 v103, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v110, v108, v3
        v_lshrrev_b32 v111, s24, v110
        v_mul_lo_u32 v104, s23, v111
        v_and_b32 v111, s27, v110
        v_mul_lo_u32 v111, s29, v111
        v_add_u32 v104, v104, v111
        v_mul_u32_u24 v111, 24, v4
        v_add_u32 v104, v104, v111
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v110, 3, v4
        v_add_u32 v110, v3, v110
        v_and_b32 v110, 15, v110
        v_add_u32 v110, v108, v110
        v_lshrrev_b32 v111, s24, v110
        v_mul_lo_u32 v105, s23, v111
        v_and_b32 v111, s27, v110
        v_mul_lo_u32 v111, s29, v111
        v_add_u32 v105, v105, v111
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v112, 4, v1
        v_lshrrev_b32 v113, 4, v109
        v_add_u32 v110, 0, v113
        v_mul_lo_u32 v106, s20, v110
        v_add_u32 v106, v106, v112
        v_add_u32 v110, 1, v113
        v_mul_lo_u32 v107, s20, v110
        v_add_u32 v107, v107, v112
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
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
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v104, s[30:31] offset:0
        global_load_dwordx2 v[12:13], v104, s[30:31] offset:16
        global_load_dwordx2 v[14:15], v105, s[32:33]
        global_load_dwordx2 v[16:17], v105, s[34:35]
        global_load_dwordx2 v[18:19], v105, s[36:37]
        global_load_dwordx2 v[20:21], v105, s[38:39]
        global_load_dwordx4 v[22:25], v106, s[8:9] offset:0
        global_load_dwordx4 v[26:29], v107, s[8:9] offset:0
        global_load_dwordx4 v[30:33], v106, s[8:9] offset:512
        global_load_dwordx4 v[34:37], v107, s[8:9] offset:512
        global_load_dwordx4 v[38:41], v106, s[8:9] offset:1024
        global_load_dwordx4 v[42:45], v107, s[8:9] offset:1024
        global_load_dwordx4 v[46:49], v106, s[8:9] offset:1536
        global_load_dwordx4 v[50:53], v107, s[8:9] offset:1536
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v22, v103, 0
        v_dot2_f32_f16 v98, v23, v103, v98
        v_dot2_f32_f16 v98, v24, v103, v98
        v_dot2_f32_f16 v98, v25, v103, v98
        v_dot2_f32_f16 v99, v26, v103, 0
        v_dot2_f32_f16 v99, v27, v103, v99
        v_dot2_f32_f16 v99, v28, v103, v99
        v_dot2_f32_f16 v99, v29, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], 0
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v30, v103, v98
        v_dot2_f32_f16 v98, v31, v103, v98
        v_dot2_f32_f16 v98, v32, v103, v98
        v_dot2_f32_f16 v98, v33, v103, v98
        v_dot2_f32_f16 v99, v34, v103, v99
        v_dot2_f32_f16 v99, v35, v103, v99
        v_dot2_f32_f16 v99, v36, v103, v99
        v_dot2_f32_f16 v99, v37, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[30:33], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[34:37], v[74:81]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v100, v98, s40, s41
        v_add_f32 v98, v98, v100
        v_permlanex16_b32 v100, v99, s40, s41
        v_add_f32 v99, v99, v100
        v_fmac_f32_dpp v82, v14, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v14, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v14, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v14, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v14, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v14, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v14, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v14, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v15, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v15, v98 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v15, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v15, v98 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v15, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v15, v98 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v15, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v15, v98 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v14, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v14, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v14, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v14, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v14, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v14, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v14, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v14, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v15, v99 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v15, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v15, v99 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v15, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v15, v99 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v15, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v15, v99 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v15, v99 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v38, v103, 0
        v_dot2_f32_f16 v98, v39, v103, v98
        v_dot2_f32_f16 v98, v40, v103, v98
        v_dot2_f32_f16 v98, v41, v103, v98
        v_dot2_f32_f16 v99, v42, v103, 0
        v_dot2_f32_f16 v99, v43, v103, v99
        v_dot2_f32_f16 v99, v44, v103, v99
        v_dot2_f32_f16 v99, v45, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[42:45], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v38, v103, v98
        v_dot2_f32_f16 v98, v39, v103, v98
        v_dot2_f32_f16 v98, v40, v103, v98
        v_dot2_f32_f16 v98, v41, v103, v98
        v_dot2_f32_f16 v99, v42, v103, v99
        v_dot2_f32_f16 v99, v43, v103, v99
        v_dot2_f32_f16 v99, v44, v103, v99
        v_dot2_f32_f16 v99, v45, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[38:41], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[42:45], v[74:81]
.Ljoin0_1:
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v46, v103, v98
        v_dot2_f32_f16 v98, v47, v103, v98
        v_dot2_f32_f16 v98, v48, v103, v98
        v_dot2_f32_f16 v98, v49, v103, v98
        v_dot2_f32_f16 v99, v50, v103, v99
        v_dot2_f32_f16 v99, v51, v103, v99
        v_dot2_f32_f16 v99, v52, v103, v99
        v_dot2_f32_f16 v99, v53, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[46:49], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[50:53], v[74:81]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v100, v98, s40, s41
        v_add_f32 v98, v98, v100
        v_permlanex16_b32 v100, v99, s40, s41
        v_add_f32 v99, v99, v100
        v_fmac_f32_dpp v82, v16, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v16, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v16, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v16, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v16, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v16, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v16, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v16, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v17, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v17, v98 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v17, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v17, v98 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v17, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v17, v98 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v17, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v17, v98 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v16, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v16, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v16, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v16, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v16, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v16, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v16, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v16, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v17, v99 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v17, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v17, v99 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v17, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v17, v99 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v17, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v17, v99 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v17, v99 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[22:25], v106, s[8:9] offset:2048
        global_load_dwordx4 v[26:29], v107, s[8:9] offset:2048
        global_load_dwordx4 v[30:33], v106, s[8:9] offset:2560
        global_load_dwordx4 v[34:37], v107, s[8:9] offset:2560
        global_load_dwordx4 v[38:41], v106, s[8:9] offset:3072
        global_load_dwordx4 v[42:45], v107, s[8:9] offset:3072
        global_load_dwordx4 v[46:49], v106, s[8:9] offset:3584
        global_load_dwordx4 v[50:53], v107, s[8:9] offset:3584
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v22, v103, 0
        v_dot2_f32_f16 v98, v23, v103, v98
        v_dot2_f32_f16 v98, v24, v103, v98
        v_dot2_f32_f16 v98, v25, v103, v98
        v_dot2_f32_f16 v99, v26, v103, 0
        v_dot2_f32_f16 v99, v27, v103, v99
        v_dot2_f32_f16 v99, v28, v103, v99
        v_dot2_f32_f16 v99, v29, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v22, v103, v98
        v_dot2_f32_f16 v98, v23, v103, v98
        v_dot2_f32_f16 v98, v24, v103, v98
        v_dot2_f32_f16 v98, v25, v103, v98
        v_dot2_f32_f16 v99, v26, v103, v99
        v_dot2_f32_f16 v99, v27, v103, v99
        v_dot2_f32_f16 v99, v28, v103, v99
        v_dot2_f32_f16 v99, v29, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[22:25], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[26:29], v[74:81]
.Ljoin0_2:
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v30, v103, v98
        v_dot2_f32_f16 v98, v31, v103, v98
        v_dot2_f32_f16 v98, v32, v103, v98
        v_dot2_f32_f16 v98, v33, v103, v98
        v_dot2_f32_f16 v99, v34, v103, v99
        v_dot2_f32_f16 v99, v35, v103, v99
        v_dot2_f32_f16 v99, v36, v103, v99
        v_dot2_f32_f16 v99, v37, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[30:33], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[34:37], v[74:81]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v100, v98, s40, s41
        v_add_f32 v98, v98, v100
        v_permlanex16_b32 v100, v99, s40, s41
        v_add_f32 v99, v99, v100
        v_fmac_f32_dpp v82, v18, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v18, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v18, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v18, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v18, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v18, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v18, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v18, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v19, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v19, v98 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v19, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v19, v98 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v19, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v19, v98 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v19, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v19, v98 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v18, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v18, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v18, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v18, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v18, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v18, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v18, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v18, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v19, v99 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v19, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v19, v99 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v19, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v19, v99 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v19, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v19, v99 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v19, v99 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v38, v103, 0
        v_dot2_f32_f16 v98, v39, v103, v98
        v_dot2_f32_f16 v98, v40, v103, v98
        v_dot2_f32_f16 v98, v41, v103, v98
        v_dot2_f32_f16 v99, v42, v103, 0
        v_dot2_f32_f16 v99, v43, v103, v99
        v_dot2_f32_f16 v99, v44, v103, v99
        v_dot2_f32_f16 v99, v45, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[38:41], 0
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[42:45], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v38, v103, v98
        v_dot2_f32_f16 v98, v39, v103, v98
        v_dot2_f32_f16 v98, v40, v103, v98
        v_dot2_f32_f16 v98, v41, v103, v98
        v_dot2_f32_f16 v99, v42, v103, v99
        v_dot2_f32_f16 v99, v43, v103, v99
        v_dot2_f32_f16 v99, v44, v103, v99
        v_dot2_f32_f16 v99, v45, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[38:41], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[42:45], v[74:81]
.Ljoin0_3:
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
        v_or_b32 v54, v101, v54
        v_lshl_or_b32 v55, v61, 16, v59
        v_or_b32 v55, v101, v55
        v_lshl_or_b32 v56, v64, 16, v62
        v_or_b32 v56, v101, v56
        v_lshl_or_b32 v57, v65, 16, v63
        v_or_b32 v57, v101, v57
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v54, v54, v102
        v_pk_add_f16 v55, v55, v102
        v_pk_add_f16 v56, v56, v102
        v_pk_add_f16 v57, v57, v102
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v98, v46, v103, v98
        v_dot2_f32_f16 v98, v47, v103, v98
        v_dot2_f32_f16 v98, v48, v103, v98
        v_dot2_f32_f16 v98, v49, v103, v98
        v_dot2_f32_f16 v99, v50, v103, v99
        v_dot2_f32_f16 v99, v51, v103, v99
        v_dot2_f32_f16 v99, v52, v103, v99
        v_dot2_f32_f16 v99, v53, v103, v99
        v_wmma_f32_16x16x16_f16 v[66:73], v[54:57], v[46:49], v[66:73]
        v_wmma_f32_16x16x16_f16 v[74:81], v[54:57], v[50:53], v[74:81]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v100, v98, s40, s41
        v_add_f32 v98, v98, v100
        v_permlanex16_b32 v100, v99, s40, s41
        v_add_f32 v99, v99, v100
        v_fmac_f32_dpp v82, v20, v66 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v20, v67 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v20, v68 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v20, v69 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v20, v70 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v20, v71 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v20, v72 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v20, v73 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v21, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v21, v98 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v21, v98 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v21, v98 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v21, v98 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v21, v98 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v21, v98 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v21, v98 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v20, v74 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v20, v75 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v20, v76 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v20, v77 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v20, v78 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v20, v79 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v20, v80 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v20, v81 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v21, v99 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v21, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v21, v99 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v21, v99 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v21, v99 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v21, v99 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v21, v99 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v21, v99 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v104, s26, v104
        v_add_u32 v105, s26, v105
        v_add_u32 v106, 4096, v106
        v_add_u32 v107, 4096, v107
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v112, 3, v4
        v_add_u32 v110, v109, v3
        v_mul_lo_u32 v110, s11, v110
        v_add_u32 v111, v108, v112
        v_add_u32 v110, v111, v110
        v_lshlrev_b32 v110, 2, v110
        global_store_dwordx4 v110, v[82:85], s[4:5]
        global_store_dwordx4 v110, v[86:89], s[4:5] offset:16
        v_add_u32 v110, v109, v3
        v_add_u32 v110, 16, v110
        v_mul_lo_u32 v110, s11, v110
        v_add_u32 v111, v108, v112
        v_add_u32 v110, v111, v110
        v_lshlrev_b32 v110, 2, v110
        global_store_dwordx4 v110, v[90:93], s[4:5]
        global_store_dwordx4 v110, v[94:97], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
