// =============================================================================
// File: mlx_affine_q5_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 MLX affine 5-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q5_gemm_f16_t32_gfx1201_v1.s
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
        v_and_b32 v114, 1, v2
        v_lshlrev_b32 v112, 4, v114
        v_add_u32 v112, s17, v112
        v_lshrrev_b32 v113, 1, v2
        v_mul_u32_u24 v113, 32, v113
        v_add_u32 v113, s19, v113
        v_mov_b32 v105, 0x64006400
        v_mov_b32 v106, 0xe400e400
        v_mov_b32 v107, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v114, v112, v3
        v_lshrrev_b32 v115, s24, v114
        v_mul_lo_u32 v108, s23, v115
        v_and_b32 v115, s27, v114
        v_mul_lo_u32 v115, s29, v115
        v_add_u32 v108, v108, v115
        v_mul_u32_u24 v115, 40, v4
        v_add_u32 v108, v108, v115
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v114, 3, v4
        v_add_u32 v114, v3, v114
        v_and_b32 v114, 15, v114
        v_add_u32 v114, v112, v114
        v_lshrrev_b32 v115, s24, v114
        v_mul_lo_u32 v109, s23, v115
        v_and_b32 v115, s27, v114
        v_mul_lo_u32 v115, s29, v115
        v_add_u32 v109, v109, v115
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v116, 4, v1
        v_lshrrev_b32 v117, 4, v113
        v_add_u32 v114, 0, v117
        v_mul_lo_u32 v110, s20, v114
        v_add_u32 v110, v110, v116
        v_add_u32 v114, 1, v117
        v_mul_lo_u32 v111, s20, v114
        v_add_u32 v111, v111, v116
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
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v108, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v108, s[30:31] offset:16
        global_load_dwordx2 v[16:17], v108, s[30:31] offset:32
        global_load_dwordx2 v[18:19], v109, s[32:33]
        global_load_dwordx2 v[20:21], v109, s[34:35]
        global_load_dwordx2 v[22:23], v109, s[36:37]
        global_load_dwordx2 v[24:25], v109, s[38:39]
        global_load_dwordx4 v[26:29], v110, s[8:9] offset:0
        global_load_dwordx4 v[30:33], v111, s[8:9] offset:0
        global_load_dwordx4 v[34:37], v110, s[8:9] offset:512
        global_load_dwordx4 v[38:41], v111, s[8:9] offset:512
        global_load_dwordx4 v[42:45], v110, s[8:9] offset:1024
        global_load_dwordx4 v[46:49], v111, s[8:9] offset:1024
        global_load_dwordx4 v[50:53], v110, s[8:9] offset:1536
        global_load_dwordx4 v[54:57], v111, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v8, 0, 5
        v_bfe_u32 v63, v8, 5, 5
        v_bfe_u32 v64, v8, 10, 5
        v_bfe_u32 v65, v8, 15, 5
        v_bfe_u32 v66, v8, 20, 5
        v_bfe_u32 v67, v8, 25, 5
        v_alignbit_b32 v68, v9, v8, 30
        v_and_b32 v68, 31, v68
        v_bfe_u32 v69, v9, 3, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v26, v107, 0
        v_dot2_f32_f16 v102, v27, v107, v102
        v_dot2_f32_f16 v102, v28, v107, v102
        v_dot2_f32_f16 v102, v29, v107, v102
        v_dot2_f32_f16 v103, v30, v107, 0
        v_dot2_f32_f16 v103, v31, v107, v103
        v_dot2_f32_f16 v103, v32, v107, v103
        v_dot2_f32_f16 v103, v33, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v9, 8, 5
        v_bfe_u32 v63, v9, 13, 5
        v_bfe_u32 v64, v9, 18, 5
        v_bfe_u32 v65, v9, 23, 5
        v_alignbit_b32 v66, v10, v9, 28
        v_and_b32 v66, 31, v66
        v_bfe_u32 v67, v10, 1, 5
        v_bfe_u32 v68, v10, 6, 5
        v_bfe_u32 v69, v10, 11, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v34, v107, v102
        v_dot2_f32_f16 v102, v35, v107, v102
        v_dot2_f32_f16 v102, v36, v107, v102
        v_dot2_f32_f16 v102, v37, v107, v102
        v_dot2_f32_f16 v103, v38, v107, v103
        v_dot2_f32_f16 v103, v39, v107, v103
        v_dot2_f32_f16 v103, v40, v107, v103
        v_dot2_f32_f16 v103, v41, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[34:37], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[38:41], v[78:85]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v104, v102, s40, s41
        v_add_f32 v102, v102, v104
        v_permlanex16_b32 v104, v103, s40, s41
        v_add_f32 v103, v103, v104
        v_fmac_f32_dpp v86, v18, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v18, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v18, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v18, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v18, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v18, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v18, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v18, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v19, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v19, v102 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v19, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v19, v102 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v19, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v19, v102 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v19, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v19, v102 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v18, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v18, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v18, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v18, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v18, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v18, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v18, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v18, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v19, v103 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v19, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v19, v103 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v19, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v19, v103 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v19, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v19, v103 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v19, v103 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v10, 16, 5
        v_bfe_u32 v63, v10, 21, 5
        v_bfe_u32 v64, v10, 26, 5
        v_alignbit_b32 v65, v11, v10, 31
        v_and_b32 v65, 31, v65
        v_bfe_u32 v66, v11, 4, 5
        v_bfe_u32 v67, v11, 9, 5
        v_bfe_u32 v68, v11, 14, 5
        v_bfe_u32 v69, v11, 19, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v42, v107, 0
        v_dot2_f32_f16 v102, v43, v107, v102
        v_dot2_f32_f16 v102, v44, v107, v102
        v_dot2_f32_f16 v102, v45, v107, v102
        v_dot2_f32_f16 v103, v46, v107, 0
        v_dot2_f32_f16 v103, v47, v107, v103
        v_dot2_f32_f16 v103, v48, v107, v103
        v_dot2_f32_f16 v103, v49, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[46:49], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v42, v107, v102
        v_dot2_f32_f16 v102, v43, v107, v102
        v_dot2_f32_f16 v102, v44, v107, v102
        v_dot2_f32_f16 v102, v45, v107, v102
        v_dot2_f32_f16 v103, v46, v107, v103
        v_dot2_f32_f16 v103, v47, v107, v103
        v_dot2_f32_f16 v103, v48, v107, v103
        v_dot2_f32_f16 v103, v49, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[42:45], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[46:49], v[78:85]
.Ljoin0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v11, 24, 5
        v_alignbit_b32 v63, v12, v11, 29
        v_and_b32 v63, 31, v63
        v_bfe_u32 v64, v12, 2, 5
        v_bfe_u32 v65, v12, 7, 5
        v_bfe_u32 v66, v12, 12, 5
        v_bfe_u32 v67, v12, 17, 5
        v_bfe_u32 v68, v12, 22, 5
        v_bfe_u32 v69, v12, 27, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v50, v107, v102
        v_dot2_f32_f16 v102, v51, v107, v102
        v_dot2_f32_f16 v102, v52, v107, v102
        v_dot2_f32_f16 v102, v53, v107, v102
        v_dot2_f32_f16 v103, v54, v107, v103
        v_dot2_f32_f16 v103, v55, v107, v103
        v_dot2_f32_f16 v103, v56, v107, v103
        v_dot2_f32_f16 v103, v57, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[50:53], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[54:57], v[78:85]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v104, v102, s40, s41
        v_add_f32 v102, v102, v104
        v_permlanex16_b32 v104, v103, s40, s41
        v_add_f32 v103, v103, v104
        v_fmac_f32_dpp v86, v20, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v20, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v20, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v20, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v20, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v20, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v20, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v20, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v21, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v21, v102 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v21, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v21, v102 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v21, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v21, v102 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v21, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v21, v102 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v20, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v20, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v20, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v20, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v20, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v20, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v20, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v20, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v21, v103 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v21, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v21, v103 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v21, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v21, v103 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v21, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v21, v103 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v21, v103 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[26:29], v110, s[8:9] offset:2048
        global_load_dwordx4 v[30:33], v111, s[8:9] offset:2048
        global_load_dwordx4 v[34:37], v110, s[8:9] offset:2560
        global_load_dwordx4 v[38:41], v111, s[8:9] offset:2560
        global_load_dwordx4 v[42:45], v110, s[8:9] offset:3072
        global_load_dwordx4 v[46:49], v111, s[8:9] offset:3072
        global_load_dwordx4 v[50:53], v110, s[8:9] offset:3584
        global_load_dwordx4 v[54:57], v111, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v13, 0, 5
        v_bfe_u32 v63, v13, 5, 5
        v_bfe_u32 v64, v13, 10, 5
        v_bfe_u32 v65, v13, 15, 5
        v_bfe_u32 v66, v13, 20, 5
        v_bfe_u32 v67, v13, 25, 5
        v_alignbit_b32 v68, v14, v13, 30
        v_and_b32 v68, 31, v68
        v_bfe_u32 v69, v14, 3, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v26, v107, 0
        v_dot2_f32_f16 v102, v27, v107, v102
        v_dot2_f32_f16 v102, v28, v107, v102
        v_dot2_f32_f16 v102, v29, v107, v102
        v_dot2_f32_f16 v103, v30, v107, 0
        v_dot2_f32_f16 v103, v31, v107, v103
        v_dot2_f32_f16 v103, v32, v107, v103
        v_dot2_f32_f16 v103, v33, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v26, v107, v102
        v_dot2_f32_f16 v102, v27, v107, v102
        v_dot2_f32_f16 v102, v28, v107, v102
        v_dot2_f32_f16 v102, v29, v107, v102
        v_dot2_f32_f16 v103, v30, v107, v103
        v_dot2_f32_f16 v103, v31, v107, v103
        v_dot2_f32_f16 v103, v32, v107, v103
        v_dot2_f32_f16 v103, v33, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[26:29], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[30:33], v[78:85]
.Ljoin0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v14, 8, 5
        v_bfe_u32 v63, v14, 13, 5
        v_bfe_u32 v64, v14, 18, 5
        v_bfe_u32 v65, v14, 23, 5
        v_alignbit_b32 v66, v15, v14, 28
        v_and_b32 v66, 31, v66
        v_bfe_u32 v67, v15, 1, 5
        v_bfe_u32 v68, v15, 6, 5
        v_bfe_u32 v69, v15, 11, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v34, v107, v102
        v_dot2_f32_f16 v102, v35, v107, v102
        v_dot2_f32_f16 v102, v36, v107, v102
        v_dot2_f32_f16 v102, v37, v107, v102
        v_dot2_f32_f16 v103, v38, v107, v103
        v_dot2_f32_f16 v103, v39, v107, v103
        v_dot2_f32_f16 v103, v40, v107, v103
        v_dot2_f32_f16 v103, v41, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[34:37], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[38:41], v[78:85]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v104, v102, s40, s41
        v_add_f32 v102, v102, v104
        v_permlanex16_b32 v104, v103, s40, s41
        v_add_f32 v103, v103, v104
        v_fmac_f32_dpp v86, v22, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v22, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v22, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v22, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v22, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v22, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v22, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v22, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v23, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v23, v102 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v23, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v23, v102 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v23, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v23, v102 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v23, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v23, v102 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v22, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v22, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v22, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v22, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v22, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v22, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v22, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v22, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v23, v103 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v23, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v23, v103 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v23, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v23, v103 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v23, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v23, v103 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v23, v103 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v15, 16, 5
        v_bfe_u32 v63, v15, 21, 5
        v_bfe_u32 v64, v15, 26, 5
        v_alignbit_b32 v65, v16, v15, 31
        v_and_b32 v65, 31, v65
        v_bfe_u32 v66, v16, 4, 5
        v_bfe_u32 v67, v16, 9, 5
        v_bfe_u32 v68, v16, 14, 5
        v_bfe_u32 v69, v16, 19, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v42, v107, 0
        v_dot2_f32_f16 v102, v43, v107, v102
        v_dot2_f32_f16 v102, v44, v107, v102
        v_dot2_f32_f16 v102, v45, v107, v102
        v_dot2_f32_f16 v103, v46, v107, 0
        v_dot2_f32_f16 v103, v47, v107, v103
        v_dot2_f32_f16 v103, v48, v107, v103
        v_dot2_f32_f16 v103, v49, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[42:45], 0
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[46:49], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v42, v107, v102
        v_dot2_f32_f16 v102, v43, v107, v102
        v_dot2_f32_f16 v102, v44, v107, v102
        v_dot2_f32_f16 v102, v45, v107, v102
        v_dot2_f32_f16 v103, v46, v107, v103
        v_dot2_f32_f16 v103, v47, v107, v103
        v_dot2_f32_f16 v103, v48, v107, v103
        v_dot2_f32_f16 v103, v49, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[42:45], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[46:49], v[78:85]
.Ljoin0_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v62, v16, 24, 5
        v_alignbit_b32 v63, v17, v16, 29
        v_and_b32 v63, 31, v63
        v_bfe_u32 v64, v17, 2, 5
        v_bfe_u32 v65, v17, 7, 5
        v_bfe_u32 v66, v17, 12, 5
        v_bfe_u32 v67, v17, 17, 5
        v_bfe_u32 v68, v17, 22, 5
        v_bfe_u32 v69, v17, 27, 5
        v_lshl_or_b32 v58, v64, 16, v62
        v_or_b32 v58, v105, v58
        v_lshl_or_b32 v59, v65, 16, v63
        v_or_b32 v59, v105, v59
        v_lshl_or_b32 v60, v68, 16, v66
        v_or_b32 v60, v105, v60
        v_lshl_or_b32 v61, v69, 16, v67
        v_or_b32 v61, v105, v61
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v58, v58, v106
        v_pk_add_f16 v59, v59, v106
        v_pk_add_f16 v60, v60, v106
        v_pk_add_f16 v61, v61, v106
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v102, v50, v107, v102
        v_dot2_f32_f16 v102, v51, v107, v102
        v_dot2_f32_f16 v102, v52, v107, v102
        v_dot2_f32_f16 v102, v53, v107, v102
        v_dot2_f32_f16 v103, v54, v107, v103
        v_dot2_f32_f16 v103, v55, v107, v103
        v_dot2_f32_f16 v103, v56, v107, v103
        v_dot2_f32_f16 v103, v57, v107, v103
        v_wmma_f32_16x16x16_f16 v[70:77], v[58:61], v[50:53], v[70:77]
        v_wmma_f32_16x16x16_f16 v[78:85], v[58:61], v[54:57], v[78:85]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v104, v102, s40, s41
        v_add_f32 v102, v102, v104
        v_permlanex16_b32 v104, v103, s40, s41
        v_add_f32 v103, v103, v104
        v_fmac_f32_dpp v86, v24, v70 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v24, v71 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v24, v72 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v24, v73 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v24, v74 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v24, v75 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v24, v76 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v24, v77 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v25, v102 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v25, v102 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v25, v102 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v25, v102 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v25, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v25, v102 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v25, v102 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v25, v102 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v24, v78 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v24, v79 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v24, v80 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v24, v81 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v24, v82 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v24, v83 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v24, v84 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v24, v85 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v25, v103 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v25, v103 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v25, v103 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v25, v103 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v25, v103 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v25, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v25, v103 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v25, v103 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v108, s26, v108
        v_add_u32 v109, s26, v109
        v_add_u32 v110, 4096, v110
        v_add_u32 v111, 4096, v111
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v116, 3, v4
        v_add_u32 v114, v113, v3
        v_mul_lo_u32 v114, s11, v114
        v_add_u32 v115, v112, v116
        v_add_u32 v114, v115, v114
        v_lshlrev_b32 v114, 2, v114
        global_store_dwordx4 v114, v[86:89], s[4:5]
        global_store_dwordx4 v114, v[90:93], s[4:5] offset:16
        v_add_u32 v114, v113, v3
        v_add_u32 v114, 16, v114
        v_mul_lo_u32 v114, s11, v114
        v_add_u32 v115, v112, v116
        v_add_u32 v114, v115, v114
        v_lshlrev_b32 v114, 2, v114
        global_store_dwordx4 v114, v[94:97], s[4:5]
        global_store_dwordx4 v114, v[98:101], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
