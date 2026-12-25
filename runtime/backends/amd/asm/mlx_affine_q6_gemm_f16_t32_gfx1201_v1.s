// =============================================================================
// File: mlx_affine_q6_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 MLX affine 6-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q6_gemm_f16_t32_gfx1201_v1.s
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
        v_and_b32 v116, 1, v2
        v_lshlrev_b32 v114, 4, v116
        v_add_u32 v114, s17, v114
        v_lshrrev_b32 v115, 1, v2
        v_mul_u32_u24 v115, 32, v115
        v_add_u32 v115, s19, v115
        v_mov_b32 v107, 0x64006400
        v_mov_b32 v108, 0xe400e400
        v_mov_b32 v109, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v116, v114, v3
        v_lshrrev_b32 v117, s24, v116
        v_mul_lo_u32 v110, s23, v117
        v_and_b32 v117, s27, v116
        v_mul_lo_u32 v117, s29, v117
        v_add_u32 v110, v110, v117
        v_mul_u32_u24 v117, 48, v4
        v_add_u32 v110, v110, v117
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v116, 3, v4
        v_add_u32 v116, v3, v116
        v_and_b32 v116, 15, v116
        v_add_u32 v116, v114, v116
        v_lshrrev_b32 v117, s24, v116
        v_mul_lo_u32 v111, s23, v117
        v_and_b32 v117, s27, v116
        v_mul_lo_u32 v117, s29, v117
        v_add_u32 v111, v111, v117
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v118, 4, v1
        v_lshrrev_b32 v119, 4, v115
        v_add_u32 v116, 0, v119
        v_mul_lo_u32 v112, s20, v116
        v_add_u32 v112, v112, v118
        v_add_u32 v116, 1, v119
        v_mul_lo_u32 v113, s20, v116
        v_add_u32 v113, v113, v118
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
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v110, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v110, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v110, s[30:31] offset:32
        global_load_dwordx2 v[20:21], v111, s[32:33]
        global_load_dwordx2 v[22:23], v111, s[34:35]
        global_load_dwordx2 v[24:25], v111, s[36:37]
        global_load_dwordx2 v[26:27], v111, s[38:39]
        global_load_dwordx4 v[28:31], v112, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v113, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v112, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v113, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v112, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v113, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v112, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v113, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v8, 0, 6
        v_bfe_u32 v65, v8, 6, 6
        v_bfe_u32 v66, v8, 12, 6
        v_bfe_u32 v67, v8, 18, 6
        v_bfe_u32 v68, v8, 24, 6
        v_alignbit_b32 v69, v9, v8, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v9, 4, 6
        v_bfe_u32 v71, v9, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v28, v109, 0
        v_dot2_f32_f16 v104, v29, v109, v104
        v_dot2_f32_f16 v104, v30, v109, v104
        v_dot2_f32_f16 v104, v31, v109, v104
        v_dot2_f32_f16 v105, v32, v109, 0
        v_dot2_f32_f16 v105, v33, v109, v105
        v_dot2_f32_f16 v105, v34, v109, v105
        v_dot2_f32_f16 v105, v35, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], 0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v9, 16, 6
        v_bfe_u32 v65, v9, 22, 6
        v_alignbit_b32 v66, v10, v9, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v10, 2, 6
        v_bfe_u32 v68, v10, 8, 6
        v_bfe_u32 v69, v10, 14, 6
        v_bfe_u32 v70, v10, 20, 6
        v_bfe_u32 v71, v10, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v36, v109, v104
        v_dot2_f32_f16 v104, v37, v109, v104
        v_dot2_f32_f16 v104, v38, v109, v104
        v_dot2_f32_f16 v104, v39, v109, v104
        v_dot2_f32_f16 v105, v40, v109, v105
        v_dot2_f32_f16 v105, v41, v109, v105
        v_dot2_f32_f16 v105, v42, v109, v105
        v_dot2_f32_f16 v105, v43, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[36:39], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[40:43], v[80:87]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v106, v104, s40, s41
        v_add_f32 v104, v104, v106
        v_permlanex16_b32 v106, v105, s40, s41
        v_add_f32 v105, v105, v106
        v_fmac_f32_dpp v88, v20, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v20, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v20, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v20, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v20, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v20, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v20, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v20, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v21, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v21, v104 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v21, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v21, v104 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v21, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v21, v104 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v21, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v21, v104 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v20, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v20, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v20, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v20, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v20, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v20, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v20, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v20, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v21, v105 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v21, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v21, v105 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v21, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v21, v105 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v21, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v21, v105 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v21, v105 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v11, 0, 6
        v_bfe_u32 v65, v11, 6, 6
        v_bfe_u32 v66, v11, 12, 6
        v_bfe_u32 v67, v11, 18, 6
        v_bfe_u32 v68, v11, 24, 6
        v_alignbit_b32 v69, v12, v11, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v12, 4, 6
        v_bfe_u32 v71, v12, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v44, v109, 0
        v_dot2_f32_f16 v104, v45, v109, v104
        v_dot2_f32_f16 v104, v46, v109, v104
        v_dot2_f32_f16 v104, v47, v109, v104
        v_dot2_f32_f16 v105, v48, v109, 0
        v_dot2_f32_f16 v105, v49, v109, v105
        v_dot2_f32_f16 v105, v50, v109, v105
        v_dot2_f32_f16 v105, v51, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[48:51], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v44, v109, v104
        v_dot2_f32_f16 v104, v45, v109, v104
        v_dot2_f32_f16 v104, v46, v109, v104
        v_dot2_f32_f16 v104, v47, v109, v104
        v_dot2_f32_f16 v105, v48, v109, v105
        v_dot2_f32_f16 v105, v49, v109, v105
        v_dot2_f32_f16 v105, v50, v109, v105
        v_dot2_f32_f16 v105, v51, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[44:47], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[48:51], v[80:87]
.Ljoin0_1:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v12, 16, 6
        v_bfe_u32 v65, v12, 22, 6
        v_alignbit_b32 v66, v13, v12, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v13, 2, 6
        v_bfe_u32 v68, v13, 8, 6
        v_bfe_u32 v69, v13, 14, 6
        v_bfe_u32 v70, v13, 20, 6
        v_bfe_u32 v71, v13, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v52, v109, v104
        v_dot2_f32_f16 v104, v53, v109, v104
        v_dot2_f32_f16 v104, v54, v109, v104
        v_dot2_f32_f16 v104, v55, v109, v104
        v_dot2_f32_f16 v105, v56, v109, v105
        v_dot2_f32_f16 v105, v57, v109, v105
        v_dot2_f32_f16 v105, v58, v109, v105
        v_dot2_f32_f16 v105, v59, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[52:55], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[56:59], v[80:87]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v106, v104, s40, s41
        v_add_f32 v104, v104, v106
        v_permlanex16_b32 v106, v105, s40, s41
        v_add_f32 v105, v105, v106
        v_fmac_f32_dpp v88, v22, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v22, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v22, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v22, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v22, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v22, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v22, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v22, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v23, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v23, v104 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v23, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v23, v104 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v23, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v23, v104 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v23, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v23, v104 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v22, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v22, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v22, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v22, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v22, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v22, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v22, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v22, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v23, v105 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v23, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v23, v105 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v23, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v23, v105 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v23, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v23, v105 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v23, v105 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[28:31], v112, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v113, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v112, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v113, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v112, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v113, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v112, s[8:9] offset:3584
        global_load_dwordx4 v[56:59], v113, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v14, 0, 6
        v_bfe_u32 v65, v14, 6, 6
        v_bfe_u32 v66, v14, 12, 6
        v_bfe_u32 v67, v14, 18, 6
        v_bfe_u32 v68, v14, 24, 6
        v_alignbit_b32 v69, v15, v14, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v15, 4, 6
        v_bfe_u32 v71, v15, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v28, v109, 0
        v_dot2_f32_f16 v104, v29, v109, v104
        v_dot2_f32_f16 v104, v30, v109, v104
        v_dot2_f32_f16 v104, v31, v109, v104
        v_dot2_f32_f16 v105, v32, v109, 0
        v_dot2_f32_f16 v105, v33, v109, v105
        v_dot2_f32_f16 v105, v34, v109, v105
        v_dot2_f32_f16 v105, v35, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v28, v109, v104
        v_dot2_f32_f16 v104, v29, v109, v104
        v_dot2_f32_f16 v104, v30, v109, v104
        v_dot2_f32_f16 v104, v31, v109, v104
        v_dot2_f32_f16 v105, v32, v109, v105
        v_dot2_f32_f16 v105, v33, v109, v105
        v_dot2_f32_f16 v105, v34, v109, v105
        v_dot2_f32_f16 v105, v35, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[28:31], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[32:35], v[80:87]
.Ljoin0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v15, 16, 6
        v_bfe_u32 v65, v15, 22, 6
        v_alignbit_b32 v66, v16, v15, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v16, 2, 6
        v_bfe_u32 v68, v16, 8, 6
        v_bfe_u32 v69, v16, 14, 6
        v_bfe_u32 v70, v16, 20, 6
        v_bfe_u32 v71, v16, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v36, v109, v104
        v_dot2_f32_f16 v104, v37, v109, v104
        v_dot2_f32_f16 v104, v38, v109, v104
        v_dot2_f32_f16 v104, v39, v109, v104
        v_dot2_f32_f16 v105, v40, v109, v105
        v_dot2_f32_f16 v105, v41, v109, v105
        v_dot2_f32_f16 v105, v42, v109, v105
        v_dot2_f32_f16 v105, v43, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[36:39], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[40:43], v[80:87]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v106, v104, s40, s41
        v_add_f32 v104, v104, v106
        v_permlanex16_b32 v106, v105, s40, s41
        v_add_f32 v105, v105, v106
        v_fmac_f32_dpp v88, v24, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v24, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v24, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v24, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v24, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v24, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v24, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v24, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v25, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v25, v104 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v25, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v25, v104 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v25, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v25, v104 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v25, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v25, v104 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v24, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v24, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v24, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v24, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v24, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v24, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v24, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v24, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v25, v105 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v25, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v25, v105 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v25, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v25, v105 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v25, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v25, v105 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v25, v105 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v17, 0, 6
        v_bfe_u32 v65, v17, 6, 6
        v_bfe_u32 v66, v17, 12, 6
        v_bfe_u32 v67, v17, 18, 6
        v_bfe_u32 v68, v17, 24, 6
        v_alignbit_b32 v69, v18, v17, 30
        v_and_b32 v69, 63, v69
        v_bfe_u32 v70, v18, 4, 6
        v_bfe_u32 v71, v18, 10, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v44, v109, 0
        v_dot2_f32_f16 v104, v45, v109, v104
        v_dot2_f32_f16 v104, v46, v109, v104
        v_dot2_f32_f16 v104, v47, v109, v104
        v_dot2_f32_f16 v105, v48, v109, 0
        v_dot2_f32_f16 v105, v49, v109, v105
        v_dot2_f32_f16 v105, v50, v109, v105
        v_dot2_f32_f16 v105, v51, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[48:51], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v44, v109, v104
        v_dot2_f32_f16 v104, v45, v109, v104
        v_dot2_f32_f16 v104, v46, v109, v104
        v_dot2_f32_f16 v104, v47, v109, v104
        v_dot2_f32_f16 v105, v48, v109, v105
        v_dot2_f32_f16 v105, v49, v109, v105
        v_dot2_f32_f16 v105, v50, v109, v105
        v_dot2_f32_f16 v105, v51, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[44:47], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[48:51], v[80:87]
.Ljoin0_3:
        // each code at its own bit of the lane's run, across a word where it must
        v_bfe_u32 v64, v18, 16, 6
        v_bfe_u32 v65, v18, 22, 6
        v_alignbit_b32 v66, v19, v18, 28
        v_and_b32 v66, 63, v66
        v_bfe_u32 v67, v19, 2, 6
        v_bfe_u32 v68, v19, 8, 6
        v_bfe_u32 v69, v19, 14, 6
        v_bfe_u32 v70, v19, 20, 6
        v_bfe_u32 v71, v19, 26, 6
        v_lshl_or_b32 v60, v66, 16, v64
        v_or_b32 v60, v107, v60
        v_lshl_or_b32 v61, v67, 16, v65
        v_or_b32 v61, v107, v61
        v_lshl_or_b32 v62, v70, 16, v68
        v_or_b32 v62, v107, v62
        v_lshl_or_b32 v63, v71, 16, v69
        v_or_b32 v63, v107, v63
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v60, v60, v108
        v_pk_add_f16 v61, v61, v108
        v_pk_add_f16 v62, v62, v108
        v_pk_add_f16 v63, v63, v108
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v104, v52, v109, v104
        v_dot2_f32_f16 v104, v53, v109, v104
        v_dot2_f32_f16 v104, v54, v109, v104
        v_dot2_f32_f16 v104, v55, v109, v104
        v_dot2_f32_f16 v105, v56, v109, v105
        v_dot2_f32_f16 v105, v57, v109, v105
        v_dot2_f32_f16 v105, v58, v109, v105
        v_dot2_f32_f16 v105, v59, v109, v105
        v_wmma_f32_16x16x16_f16 v[72:79], v[60:63], v[52:55], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[60:63], v[56:59], v[80:87]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v106, v104, s40, s41
        v_add_f32 v104, v104, v106
        v_permlanex16_b32 v106, v105, s40, s41
        v_add_f32 v105, v105, v106
        v_fmac_f32_dpp v88, v26, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v26, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v26, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v26, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v26, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v26, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v26, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v26, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v27, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v27, v104 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v27, v104 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v27, v104 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v27, v104 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v27, v104 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v27, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v27, v104 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v26, v80 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v26, v81 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v26, v82 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v26, v83 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v26, v84 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v26, v85 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v26, v86 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v26, v87 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v27, v105 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v27, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v27, v105 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v27, v105 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v27, v105 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v27, v105 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v27, v105 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v27, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v110, s26, v110
        v_add_u32 v111, s26, v111
        v_add_u32 v112, 4096, v112
        v_add_u32 v113, 4096, v113
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v118, 3, v4
        v_add_u32 v116, v115, v3
        v_mul_lo_u32 v116, s11, v116
        v_add_u32 v117, v114, v118
        v_add_u32 v116, v117, v116
        v_lshlrev_b32 v116, 2, v116
        global_store_dwordx4 v116, v[88:91], s[4:5]
        global_store_dwordx4 v116, v[92:95], s[4:5] offset:16
        v_add_u32 v116, v115, v3
        v_add_u32 v116, 16, v116
        v_mul_lo_u32 v116, s11, v116
        v_add_u32 v117, v114, v118
        v_add_u32 v116, v117, v116
        v_lshlrev_b32 v116, 2, v116
        global_store_dwordx4 v116, v[96:99], s[4:5]
        global_store_dwordx4 v116, v[100:103], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
