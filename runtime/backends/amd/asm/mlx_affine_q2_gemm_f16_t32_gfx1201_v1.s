// =============================================================================
// File: mlx_affine_q2_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 MLX affine 2-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q2_gemm_f16_t32_gfx1201_v1.s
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
        v_and_b32 v108, 1, v2
        v_lshlrev_b32 v106, 4, v108
        v_add_u32 v106, s17, v106
        v_lshrrev_b32 v107, 1, v2
        v_mul_u32_u24 v107, 32, v107
        v_add_u32 v107, s19, v107
        v_mov_b32 v99, 0x64006400
        v_mov_b32 v100, 0xe400e400
        v_mov_b32 v101, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v108, v106, v3
        v_lshrrev_b32 v109, s24, v108
        v_mul_lo_u32 v102, s23, v109
        v_and_b32 v109, s27, v108
        v_mul_lo_u32 v109, s29, v109
        v_add_u32 v102, v102, v109
        v_mul_u32_u24 v109, 16, v4
        v_add_u32 v102, v102, v109
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v108, 3, v4
        v_add_u32 v108, v3, v108
        v_and_b32 v108, 15, v108
        v_add_u32 v108, v106, v108
        v_lshrrev_b32 v109, s24, v108
        v_mul_lo_u32 v103, s23, v109
        v_and_b32 v109, s27, v108
        v_mul_lo_u32 v109, s29, v109
        v_add_u32 v103, v103, v109
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v110, 4, v1
        v_lshrrev_b32 v111, 4, v107
        v_add_u32 v108, 0, v111
        v_mul_lo_u32 v104, s20, v108
        v_add_u32 v104, v104, v110
        v_add_u32 v108, 1, v111
        v_mul_lo_u32 v105, s20, v108
        v_add_u32 v105, v105, v110
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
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
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v102, s[30:31] offset:0
        global_load_dwordx2 v[12:13], v103, s[32:33]
        global_load_dwordx2 v[14:15], v103, s[34:35]
        global_load_dwordx2 v[16:17], v103, s[36:37]
        global_load_dwordx2 v[18:19], v103, s[38:39]
        global_load_dwordx4 v[20:23], v104, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v105, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v104, s[8:9] offset:512
        global_load_dwordx4 v[32:35], v105, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v104, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v105, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v104, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v105, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v8
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v20, v101, 0
        v_dot2_f32_f16 v96, v21, v101, v96
        v_dot2_f32_f16 v96, v22, v101, v96
        v_dot2_f32_f16 v96, v23, v101, v96
        v_dot2_f32_f16 v97, v24, v101, 0
        v_dot2_f32_f16 v97, v25, v101, v97
        v_dot2_f32_f16 v97, v26, v101, v97
        v_dot2_f32_f16 v97, v27, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], 0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v8
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v28, v101, v96
        v_dot2_f32_f16 v96, v29, v101, v96
        v_dot2_f32_f16 v96, v30, v101, v96
        v_dot2_f32_f16 v96, v31, v101, v96
        v_dot2_f32_f16 v97, v32, v101, v97
        v_dot2_f32_f16 v97, v33, v101, v97
        v_dot2_f32_f16 v97, v34, v101, v97
        v_dot2_f32_f16 v97, v35, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[28:31], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[32:35], v[72:79]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v98, v96, s40, s41
        v_add_f32 v96, v96, v98
        v_permlanex16_b32 v98, v97, s40, s41
        v_add_f32 v97, v97, v98
        v_fmac_f32_dpp v80, v12, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v12, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v12, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v12, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v12, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v12, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v12, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v12, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v80, v13, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v13, v96 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v13, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v13, v96 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v13, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v13, v96 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v13, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v13, v96 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v12, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v12, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v12, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v12, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v12, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v12, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v12, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v12, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v13, v97 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v13, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v13, v97 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v13, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v13, v97 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v13, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v13, v97 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v13, v97 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v9
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v36, v101, 0
        v_dot2_f32_f16 v96, v37, v101, v96
        v_dot2_f32_f16 v96, v38, v101, v96
        v_dot2_f32_f16 v96, v39, v101, v96
        v_dot2_f32_f16 v97, v40, v101, 0
        v_dot2_f32_f16 v97, v41, v101, v97
        v_dot2_f32_f16 v97, v42, v101, v97
        v_dot2_f32_f16 v97, v43, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[40:43], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v36, v101, v96
        v_dot2_f32_f16 v96, v37, v101, v96
        v_dot2_f32_f16 v96, v38, v101, v96
        v_dot2_f32_f16 v96, v39, v101, v96
        v_dot2_f32_f16 v97, v40, v101, v97
        v_dot2_f32_f16 v97, v41, v101, v97
        v_dot2_f32_f16 v97, v42, v101, v97
        v_dot2_f32_f16 v97, v43, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[36:39], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[40:43], v[72:79]
.Ljoin0_1:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v9
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v44, v101, v96
        v_dot2_f32_f16 v96, v45, v101, v96
        v_dot2_f32_f16 v96, v46, v101, v96
        v_dot2_f32_f16 v96, v47, v101, v96
        v_dot2_f32_f16 v97, v48, v101, v97
        v_dot2_f32_f16 v97, v49, v101, v97
        v_dot2_f32_f16 v97, v50, v101, v97
        v_dot2_f32_f16 v97, v51, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[44:47], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[48:51], v[72:79]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v98, v96, s40, s41
        v_add_f32 v96, v96, v98
        v_permlanex16_b32 v98, v97, s40, s41
        v_add_f32 v97, v97, v98
        v_fmac_f32_dpp v80, v14, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v14, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v14, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v14, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v14, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v14, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v14, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v14, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v80, v15, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v15, v96 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v15, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v15, v96 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v15, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v15, v96 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v15, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v15, v96 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v14, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v14, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v14, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v14, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v14, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v14, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v14, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v14, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v15, v97 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v15, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v15, v97 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v15, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v15, v97 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v15, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v15, v97 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v15, v97 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[20:23], v104, s[8:9] offset:2048
        global_load_dwordx4 v[24:27], v105, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v104, s[8:9] offset:2560
        global_load_dwordx4 v[32:35], v105, s[8:9] offset:2560
        global_load_dwordx4 v[36:39], v104, s[8:9] offset:3072
        global_load_dwordx4 v[40:43], v105, s[8:9] offset:3072
        global_load_dwordx4 v[44:47], v104, s[8:9] offset:3584
        global_load_dwordx4 v[48:51], v105, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v10
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v20, v101, 0
        v_dot2_f32_f16 v96, v21, v101, v96
        v_dot2_f32_f16 v96, v22, v101, v96
        v_dot2_f32_f16 v96, v23, v101, v96
        v_dot2_f32_f16 v97, v24, v101, 0
        v_dot2_f32_f16 v97, v25, v101, v97
        v_dot2_f32_f16 v97, v26, v101, v97
        v_dot2_f32_f16 v97, v27, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v20, v101, v96
        v_dot2_f32_f16 v96, v21, v101, v96
        v_dot2_f32_f16 v96, v22, v101, v96
        v_dot2_f32_f16 v96, v23, v101, v96
        v_dot2_f32_f16 v97, v24, v101, v97
        v_dot2_f32_f16 v97, v25, v101, v97
        v_dot2_f32_f16 v97, v26, v101, v97
        v_dot2_f32_f16 v97, v27, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[20:23], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[24:27], v[72:79]
.Ljoin0_2:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v10
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v28, v101, v96
        v_dot2_f32_f16 v96, v29, v101, v96
        v_dot2_f32_f16 v96, v30, v101, v96
        v_dot2_f32_f16 v96, v31, v101, v96
        v_dot2_f32_f16 v97, v32, v101, v97
        v_dot2_f32_f16 v97, v33, v101, v97
        v_dot2_f32_f16 v97, v34, v101, v97
        v_dot2_f32_f16 v97, v35, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[28:31], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[32:35], v[72:79]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v98, v96, s40, s41
        v_add_f32 v96, v96, v98
        v_permlanex16_b32 v98, v97, s40, s41
        v_add_f32 v97, v97, v98
        v_fmac_f32_dpp v80, v16, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v16, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v16, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v16, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v16, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v16, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v16, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v16, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v80, v17, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v17, v96 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v17, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v17, v96 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v17, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v17, v96 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v17, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v17, v96 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v16, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v16, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v16, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v16, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v16, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v16, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v16, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v16, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v17, v97 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v17, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v17, v97 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v17, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v17, v97 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v17, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v17, v97 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v17, v97 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_and_b32 v56, 0xffff, v11
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v36, v101, 0
        v_dot2_f32_f16 v96, v37, v101, v96
        v_dot2_f32_f16 v96, v38, v101, v96
        v_dot2_f32_f16 v96, v39, v101, v96
        v_dot2_f32_f16 v97, v40, v101, 0
        v_dot2_f32_f16 v97, v41, v101, v97
        v_dot2_f32_f16 v97, v42, v101, v97
        v_dot2_f32_f16 v97, v43, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[40:43], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v36, v101, v96
        v_dot2_f32_f16 v96, v37, v101, v96
        v_dot2_f32_f16 v96, v38, v101, v96
        v_dot2_f32_f16 v96, v39, v101, v96
        v_dot2_f32_f16 v97, v40, v101, v97
        v_dot2_f32_f16 v97, v41, v101, v97
        v_dot2_f32_f16 v97, v42, v101, v97
        v_dot2_f32_f16 v97, v43, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[36:39], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[40:43], v[72:79]
.Ljoin0_3:
        // the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then
        // sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10
        v_lshrrev_b32 v56, 16, v11
        v_lshl_or_b32 v56, v56, 12, v56
        v_and_or_b32 v52, v56, s22, v99
        v_lshrrev_b32 v57, 2, v56
        v_and_or_b32 v53, v57, s22, v99
        v_lshrrev_b32 v58, 8, v56
        v_and_or_b32 v54, v58, s22, v99
        v_lshrrev_b32 v59, 10, v56
        v_and_or_b32 v55, v59, s22, v99
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v52, v52, v100
        v_pk_add_f16 v53, v53, v100
        v_pk_add_f16 v54, v54, v100
        v_pk_add_f16 v55, v55, v100
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v96, v44, v101, v96
        v_dot2_f32_f16 v96, v45, v101, v96
        v_dot2_f32_f16 v96, v46, v101, v96
        v_dot2_f32_f16 v96, v47, v101, v96
        v_dot2_f32_f16 v97, v48, v101, v97
        v_dot2_f32_f16 v97, v49, v101, v97
        v_dot2_f32_f16 v97, v50, v101, v97
        v_dot2_f32_f16 v97, v51, v101, v97
        v_wmma_f32_16x16x16_f16 v[64:71], v[52:55], v[44:47], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[52:55], v[48:51], v[72:79]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v98, v96, s40, s41
        v_add_f32 v96, v96, v98
        v_permlanex16_b32 v98, v97, s40, s41
        v_add_f32 v97, v97, v98
        v_fmac_f32_dpp v80, v18, v64 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v18, v65 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v18, v66 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v18, v67 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v18, v68 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v18, v69 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v18, v70 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v18, v71 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v80, v19, v96 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v81, v19, v96 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v82, v19, v96 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v83, v19, v96 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v84, v19, v96 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v85, v19, v96 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v86, v19, v96 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v87, v19, v96 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v18, v72 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v18, v73 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v18, v74 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v18, v75 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v18, v76 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v18, v77 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v18, v78 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v18, v79 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v88, v19, v97 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v89, v19, v97 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v90, v19, v97 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v91, v19, v97 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v19, v97 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v19, v97 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v19, v97 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v19, v97 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v102, s26, v102
        v_add_u32 v103, s26, v103
        v_add_u32 v104, 4096, v104
        v_add_u32 v105, 4096, v105
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v110, 3, v4
        v_add_u32 v108, v107, v3
        v_mul_lo_u32 v108, s11, v108
        v_add_u32 v109, v106, v110
        v_add_u32 v108, v109, v108
        v_lshlrev_b32 v108, 2, v108
        global_store_dwordx4 v108, v[80:83], s[4:5]
        global_store_dwordx4 v108, v[84:87], s[4:5] offset:16
        v_add_u32 v108, v107, v3
        v_add_u32 v108, 16, v108
        v_mul_lo_u32 v108, s11, v108
        v_add_u32 v109, v106, v110
        v_add_u32 v108, v109, v108
        v_lshlrev_b32 v108, 2, v108
        global_store_dwordx4 v108, v[88:91], s[4:5]
        global_store_dwordx4 v108, v[92:95], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
