// =============================================================================
// File: mlx_affine_q8_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 MLX affine 8-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_q8_gemm_f16_t32_gfx1201_v1.s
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
        v_and_b32 v120, 1, v2
        v_lshlrev_b32 v118, 4, v120
        v_add_u32 v118, s17, v118
        v_lshrrev_b32 v119, 1, v2
        v_mul_u32_u24 v119, 32, v119
        v_add_u32 v119, s19, v119
        v_mov_b32 v111, 0x64006400
        v_mov_b32 v112, 0xe400e400
        v_mov_b32 v113, 0x3c003c00
        // this lane's row, and where its half of every contraction step begins
        v_add_u32 v120, v118, v3
        v_lshrrev_b32 v121, s24, v120
        v_mul_lo_u32 v114, s23, v121
        v_and_b32 v121, s27, v120
        v_mul_lo_u32 v121, s29, v121
        v_add_u32 v114, v114, v121
        v_mul_u32_u24 v121, 64, v4
        v_add_u32 v114, v114, v121
        // the row whose pair this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v120, 3, v4
        v_add_u32 v120, v3, v120
        v_and_b32 v120, 15, v120
        v_add_u32 v120, v118, v120
        v_lshrrev_b32 v121, s24, v120
        v_mul_lo_u32 v115, s23, v121
        v_and_b32 v121, s27, v120
        v_mul_lo_u32 v121, s29, v121
        v_add_u32 v115, v115, v121
        // The activation tile is lane-major: the sixteen bytes a lane reads for one
        // contraction step sit at sixteen times the lane in a 512-byte tile.
        v_lshlrev_b32 v122, 4, v1
        v_lshrrev_b32 v123, 4, v119
        v_add_u32 v120, 0, v123
        v_mul_lo_u32 v116, s20, v120
        v_add_u32 v116, v116, v122
        v_add_u32 v120, 1, v123
        v_mul_lo_u32 v117, s20, v120
        v_add_u32 v117, v117, v122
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
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        s_mov_b32 s21, 0
.Lstep:
        global_load_dwordx4 v[8:11], v114, s[30:31] offset:0
        global_load_dwordx4 v[12:15], v114, s[30:31] offset:16
        global_load_dwordx4 v[16:19], v114, s[30:31] offset:32
        global_load_dwordx4 v[20:23], v114, s[30:31] offset:48
        global_load_dwordx2 v[24:25], v115, s[32:33]
        global_load_dwordx2 v[26:27], v115, s[34:35]
        global_load_dwordx2 v[28:29], v115, s[36:37]
        global_load_dwordx2 v[30:31], v115, s[38:39]
        global_load_dwordx4 v[32:35], v116, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v117, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v116, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v117, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v116, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v117, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v116, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v117, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v8, s22, v111
        v_lshrrev_b32 v68, 8, v8
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v9, s22, v111
        v_lshrrev_b32 v69, 8, v9
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v32, v113, 0
        v_dot2_f32_f16 v108, v33, v113, v108
        v_dot2_f32_f16 v108, v34, v113, v108
        v_dot2_f32_f16 v108, v35, v113, v108
        v_dot2_f32_f16 v109, v36, v113, 0
        v_dot2_f32_f16 v109, v37, v113, v109
        v_dot2_f32_f16 v109, v38, v113, v109
        v_dot2_f32_f16 v109, v39, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], 0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v10, s22, v111
        v_lshrrev_b32 v68, 8, v10
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v11, s22, v111
        v_lshrrev_b32 v69, 8, v11
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v40, v113, v108
        v_dot2_f32_f16 v108, v41, v113, v108
        v_dot2_f32_f16 v108, v42, v113, v108
        v_dot2_f32_f16 v108, v43, v113, v108
        v_dot2_f32_f16 v109, v44, v113, v109
        v_dot2_f32_f16 v109, v45, v113, v109
        v_dot2_f32_f16 v109, v46, v113, v109
        v_dot2_f32_f16 v109, v47, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[40:43], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[44:47], v[84:91]
        // does a group end with sub-block 0?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_0
        // the group's end at sub-block 0: the token's sum, then s * P + b * X
        v_permlanex16_b32 v110, v108, s40, s41
        v_add_f32 v108, v108, v110
        v_permlanex16_b32 v110, v109, s40, s41
        v_add_f32 v109, v109, v110
        v_fmac_f32_dpp v92, v24, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v24, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v24, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v24, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v24, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v24, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v24, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v24, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v25, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v25, v108 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v25, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v25, v108 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v25, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v25, v108 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v25, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v25, v108 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v24, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v24, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v24, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v24, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v24, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v24, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v24, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v24, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v25, v109 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v25, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v25, v109 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v25, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v25, v109 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v25, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v25, v109 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v25, v109 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_0:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v12, s22, v111
        v_lshrrev_b32 v68, 8, v12
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v13, s22, v111
        v_lshrrev_b32 v69, 8, v13
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // does sub-block 1 start a group, or carry the one before it?
        s_and_b32 s43, 1, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_1
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v48, v113, 0
        v_dot2_f32_f16 v108, v49, v113, v108
        v_dot2_f32_f16 v108, v50, v113, v108
        v_dot2_f32_f16 v108, v51, v113, v108
        v_dot2_f32_f16 v109, v52, v113, 0
        v_dot2_f32_f16 v109, v53, v113, v109
        v_dot2_f32_f16 v109, v54, v113, v109
        v_dot2_f32_f16 v109, v55, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[52:55], 0
        s_branch .Ljoin0_1
.Lcarry0_1:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v48, v113, v108
        v_dot2_f32_f16 v108, v49, v113, v108
        v_dot2_f32_f16 v108, v50, v113, v108
        v_dot2_f32_f16 v108, v51, v113, v108
        v_dot2_f32_f16 v109, v52, v113, v109
        v_dot2_f32_f16 v109, v53, v113, v109
        v_dot2_f32_f16 v109, v54, v113, v109
        v_dot2_f32_f16 v109, v55, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[48:51], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[52:55], v[84:91]
.Ljoin0_1:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v14, s22, v111
        v_lshrrev_b32 v68, 8, v14
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v15, s22, v111
        v_lshrrev_b32 v69, 8, v15
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v56, v113, v108
        v_dot2_f32_f16 v108, v57, v113, v108
        v_dot2_f32_f16 v108, v58, v113, v108
        v_dot2_f32_f16 v108, v59, v113, v108
        v_dot2_f32_f16 v109, v60, v113, v109
        v_dot2_f32_f16 v109, v61, v113, v109
        v_dot2_f32_f16 v109, v62, v113, v109
        v_dot2_f32_f16 v109, v63, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[56:59], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[60:63], v[84:91]
        // does a group end with sub-block 1?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_1
        // the group's end at sub-block 1: the token's sum, then s * P + b * X
        v_permlanex16_b32 v110, v108, s40, s41
        v_add_f32 v108, v108, v110
        v_permlanex16_b32 v110, v109, s40, s41
        v_add_f32 v109, v109, v110
        v_fmac_f32_dpp v92, v26, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v26, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v26, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v26, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v26, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v26, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v26, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v26, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v27, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v27, v108 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v27, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v27, v108 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v27, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v27, v108 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v27, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v27, v108 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v26, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v26, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v26, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v26, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v26, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v26, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v26, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v26, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v27, v109 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v27, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v27, v109 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v27, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v27, v109 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v27, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v27, v109 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v27, v109 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_1:
        global_load_dwordx4 v[32:35], v116, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v117, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v116, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v117, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v116, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v117, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v116, s[8:9] offset:3584
        global_load_dwordx4 v[60:63], v117, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v16, s22, v111
        v_lshrrev_b32 v68, 8, v16
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v17, s22, v111
        v_lshrrev_b32 v69, 8, v17
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // does sub-block 2 start a group, or carry the one before it?
        s_and_b32 s43, 2, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_2
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v32, v113, 0
        v_dot2_f32_f16 v108, v33, v113, v108
        v_dot2_f32_f16 v108, v34, v113, v108
        v_dot2_f32_f16 v108, v35, v113, v108
        v_dot2_f32_f16 v109, v36, v113, 0
        v_dot2_f32_f16 v109, v37, v113, v109
        v_dot2_f32_f16 v109, v38, v113, v109
        v_dot2_f32_f16 v109, v39, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], 0
        s_branch .Ljoin0_2
.Lcarry0_2:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v32, v113, v108
        v_dot2_f32_f16 v108, v33, v113, v108
        v_dot2_f32_f16 v108, v34, v113, v108
        v_dot2_f32_f16 v108, v35, v113, v108
        v_dot2_f32_f16 v109, v36, v113, v109
        v_dot2_f32_f16 v109, v37, v113, v109
        v_dot2_f32_f16 v109, v38, v113, v109
        v_dot2_f32_f16 v109, v39, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[32:35], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[36:39], v[84:91]
.Ljoin0_2:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v18, s22, v111
        v_lshrrev_b32 v68, 8, v18
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v19, s22, v111
        v_lshrrev_b32 v69, 8, v19
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v40, v113, v108
        v_dot2_f32_f16 v108, v41, v113, v108
        v_dot2_f32_f16 v108, v42, v113, v108
        v_dot2_f32_f16 v108, v43, v113, v108
        v_dot2_f32_f16 v109, v44, v113, v109
        v_dot2_f32_f16 v109, v45, v113, v109
        v_dot2_f32_f16 v109, v46, v113, v109
        v_dot2_f32_f16 v109, v47, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[40:43], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[44:47], v[84:91]
        // does a group end with sub-block 2?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lkeep0_2
        // the group's end at sub-block 2: the token's sum, then s * P + b * X
        v_permlanex16_b32 v110, v108, s40, s41
        v_add_f32 v108, v108, v110
        v_permlanex16_b32 v110, v109, s40, s41
        v_add_f32 v109, v109, v110
        v_fmac_f32_dpp v92, v28, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v28, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v28, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v28, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v28, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v28, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v28, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v28, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v29, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v29, v108 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v29, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v29, v108 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v29, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v29, v108 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v29, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v29, v108 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v28, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v28, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v28, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v28, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v28, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v28, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v28, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v28, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v29, v109 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v29, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v29, v109 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v29, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v29, v109 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v29, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v29, v109 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v29, v109 row_share:7 row_mask:0xf bank_mask:0xf
.Lkeep0_2:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v20, s22, v111
        v_lshrrev_b32 v68, 8, v20
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v21, s22, v111
        v_lshrrev_b32 v69, 8, v21
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // does sub-block 3 start a group, or carry the one before it?
        s_and_b32 s43, 3, s42
        s_cmp_eq_u32 s43, 0
        s_cbranch_scc0 .Lcarry0_3
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v48, v113, 0
        v_dot2_f32_f16 v108, v49, v113, v108
        v_dot2_f32_f16 v108, v50, v113, v108
        v_dot2_f32_f16 v108, v51, v113, v108
        v_dot2_f32_f16 v109, v52, v113, 0
        v_dot2_f32_f16 v109, v53, v113, v109
        v_dot2_f32_f16 v109, v54, v113, v109
        v_dot2_f32_f16 v109, v55, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[48:51], 0
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[52:55], 0
        s_branch .Ljoin0_3
.Lcarry0_3:
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v48, v113, v108
        v_dot2_f32_f16 v108, v49, v113, v108
        v_dot2_f32_f16 v108, v50, v113, v108
        v_dot2_f32_f16 v108, v51, v113, v108
        v_dot2_f32_f16 v109, v52, v113, v109
        v_dot2_f32_f16 v109, v53, v113, v109
        v_dot2_f32_f16 v109, v54, v113, v109
        v_dot2_f32_f16 v109, v55, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[48:51], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[52:55], v[84:91]
.Ljoin0_3:
        // bytes zero and two of a word under one mask, then one and three
        v_and_or_b32 v64, v22, s22, v111
        v_lshrrev_b32 v68, 8, v22
        v_and_or_b32 v65, v68, s22, v111
        v_and_or_b32 v66, v23, s22, v111
        v_lshrrev_b32 v69, 8, v23
        v_and_or_b32 v67, v69, s22, v111
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v64, v64, v112
        v_pk_add_f16 v65, v65, v112
        v_pk_add_f16 v66, v66, v112
        v_pk_add_f16 v67, v67, v112
        // this half of the token's activations, summed for the bias
        v_dot2_f32_f16 v108, v56, v113, v108
        v_dot2_f32_f16 v108, v57, v113, v108
        v_dot2_f32_f16 v108, v58, v113, v108
        v_dot2_f32_f16 v108, v59, v113, v108
        v_dot2_f32_f16 v109, v60, v113, v109
        v_dot2_f32_f16 v109, v61, v113, v109
        v_dot2_f32_f16 v109, v62, v113, v109
        v_dot2_f32_f16 v109, v63, v113, v109
        v_wmma_f32_16x16x16_f16 v[76:83], v[64:67], v[56:59], v[76:83]
        v_wmma_f32_16x16x16_f16 v[84:91], v[64:67], v[60:63], v[84:91]
        // the group's end at sub-block 3: the token's sum, then s * P + b * X
        v_permlanex16_b32 v110, v108, s40, s41
        v_add_f32 v108, v108, v110
        v_permlanex16_b32 v110, v109, s40, s41
        v_add_f32 v109, v109, v110
        v_fmac_f32_dpp v92, v30, v76 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v30, v77 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v30, v78 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v30, v79 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v30, v80 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v30, v81 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v30, v82 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v30, v83 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v92, v31, v108 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v93, v31, v108 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v94, v31, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v95, v31, v108 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v96, v31, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v97, v31, v108 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v98, v31, v108 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v99, v31, v108 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v30, v84 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v30, v85 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v30, v86 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v30, v87 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v30, v88 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v30, v89 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v30, v90 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v30, v91 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v100, v31, v109 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v101, v31, v109 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v102, v31, v109 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v103, v31, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v104, v31, v109 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v105, v31, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v31, v109 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v31, v109 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v114, s26, v114
        v_add_u32 v115, s26, v115
        v_add_u32 v116, 4096, v116
        v_add_u32 v117, 4096, v117
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lstep
        // the result, token major
        v_lshlrev_b32 v122, 3, v4
        v_add_u32 v120, v119, v3
        v_mul_lo_u32 v120, s11, v120
        v_add_u32 v121, v118, v122
        v_add_u32 v120, v121, v120
        v_lshlrev_b32 v120, 2, v120
        global_store_dwordx4 v120, v[92:95], s[4:5]
        global_store_dwordx4 v120, v[96:99], s[4:5] offset:16
        v_add_u32 v120, v119, v3
        v_add_u32 v120, 16, v120
        v_mul_lo_u32 v120, s11, v120
        v_add_u32 v121, v118, v122
        v_add_u32 v120, v121, v120
        v_lshlrev_b32 v120, 2, v120
        global_store_dwordx4 v120, v[100:103], s[4:5]
        global_store_dwordx4 v120, v[104:107], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
