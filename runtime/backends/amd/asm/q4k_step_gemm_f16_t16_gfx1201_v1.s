// =============================================================================
// File: q4k_step_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18). The nibble codes enter the matrix instruction as exact integers, a sub-block of thirty-two values at a time; each sub-block's partial product is scaled by d * sc and its activation sum biased by -dmin * m in single precision, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_step_gemm_f16_t16_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] weights, s[8:9] activations, s10 steps (even: the slices cut it in two), s11 rows,
        // s12/s13 the token groups' shift and mask, s24 the row interleave
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x78
        // VoxCPM2's epilogue (vox::PRODUCT_EPILOGUE_ARGUMENT, zero none)
        s_load_dwordx4 s[44:47], s[0:1], 0x88
        s_load_dwordx8 s[48:55], s[0:1], 0x98
        s_load_dwordx2 s[56:57], s[0:1], 0xb8
        s_wait_kmcnt 0x0
        s_and_b32 s58, s44, 0xff
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 4
        // A row group's steps sit together: a row is its group's base and its place inside.
        s_mul_i32 s23, s10, 144
        s_lshl_b32 s23, s23, s24
        s_lshl_b32 s26, 144, s24
        s_lshl_b32 s27, 1, s24
        s_add_i32 s27, s27, -1
        // one tile of sixteen tokens: steps * 256 columns * 16 tokens * 2 bytes
        s_lshl_b32 s20, s10, 13
        // the selectors that hand each lane its partner in the other half of the wave
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        v_and_b32 v140, 1, v2
        v_lshlrev_b32 v138, 4, v140
        v_add_u32 v138, s17, v138
        v_mov_b32 v139, s19
        v_mov_b32 v132, 0x64006400
        v_mov_b32 v133, 0xe400e400
        v_mov_b32 v134, 0x3c003c00
        // this lane's row, read through the epilogue's pairing, and its sixteen bytes of a chunk
        v_add_u32 v140, v138, v3
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v141, 4, v140
        v_lshlrev_b32 v141, 3, v141
        v_bfe_u32 v142, v140, 3, 1
        v_lshl_add_u32 v141, v142, 2, v141
        v_and_b32 v142, 3, v140
        v_add_nc_u32 v141, v141, v142
        v_bfe_u32 v142, v140, 2, 1
        v_mul_u32_u24 v142, s48, v142
        v_add_nc_u32 v140, v141, v142
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v141, 0xffffff80, v140
        v_bfe_u32 v142, v140, 4, 3
        v_lshl_add_u32 v141, v142, 3, v141
        v_bfe_u32 v142, v140, 3, 1
        v_lshl_add_u32 v141, v142, 2, v141
        v_and_b32 v142, 3, v140
        v_add_nc_u32 v141, v141, v142
        v_bfe_u32 v142, v140, 2, 1
        v_lshl_add_u32 v141, v142, 6, v141
        v_cmp_gt_u32 vcc_lo, 2304, v140
        v_cndmask_b32 v140, v140, v141, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v141, s24, v140
        v_mul_lo_u32 v135, s23, v141
        v_and_b32 v141, s27, v140
        v_mul_u32_u24 v141, 144, v141
        v_add_u32 v135, v135, v141
        v_lshlrev_b32 v141, 4, v4
        v_add_u32 v135, v135, v141
        // the row whose scales this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v140, 3, v4
        v_add_u32 v140, v3, v140
        v_and_b32 v140, 15, v140
        v_add_u32 v140, v138, v140
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read1
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated1
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v141, 4, v140
        v_lshlrev_b32 v141, 3, v141
        v_bfe_u32 v142, v140, 3, 1
        v_lshl_add_u32 v141, v142, 2, v141
        v_and_b32 v142, 3, v140
        v_add_nc_u32 v141, v141, v142
        v_bfe_u32 v142, v140, 2, 1
        v_mul_u32_u24 v142, s48, v142
        v_add_nc_u32 v140, v141, v142
        s_branch .Lrow_read1
.Lrow_rotated1:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v141, 0xffffff80, v140
        v_bfe_u32 v142, v140, 4, 3
        v_lshl_add_u32 v141, v142, 3, v141
        v_bfe_u32 v142, v140, 3, 1
        v_lshl_add_u32 v141, v142, 2, v141
        v_and_b32 v142, 3, v140
        v_add_nc_u32 v141, v141, v142
        v_bfe_u32 v142, v140, 2, 1
        v_lshl_add_u32 v141, v142, 6, v141
        v_cmp_gt_u32 vcc_lo, 2304, v140
        v_cndmask_b32 v140, v140, v141, vcc_lo
.Lrow_read1:
        v_lshrrev_b32 v141, s24, v140
        v_mul_lo_u32 v136, s23, v141
        v_and_b32 v141, s27, v140
        v_mul_u32_u24 v141, 144, v141
        v_add_u32 v136, v136, v141
        // The activation tile is lane-major; this lane reads the tile's contraction step 2j + h, its half
        // A or B: sixteen times its column lane, 512 times its half.
        v_lshlrev_b32 v142, 4, v3
        v_lshl_add_u32 v142, v4, 9, v142
        v_lshrrev_b32 v141, 4, v139
        v_add_u32 v140, 0, v141
        v_mul_lo_u32 v137, s20, v140
        v_add_u32 v137, v137, v142
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        s_mov_b32 s21, 0
        // **The contraction cut in two**: 4 waves, this wave's slice (its wave over 2) begins at its share of the steps; the second slice's totals cross 2048 bytes of local memory
        v_readfirstlane_b32 s36, v2
        s_lshr_b32 s36, s36, 1
        s_lshr_b32 s22, s10, 1
        s_mul_i32 s37, s36, s22
        s_mul_i32 s38, s37, s26
        v_add_u32 v135, s38, v135
        v_add_u32 v136, s38, v136
        s_lshl_b32 s39, s37, 13
        v_add_u32 v137, s39, v137
        // **Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the
        // step's header with the step's first) while this one is spent, the next step's first with the last.
        global_load_dwordx4 v[8:11], v135, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v135, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v136, s[6:7]
        global_load_dwordx4 v[28:31], v137, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v137, s[8:9] offset:256
        global_load_dwordx4 v[36:39], v137, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v137, s[8:9] offset:1280
        global_load_dwordx4 v[44:47], v137, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v137, s[8:9] offset:2304
        global_load_dwordx4 v[52:55], v137, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v137, s[8:9] offset:3328
.Lstep:
        global_load_dwordx4 v[16:19], v135, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v135, s[6:7] offset:112
        global_load_dwordx4 v[60:63], v137, s[8:9] offset:4096
        global_load_dwordx4 v[64:67], v137, s[8:9] offset:4352
        global_load_dwordx4 v[68:71], v137, s[8:9] offset:5120
        global_load_dwordx4 v[72:75], v137, s[8:9] offset:5376
        global_load_dwordx4 v[76:79], v137, s[8:9] offset:6144
        global_load_dwordx4 v[80:83], v137, s[8:9] offset:6400
        global_load_dwordx4 v[84:87], v137, s[8:9] offset:7168
        global_load_dwordx4 v[88:91], v137, s[8:9] offset:7424
        s_wait_loadcnt 0xa
        // the partner row's header: d and -dmin in f32, then each sub-block's six-bit pair
        v_cvt_f32_f16 v140, v24
        v_lshrrev_b32 v141, 16, v24
        v_cvt_f32_f16 v141, v141
        v_xor_b32 v141, 0x80000000, v141
        v_bfe_u32 v116, v25, 0, 6
        v_bfe_u32 v124, v26, 0, 6
        v_cvt_f32_u32 v116, v116
        v_cvt_f32_u32 v124, v124
        v_mul_f32 v116, v140, v116
        v_mul_f32 v124, v141, v124
        v_bfe_u32 v117, v25, 8, 6
        v_bfe_u32 v125, v26, 8, 6
        v_cvt_f32_u32 v117, v117
        v_cvt_f32_u32 v125, v125
        v_mul_f32 v117, v140, v117
        v_mul_f32 v125, v141, v125
        v_bfe_u32 v118, v25, 16, 6
        v_bfe_u32 v126, v26, 16, 6
        v_cvt_f32_u32 v118, v118
        v_cvt_f32_u32 v126, v126
        v_mul_f32 v118, v140, v118
        v_mul_f32 v126, v141, v126
        v_bfe_u32 v119, v25, 24, 6
        v_bfe_u32 v127, v26, 24, 6
        v_cvt_f32_u32 v119, v119
        v_cvt_f32_u32 v127, v127
        v_mul_f32 v119, v140, v119
        v_mul_f32 v127, v141, v127
        v_bfe_u32 v120, v27, 0, 4
        v_bfe_u32 v142, v25, 6, 2
        v_lshl_or_b32 v120, v142, 4, v120
        v_bfe_u32 v128, v27, 4, 4
        v_bfe_u32 v142, v26, 6, 2
        v_lshl_or_b32 v128, v142, 4, v128
        v_cvt_f32_u32 v120, v120
        v_cvt_f32_u32 v128, v128
        v_mul_f32 v120, v140, v120
        v_mul_f32 v128, v141, v128
        v_bfe_u32 v121, v27, 8, 4
        v_bfe_u32 v142, v25, 14, 2
        v_lshl_or_b32 v121, v142, 4, v121
        v_bfe_u32 v129, v27, 12, 4
        v_bfe_u32 v142, v26, 14, 2
        v_lshl_or_b32 v129, v142, 4, v129
        v_cvt_f32_u32 v121, v121
        v_cvt_f32_u32 v129, v129
        v_mul_f32 v121, v140, v121
        v_mul_f32 v129, v141, v129
        v_bfe_u32 v122, v27, 16, 4
        v_bfe_u32 v142, v25, 22, 2
        v_lshl_or_b32 v122, v142, 4, v122
        v_bfe_u32 v130, v27, 20, 4
        v_bfe_u32 v142, v26, 22, 2
        v_lshl_or_b32 v130, v142, 4, v130
        v_cvt_f32_u32 v122, v122
        v_cvt_f32_u32 v130, v130
        v_mul_f32 v122, v140, v122
        v_mul_f32 v130, v141, v130
        v_bfe_u32 v123, v27, 24, 4
        v_bfe_u32 v142, v25, 30, 2
        v_lshl_or_b32 v123, v142, 4, v123
        v_bfe_u32 v131, v27, 28, 4
        v_bfe_u32 v142, v26, 30, 2
        v_lshl_or_b32 v131, v142, 4, v131
        v_cvt_f32_u32 v123, v123
        v_cvt_f32_u32 v131, v131
        v_mul_f32 v123, v140, v123
        v_mul_f32 v131, v141, v131
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v8
        v_and_b32 v97, 0x0f0f0f0f, v9
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v28, v134, 0
        v_dot2_f32_f16 v114, v29, v134, v114
        v_dot2_f32_f16 v114, v30, v134, v114
        v_dot2_f32_f16 v114, v31, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[28:31], 0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v10
        v_and_b32 v97, 0x0f0f0f0f, v11
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v32, v134, v114
        v_dot2_f32_f16 v114, v33, v134, v114
        v_dot2_f32_f16 v114, v34, v134, v114
        v_dot2_f32_f16 v114, v35, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[32:35], v[98:105]
        // sub-block 0's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v116, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v116, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v116, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v116, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v116, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v116, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v116, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v116, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v124, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v124, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v124, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v124, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v124, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v124, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v124, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v124, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v8
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v9
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v36, v134, 0
        v_dot2_f32_f16 v114, v37, v134, v114
        v_dot2_f32_f16 v114, v38, v134, v114
        v_dot2_f32_f16 v114, v39, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[36:39], 0
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v10
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v11
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v40, v134, v114
        v_dot2_f32_f16 v114, v41, v134, v114
        v_dot2_f32_f16 v114, v42, v134, v114
        v_dot2_f32_f16 v114, v43, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[40:43], v[98:105]
        // sub-block 1's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v117, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v117, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v117, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v117, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v117, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v117, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v117, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v117, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v125, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v125, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v125, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v125, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v125, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v125, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v125, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v125, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v12
        v_and_b32 v97, 0x0f0f0f0f, v13
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v44, v134, 0
        v_dot2_f32_f16 v114, v45, v134, v114
        v_dot2_f32_f16 v114, v46, v134, v114
        v_dot2_f32_f16 v114, v47, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[44:47], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v14
        v_and_b32 v97, 0x0f0f0f0f, v15
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v48, v134, v114
        v_dot2_f32_f16 v114, v49, v134, v114
        v_dot2_f32_f16 v114, v50, v134, v114
        v_dot2_f32_f16 v114, v51, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[48:51], v[98:105]
        // sub-block 2's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v118, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v118, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v118, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v118, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v118, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v118, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v118, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v118, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v126, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v126, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v126, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v126, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v126, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v126, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v126, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v126, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v12
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v13
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v52, v134, 0
        v_dot2_f32_f16 v114, v53, v134, v114
        v_dot2_f32_f16 v114, v54, v134, v114
        v_dot2_f32_f16 v114, v55, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[52:55], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v14
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v15
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v56, v134, v114
        v_dot2_f32_f16 v114, v57, v134, v114
        v_dot2_f32_f16 v114, v58, v134, v114
        v_dot2_f32_f16 v114, v59, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[56:59], v[98:105]
        // sub-block 3's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v119, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v119, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v119, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v119, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v119, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v119, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v119, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v119, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v127, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v127, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v127, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v127, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v127, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v127, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v127, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v127, v114 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v137, 8192, v137
        v_add_u32 v135, s26, v135
        v_add_u32 v136, s26, v136
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc0 .Llast
        global_load_dwordx4 v[8:11], v135, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v135, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v136, s[6:7]
        global_load_dwordx4 v[28:31], v137, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v137, s[8:9] offset:256
        global_load_dwordx4 v[36:39], v137, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v137, s[8:9] offset:1280
        global_load_dwordx4 v[44:47], v137, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v137, s[8:9] offset:2304
        global_load_dwordx4 v[52:55], v137, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v137, s[8:9] offset:3328
        s_wait_loadcnt 0xb
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v16
        v_and_b32 v97, 0x0f0f0f0f, v17
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v60, v134, 0
        v_dot2_f32_f16 v114, v61, v134, v114
        v_dot2_f32_f16 v114, v62, v134, v114
        v_dot2_f32_f16 v114, v63, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v18
        v_and_b32 v97, 0x0f0f0f0f, v19
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v64, v134, v114
        v_dot2_f32_f16 v114, v65, v134, v114
        v_dot2_f32_f16 v114, v66, v134, v114
        v_dot2_f32_f16 v114, v67, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[64:67], v[98:105]
        // sub-block 4's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v120, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v120, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v120, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v120, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v120, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v120, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v120, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v120, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v128, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v128, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v128, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v128, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v128, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v128, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v128, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v128, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v16
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v17
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v68, v134, 0
        v_dot2_f32_f16 v114, v69, v134, v114
        v_dot2_f32_f16 v114, v70, v134, v114
        v_dot2_f32_f16 v114, v71, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[68:71], 0
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v18
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v19
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v72, v134, v114
        v_dot2_f32_f16 v114, v73, v134, v114
        v_dot2_f32_f16 v114, v74, v134, v114
        v_dot2_f32_f16 v114, v75, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[72:75], v[98:105]
        // sub-block 5's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v121, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v121, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v121, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v121, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v121, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v121, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v121, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v121, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v129, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v129, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v129, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v129, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v129, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v129, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v129, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v129, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v20
        v_and_b32 v97, 0x0f0f0f0f, v21
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v76, v134, 0
        v_dot2_f32_f16 v114, v77, v134, v114
        v_dot2_f32_f16 v114, v78, v134, v114
        v_dot2_f32_f16 v114, v79, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v22
        v_and_b32 v97, 0x0f0f0f0f, v23
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v80, v134, v114
        v_dot2_f32_f16 v114, v81, v134, v114
        v_dot2_f32_f16 v114, v82, v134, v114
        v_dot2_f32_f16 v114, v83, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[80:83], v[98:105]
        // sub-block 6's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v122, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v122, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v122, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v122, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v122, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v122, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v122, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v122, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v130, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v130, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v130, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v130, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v130, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v130, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v130, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v130, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v20
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v21
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v84, v134, 0
        v_dot2_f32_f16 v114, v85, v134, v114
        v_dot2_f32_f16 v114, v86, v134, v114
        v_dot2_f32_f16 v114, v87, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[84:87], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v22
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v23
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v88, v134, v114
        v_dot2_f32_f16 v114, v89, v134, v114
        v_dot2_f32_f16 v114, v90, v134, v114
        v_dot2_f32_f16 v114, v91, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[88:91], v[98:105]
        // sub-block 7's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v123, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v123, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v123, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v123, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v123, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v123, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v123, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v123, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v131, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v131, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v131, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v131, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v131, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v131, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v131, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v131, v114 row_share:7 row_mask:0xf bank_mask:0xf
        s_branch .Lstep
.Llast:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v16
        v_and_b32 v97, 0x0f0f0f0f, v17
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v60, v134, 0
        v_dot2_f32_f16 v114, v61, v134, v114
        v_dot2_f32_f16 v114, v62, v134, v114
        v_dot2_f32_f16 v114, v63, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v18
        v_and_b32 v97, 0x0f0f0f0f, v19
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v64, v134, v114
        v_dot2_f32_f16 v114, v65, v134, v114
        v_dot2_f32_f16 v114, v66, v134, v114
        v_dot2_f32_f16 v114, v67, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[64:67], v[98:105]
        // sub-block 4's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v120, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v120, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v120, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v120, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v120, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v120, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v120, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v120, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v128, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v128, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v128, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v128, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v128, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v128, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v128, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v128, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v16
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v17
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v68, v134, 0
        v_dot2_f32_f16 v114, v69, v134, v114
        v_dot2_f32_f16 v114, v70, v134, v114
        v_dot2_f32_f16 v114, v71, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[68:71], 0
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v18
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v19
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v72, v134, v114
        v_dot2_f32_f16 v114, v73, v134, v114
        v_dot2_f32_f16 v114, v74, v134, v114
        v_dot2_f32_f16 v114, v75, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[72:75], v[98:105]
        // sub-block 5's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v121, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v121, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v121, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v121, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v121, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v121, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v121, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v121, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v129, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v129, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v129, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v129, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v129, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v129, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v129, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v129, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v20
        v_and_b32 v97, 0x0f0f0f0f, v21
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v76, v134, 0
        v_dot2_f32_f16 v114, v77, v134, v114
        v_dot2_f32_f16 v114, v78, v134, v114
        v_dot2_f32_f16 v114, v79, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v22
        v_and_b32 v97, 0x0f0f0f0f, v23
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v80, v134, v114
        v_dot2_f32_f16 v114, v81, v134, v114
        v_dot2_f32_f16 v114, v82, v134, v114
        v_dot2_f32_f16 v114, v83, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[80:83], v[98:105]
        // sub-block 6's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v122, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v122, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v122, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v122, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v122, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v122, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v122, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v122, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v130, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v130, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v130, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v130, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v130, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v130, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v130, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v130, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v20
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v21
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v84, v134, 0
        v_dot2_f32_f16 v114, v85, v134, v114
        v_dot2_f32_f16 v114, v86, v134, v114
        v_dot2_f32_f16 v114, v87, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[84:87], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v22
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v23
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v132, v96, 0x05020500
        v_perm_b32 v93, v132, v96, 0x05030501
        v_perm_b32 v94, v132, v97, 0x05020500
        v_perm_b32 v95, v132, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v133
        v_pk_add_f16 v93, v93, v133
        v_pk_add_f16 v94, v94, v133
        v_pk_add_f16 v95, v95, v133
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v114, v88, v134, v114
        v_dot2_f32_f16 v114, v89, v134, v114
        v_dot2_f32_f16 v114, v90, v134, v114
        v_dot2_f32_f16 v114, v91, v134, v114
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[88:91], v[98:105]
        // sub-block 7's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v115, v114, s40, s41
        v_add_f32 v114, v114, v115
        v_fmac_f32_dpp v106, v123, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v123, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v123, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v123, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v123, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v123, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v123, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v123, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v106, v131, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v107, v131, v114 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v108, v131, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v109, v131, v114 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v110, v131, v114 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v111, v131, v114 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v131, v114 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v131, v114 row_share:7 row_mask:0xf bank_mask:0xf
        // the second slice's totals to local memory, then the first slice's sum of the two: first + second
        v_and_b32 v140, 63, v0
        v_mul_u32_u24 v140, 32, v140
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lfirst_slice
        ds_store_b128 v140, v[106:109] offset:0
        ds_store_b128 v140, v[110:113] offset:16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfirst_slice:
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[8:11], v140 offset:0
        ds_load_b128 v[12:15], v140 offset:16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v106, v106, v8
        v_add_f32 v107, v107, v9
        v_add_f32 v108, v108, v10
        v_add_f32 v109, v109, v11
        v_add_f32 v110, v110, v12
        v_add_f32 v111, v111, v13
        v_add_f32 v112, v112, v14
        v_add_f32 v113, v113, v15
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v139, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v138
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v106
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v106, v106, v11
        v_mul_f32 v106, v106, v110
        v_cvt_f16_f32 v106, v106
        v_mul_f32 v11, 0xbfb8aa3b, v107
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v107, v107, v11
        v_mul_f32 v107, v107, v111
        v_cvt_f16_f32 v107, v107
        v_mul_f32 v11, 0xbfb8aa3b, v108
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v108, v108, v11
        v_mul_f32 v108, v108, v112
        v_cvt_f16_f32 v108, v108
        v_mul_f32 v11, 0xbfb8aa3b, v109
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v109, v109, v11
        v_mul_f32 v109, v109, v113
        v_cvt_f16_f32 v109, v109
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v106, 0xffff, v106
        v_lshl_or_b32 v12, v108, 16, v106
        v_and_b32 v107, 0xffff, v107
        v_lshl_or_b32 v13, v109, 16, v107
        v_lshrrev_b32 v10, 4, v8
        v_mul_lo_u32 v10, s60, v10
        v_and_b32 v11, 15, v8
        v_lshl_add_u32 v10, v11, 4, v10
        v_lshrrev_b32 v11, 7, v9
        v_lshl_add_u32 v10, v11, 12, v10
        v_bfe_u32 v11, v9, 4, 3
        v_lshl_add_u32 v10, v11, 9, v10
        v_bfe_u32 v11, v9, 3, 1
        v_lshl_add_u32 v10, v11, 8, v10
        // the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7
        v_bfe_u32 v11, v9, 2, 1
        v_lshl_add_u32 v10, v11, 3, v10
        v_and_b32 v11, 1, v9
        v_lshl_add_u32 v10, v11, 2, v10
        v_bfe_u32 v11, v9, 1, 1
        v_lshl_add_u32 v10, v11, 1, v10
        global_store_dwordx2 v10, v[12:13], s[46:47]
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_done
.Lepilogue_rope:
        v_add_nc_u32 v13, 0, v138
        v_add_nc_u32 v8, v139, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // the token's record: its rotation's position, its block list's word, the position it writes
        v_lshlrev_b32 v9, 4, v8
        global_load_dwordx4 v[16:19], v9, s[48:49]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v9, 4, v19
        v_add_nc_u32 v9, v17, v9
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v12, v9, s[56:57]
        s_wait_loadcnt 0x0
        // the written position's row in a cache: its block's, then its place in it
        v_lshlrev_b32 v10, 4, v12
        v_and_b32 v9, 15, v19
        v_add_nc_u32 v10, v10, v9
        v_lshlrev_b32 v10, 9, v10
        v_cmp_gt_u32 vcc_lo, 2304, v13
        s_and_saveexec_b32 s61, vcc_lo
        s_cbranch_execz .Lepilogue_values0_0
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_0
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v106, v20
        v_fma_f32 v28, -v110, v24, v28
        v_mul_f32 v32, v110, v20
        v_fma_f32 v32, v106, v24, v32
        v_mul_f32 v29, v107, v21
        v_fma_f32 v29, -v111, v25, v29
        v_mul_f32 v33, v111, v21
        v_fma_f32 v33, v107, v25, v33
        v_mul_f32 v30, v108, v22
        v_fma_f32 v30, -v112, v26, v30
        v_mul_f32 v34, v112, v22
        v_fma_f32 v34, v108, v26, v34
        v_mul_f32 v31, v109, v23
        v_fma_f32 v31, -v113, v27, v31
        v_mul_f32 v35, v113, v23
        v_fma_f32 v35, v109, v27, v35
        v_mov_b32 v106, v28
        v_mov_b32 v110, v32
        v_mov_b32 v107, v29
        v_mov_b32 v111, v33
        v_mov_b32 v108, v30
        v_mov_b32 v112, v34
        v_mov_b32 v109, v31
        v_mov_b32 v113, v35
.Lepilogue_still0_0:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_0
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[106:109], s[46:47]
        global_store_dwordx4 v9, v[110:113], s[46:47] offset:256
.Lepilogue_keys0_0:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_0
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_and_b32 v106, 0xffff, v106
        v_lshl_or_b32 v36, v107, 16, v106
        v_and_b32 v108, 0xffff, v108
        v_lshl_or_b32 v37, v109, 16, v108
        v_and_b32 v110, 0xffff, v110
        v_lshl_or_b32 v38, v111, 16, v110
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v39, v113, 16, v112
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_0:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_0:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_0
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v106, v106
        v_cvt_f16_f32 v107, v107
        v_cvt_f16_f32 v108, v108
        v_cvt_f16_f32 v109, v109
        v_cvt_f16_f32 v110, v110
        v_cvt_f16_f32 v111, v111
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_and_b32 v106, 0xffff, v106
        v_lshl_or_b32 v36, v107, 16, v106
        v_and_b32 v108, 0xffff, v108
        v_lshl_or_b32 v37, v109, 16, v108
        v_and_b32 v110, 0xffff, v110
        v_lshl_or_b32 v38, v111, 16, v110
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v39, v113, 16, v112
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_0:
        s_mov_b32 exec_lo, s59
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v142, 3, v4
        v_add_u32 v140, v139, v3
        v_mul_lo_u32 v140, s11, v140
        v_add_u32 v141, v138, v142
        v_add_u32 v140, v141, v140
        v_lshlrev_b32 v140, 2, v140
        global_store_dwordx4 v140, v[106:109], s[4:5]
        global_store_dwordx4 v140, v[110:113], s[4:5] offset:16
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
