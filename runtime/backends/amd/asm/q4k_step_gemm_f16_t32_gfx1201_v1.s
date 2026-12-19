// =============================================================================
// File: q4k_step_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18). The nibble codes enter the matrix instruction as exact integers, a sub-block of thirty-two values at a time; each sub-block's partial product is scaled by d * sc and its activation sum biased by -dmin * m in single precision, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_step_gemm_f16_t32_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v158, 1, v2
        v_lshlrev_b32 v156, 4, v158
        v_add_u32 v156, s17, v156
        v_mov_b32 v157, s19
        v_mov_b32 v149, 0x64006400
        v_mov_b32 v150, 0xe400e400
        v_mov_b32 v151, 0x3c003c00
        // this lane's row, read through the epilogue's pairing, and its sixteen bytes of a chunk
        v_add_u32 v158, v156, v3
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v159, 4, v158
        v_lshlrev_b32 v159, 3, v159
        v_bfe_u32 v160, v158, 3, 1
        v_lshl_add_u32 v159, v160, 2, v159
        v_and_b32 v160, 3, v158
        v_add_nc_u32 v159, v159, v160
        v_bfe_u32 v160, v158, 2, 1
        v_mul_u32_u24 v160, s48, v160
        v_add_nc_u32 v158, v159, v160
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v159, 0xffffff80, v158
        v_bfe_u32 v160, v158, 4, 3
        v_lshl_add_u32 v159, v160, 3, v159
        v_bfe_u32 v160, v158, 3, 1
        v_lshl_add_u32 v159, v160, 2, v159
        v_and_b32 v160, 3, v158
        v_add_nc_u32 v159, v159, v160
        v_bfe_u32 v160, v158, 2, 1
        v_lshl_add_u32 v159, v160, 6, v159
        v_cmp_gt_u32 vcc_lo, 2304, v158
        v_cndmask_b32 v158, v158, v159, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v159, s24, v158
        v_mul_lo_u32 v152, s23, v159
        v_and_b32 v159, s27, v158
        v_mul_u32_u24 v159, 144, v159
        v_add_u32 v152, v152, v159
        v_lshlrev_b32 v159, 4, v4
        v_add_u32 v152, v152, v159
        // the row whose scales this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v158, 3, v4
        v_add_u32 v158, v3, v158
        v_and_b32 v158, 15, v158
        v_add_u32 v158, v156, v158
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read1
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated1
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v159, 4, v158
        v_lshlrev_b32 v159, 3, v159
        v_bfe_u32 v160, v158, 3, 1
        v_lshl_add_u32 v159, v160, 2, v159
        v_and_b32 v160, 3, v158
        v_add_nc_u32 v159, v159, v160
        v_bfe_u32 v160, v158, 2, 1
        v_mul_u32_u24 v160, s48, v160
        v_add_nc_u32 v158, v159, v160
        s_branch .Lrow_read1
.Lrow_rotated1:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v159, 0xffffff80, v158
        v_bfe_u32 v160, v158, 4, 3
        v_lshl_add_u32 v159, v160, 3, v159
        v_bfe_u32 v160, v158, 3, 1
        v_lshl_add_u32 v159, v160, 2, v159
        v_and_b32 v160, 3, v158
        v_add_nc_u32 v159, v159, v160
        v_bfe_u32 v160, v158, 2, 1
        v_lshl_add_u32 v159, v160, 6, v159
        v_cmp_gt_u32 vcc_lo, 2304, v158
        v_cndmask_b32 v158, v158, v159, vcc_lo
.Lrow_read1:
        v_lshrrev_b32 v159, s24, v158
        v_mul_lo_u32 v153, s23, v159
        v_and_b32 v159, s27, v158
        v_mul_u32_u24 v159, 144, v159
        v_add_u32 v153, v153, v159
        // The activation tile is lane-major; this lane reads the tile's contraction step 2j + h, its half
        // A or B: sixteen times its column lane, 512 times its half.
        v_lshlrev_b32 v160, 4, v3
        v_lshl_add_u32 v160, v4, 9, v160
        v_lshrrev_b32 v159, 4, v157
        v_add_u32 v158, 0, v159
        v_mul_lo_u32 v154, s20, v158
        v_add_u32 v154, v154, v160
        v_add_u32 v158, 1, v159
        v_mul_lo_u32 v155, s20, v158
        v_add_u32 v155, v155, v160
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        s_mov_b32 s21, 0
        // **The contraction cut in two**: 4 waves, this wave's slice (its wave over 2) begins at its share of the steps; the second slice's totals cross 4096 bytes of local memory
        v_readfirstlane_b32 s36, v2
        s_lshr_b32 s36, s36, 1
        s_lshr_b32 s22, s10, 1
        s_mul_i32 s37, s36, s22
        s_mul_i32 s38, s37, s26
        v_add_u32 v152, s38, v152
        v_add_u32 v153, s38, v153
        s_lshl_b32 s39, s37, 13
        v_add_u32 v154, s39, v154
        v_add_u32 v155, s39, v155
        // **Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the
        // step's header with the step's first) while this one is spent, the next step's first with the last.
        global_load_dwordx4 v[8:11], v152, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v152, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v153, s[6:7]
        global_load_dwordx4 v[28:31], v154, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v155, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v154, s[8:9] offset:256
        global_load_dwordx4 v[40:43], v155, s[8:9] offset:256
        global_load_dwordx4 v[44:47], v154, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v155, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v154, s[8:9] offset:1280
        global_load_dwordx4 v[56:59], v155, s[8:9] offset:1280
.Lstep:
        global_load_dwordx4 v[60:63], v154, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v155, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v154, s[8:9] offset:2304
        global_load_dwordx4 v[72:75], v155, s[8:9] offset:2304
        global_load_dwordx4 v[76:79], v154, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v155, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v154, s[8:9] offset:3328
        global_load_dwordx4 v[88:91], v155, s[8:9] offset:3328
        s_wait_loadcnt 0x8
        // the partner row's header: d and -dmin in f32, then each sub-block's six-bit pair
        v_cvt_f32_f16 v158, v24
        v_lshrrev_b32 v159, 16, v24
        v_cvt_f32_f16 v159, v159
        v_xor_b32 v159, 0x80000000, v159
        v_bfe_u32 v133, v25, 0, 6
        v_bfe_u32 v141, v26, 0, 6
        v_cvt_f32_u32 v133, v133
        v_cvt_f32_u32 v141, v141
        v_mul_f32 v133, v158, v133
        v_mul_f32 v141, v159, v141
        v_bfe_u32 v134, v25, 8, 6
        v_bfe_u32 v142, v26, 8, 6
        v_cvt_f32_u32 v134, v134
        v_cvt_f32_u32 v142, v142
        v_mul_f32 v134, v158, v134
        v_mul_f32 v142, v159, v142
        v_bfe_u32 v135, v25, 16, 6
        v_bfe_u32 v143, v26, 16, 6
        v_cvt_f32_u32 v135, v135
        v_cvt_f32_u32 v143, v143
        v_mul_f32 v135, v158, v135
        v_mul_f32 v143, v159, v143
        v_bfe_u32 v136, v25, 24, 6
        v_bfe_u32 v144, v26, 24, 6
        v_cvt_f32_u32 v136, v136
        v_cvt_f32_u32 v144, v144
        v_mul_f32 v136, v158, v136
        v_mul_f32 v144, v159, v144
        v_bfe_u32 v137, v27, 0, 4
        v_bfe_u32 v160, v25, 6, 2
        v_lshl_or_b32 v137, v160, 4, v137
        v_bfe_u32 v145, v27, 4, 4
        v_bfe_u32 v160, v26, 6, 2
        v_lshl_or_b32 v145, v160, 4, v145
        v_cvt_f32_u32 v137, v137
        v_cvt_f32_u32 v145, v145
        v_mul_f32 v137, v158, v137
        v_mul_f32 v145, v159, v145
        v_bfe_u32 v138, v27, 8, 4
        v_bfe_u32 v160, v25, 14, 2
        v_lshl_or_b32 v138, v160, 4, v138
        v_bfe_u32 v146, v27, 12, 4
        v_bfe_u32 v160, v26, 14, 2
        v_lshl_or_b32 v146, v160, 4, v146
        v_cvt_f32_u32 v138, v138
        v_cvt_f32_u32 v146, v146
        v_mul_f32 v138, v158, v138
        v_mul_f32 v146, v159, v146
        v_bfe_u32 v139, v27, 16, 4
        v_bfe_u32 v160, v25, 22, 2
        v_lshl_or_b32 v139, v160, 4, v139
        v_bfe_u32 v147, v27, 20, 4
        v_bfe_u32 v160, v26, 22, 2
        v_lshl_or_b32 v147, v160, 4, v147
        v_cvt_f32_u32 v139, v139
        v_cvt_f32_u32 v147, v147
        v_mul_f32 v139, v158, v139
        v_mul_f32 v147, v159, v147
        v_bfe_u32 v140, v27, 24, 4
        v_bfe_u32 v160, v25, 30, 2
        v_lshl_or_b32 v140, v160, 4, v140
        v_bfe_u32 v148, v27, 28, 4
        v_bfe_u32 v160, v26, 30, 2
        v_lshl_or_b32 v148, v160, 4, v148
        v_cvt_f32_u32 v140, v140
        v_cvt_f32_u32 v148, v148
        v_mul_f32 v140, v158, v140
        v_mul_f32 v148, v159, v148
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v8
        v_and_b32 v97, 0x0f0f0f0f, v9
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v28, v151, 0
        v_dot2_f32_f16 v130, v29, v151, v130
        v_dot2_f32_f16 v130, v30, v151, v130
        v_dot2_f32_f16 v130, v31, v151, v130
        v_dot2_f32_f16 v131, v32, v151, 0
        v_dot2_f32_f16 v131, v33, v151, v131
        v_dot2_f32_f16 v131, v34, v151, v131
        v_dot2_f32_f16 v131, v35, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[32:35], 0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v10
        v_and_b32 v97, 0x0f0f0f0f, v11
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v36, v151, v130
        v_dot2_f32_f16 v130, v37, v151, v130
        v_dot2_f32_f16 v130, v38, v151, v130
        v_dot2_f32_f16 v130, v39, v151, v130
        v_dot2_f32_f16 v131, v40, v151, v131
        v_dot2_f32_f16 v131, v41, v151, v131
        v_dot2_f32_f16 v131, v42, v151, v131
        v_dot2_f32_f16 v131, v43, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[36:39], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[40:43], v[106:113]
        // sub-block 0's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v133, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v133, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v133, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v133, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v133, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v133, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v133, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v133, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v141, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v141, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v141, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v141, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v141, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v141, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v141, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v141, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v133, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v133, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v133, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v133, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v133, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v133, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v133, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v133, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v141, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v141, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v141, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v141, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v141, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v141, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v141, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v141, v131 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v8
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v9
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v44, v151, 0
        v_dot2_f32_f16 v130, v45, v151, v130
        v_dot2_f32_f16 v130, v46, v151, v130
        v_dot2_f32_f16 v130, v47, v151, v130
        v_dot2_f32_f16 v131, v48, v151, 0
        v_dot2_f32_f16 v131, v49, v151, v131
        v_dot2_f32_f16 v131, v50, v151, v131
        v_dot2_f32_f16 v131, v51, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[48:51], 0
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v10
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v11
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v52, v151, v130
        v_dot2_f32_f16 v130, v53, v151, v130
        v_dot2_f32_f16 v130, v54, v151, v130
        v_dot2_f32_f16 v130, v55, v151, v130
        v_dot2_f32_f16 v131, v56, v151, v131
        v_dot2_f32_f16 v131, v57, v151, v131
        v_dot2_f32_f16 v131, v58, v151, v131
        v_dot2_f32_f16 v131, v59, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[52:55], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[56:59], v[106:113]
        // sub-block 1's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v134, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v134, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v134, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v134, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v134, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v134, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v134, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v134, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v142, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v142, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v142, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v142, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v142, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v142, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v142, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v142, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v134, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v134, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v134, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v134, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v134, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v134, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v134, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v134, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v142, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v142, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v142, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v142, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v142, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v142, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v142, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v142, v131 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[16:19], v152, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v152, s[6:7] offset:112
        global_load_dwordx4 v[28:31], v154, s[8:9] offset:4096
        global_load_dwordx4 v[32:35], v155, s[8:9] offset:4096
        global_load_dwordx4 v[36:39], v154, s[8:9] offset:4352
        global_load_dwordx4 v[40:43], v155, s[8:9] offset:4352
        global_load_dwordx4 v[44:47], v154, s[8:9] offset:5120
        global_load_dwordx4 v[48:51], v155, s[8:9] offset:5120
        global_load_dwordx4 v[52:55], v154, s[8:9] offset:5376
        global_load_dwordx4 v[56:59], v155, s[8:9] offset:5376
        s_wait_loadcnt 0xa
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v12
        v_and_b32 v97, 0x0f0f0f0f, v13
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v60, v151, 0
        v_dot2_f32_f16 v130, v61, v151, v130
        v_dot2_f32_f16 v130, v62, v151, v130
        v_dot2_f32_f16 v130, v63, v151, v130
        v_dot2_f32_f16 v131, v64, v151, 0
        v_dot2_f32_f16 v131, v65, v151, v131
        v_dot2_f32_f16 v131, v66, v151, v131
        v_dot2_f32_f16 v131, v67, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v14
        v_and_b32 v97, 0x0f0f0f0f, v15
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v68, v151, v130
        v_dot2_f32_f16 v130, v69, v151, v130
        v_dot2_f32_f16 v130, v70, v151, v130
        v_dot2_f32_f16 v130, v71, v151, v130
        v_dot2_f32_f16 v131, v72, v151, v131
        v_dot2_f32_f16 v131, v73, v151, v131
        v_dot2_f32_f16 v131, v74, v151, v131
        v_dot2_f32_f16 v131, v75, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[68:71], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[72:75], v[106:113]
        // sub-block 2's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v135, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v135, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v135, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v135, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v135, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v135, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v135, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v135, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v143, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v143, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v143, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v143, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v143, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v143, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v143, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v143, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v135, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v135, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v135, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v135, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v135, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v135, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v135, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v135, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v143, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v143, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v143, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v143, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v143, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v143, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v143, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v143, v131 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v12
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v13
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v76, v151, 0
        v_dot2_f32_f16 v130, v77, v151, v130
        v_dot2_f32_f16 v130, v78, v151, v130
        v_dot2_f32_f16 v130, v79, v151, v130
        v_dot2_f32_f16 v131, v80, v151, 0
        v_dot2_f32_f16 v131, v81, v151, v131
        v_dot2_f32_f16 v131, v82, v151, v131
        v_dot2_f32_f16 v131, v83, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v14
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v15
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v84, v151, v130
        v_dot2_f32_f16 v130, v85, v151, v130
        v_dot2_f32_f16 v130, v86, v151, v130
        v_dot2_f32_f16 v130, v87, v151, v130
        v_dot2_f32_f16 v131, v88, v151, v131
        v_dot2_f32_f16 v131, v89, v151, v131
        v_dot2_f32_f16 v131, v90, v151, v131
        v_dot2_f32_f16 v131, v91, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[84:87], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[88:91], v[106:113]
        // sub-block 3's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v136, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v136, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v136, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v136, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v136, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v136, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v136, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v136, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v144, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v144, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v144, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v144, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v144, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v144, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v144, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v144, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v136, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v136, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v136, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v136, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v136, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v136, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v136, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v136, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v144, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v144, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v144, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v144, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v144, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v144, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v144, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v144, v131 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[60:63], v154, s[8:9] offset:6144
        global_load_dwordx4 v[64:67], v155, s[8:9] offset:6144
        global_load_dwordx4 v[68:71], v154, s[8:9] offset:6400
        global_load_dwordx4 v[72:75], v155, s[8:9] offset:6400
        global_load_dwordx4 v[76:79], v154, s[8:9] offset:7168
        global_load_dwordx4 v[80:83], v155, s[8:9] offset:7168
        global_load_dwordx4 v[84:87], v154, s[8:9] offset:7424
        global_load_dwordx4 v[88:91], v155, s[8:9] offset:7424
        s_wait_loadcnt 0x8
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v16
        v_and_b32 v97, 0x0f0f0f0f, v17
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v28, v151, 0
        v_dot2_f32_f16 v130, v29, v151, v130
        v_dot2_f32_f16 v130, v30, v151, v130
        v_dot2_f32_f16 v130, v31, v151, v130
        v_dot2_f32_f16 v131, v32, v151, 0
        v_dot2_f32_f16 v131, v33, v151, v131
        v_dot2_f32_f16 v131, v34, v151, v131
        v_dot2_f32_f16 v131, v35, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[32:35], 0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v18
        v_and_b32 v97, 0x0f0f0f0f, v19
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v36, v151, v130
        v_dot2_f32_f16 v130, v37, v151, v130
        v_dot2_f32_f16 v130, v38, v151, v130
        v_dot2_f32_f16 v130, v39, v151, v130
        v_dot2_f32_f16 v131, v40, v151, v131
        v_dot2_f32_f16 v131, v41, v151, v131
        v_dot2_f32_f16 v131, v42, v151, v131
        v_dot2_f32_f16 v131, v43, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[36:39], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[40:43], v[106:113]
        // sub-block 4's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v137, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v137, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v137, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v137, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v137, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v137, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v137, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v137, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v145, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v145, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v145, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v145, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v145, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v145, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v145, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v145, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v137, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v137, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v137, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v137, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v137, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v137, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v137, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v137, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v145, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v145, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v145, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v145, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v145, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v145, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v145, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v145, v131 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v16
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v17
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v44, v151, 0
        v_dot2_f32_f16 v130, v45, v151, v130
        v_dot2_f32_f16 v130, v46, v151, v130
        v_dot2_f32_f16 v130, v47, v151, v130
        v_dot2_f32_f16 v131, v48, v151, 0
        v_dot2_f32_f16 v131, v49, v151, v131
        v_dot2_f32_f16 v131, v50, v151, v131
        v_dot2_f32_f16 v131, v51, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[44:47], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[48:51], 0
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v18
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v19
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v52, v151, v130
        v_dot2_f32_f16 v130, v53, v151, v130
        v_dot2_f32_f16 v130, v54, v151, v130
        v_dot2_f32_f16 v130, v55, v151, v130
        v_dot2_f32_f16 v131, v56, v151, v131
        v_dot2_f32_f16 v131, v57, v151, v131
        v_dot2_f32_f16 v131, v58, v151, v131
        v_dot2_f32_f16 v131, v59, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[52:55], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[56:59], v[106:113]
        // sub-block 5's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v138, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v138, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v138, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v138, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v138, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v138, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v138, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v138, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v146, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v146, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v146, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v146, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v146, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v146, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v146, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v146, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v138, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v138, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v138, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v138, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v138, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v138, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v138, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v138, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v146, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v146, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v146, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v146, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v146, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v146, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v146, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v146, v131 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v154, 8192, v154
        v_add_u32 v155, 8192, v155
        v_add_u32 v152, s26, v152
        v_add_u32 v153, s26, v153
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc0 .Llast
        global_load_dwordx4 v[8:11], v152, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v152, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v153, s[6:7]
        global_load_dwordx4 v[28:31], v154, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v155, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v154, s[8:9] offset:256
        global_load_dwordx4 v[40:43], v155, s[8:9] offset:256
        global_load_dwordx4 v[44:47], v154, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v155, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v154, s[8:9] offset:1280
        global_load_dwordx4 v[56:59], v155, s[8:9] offset:1280
        s_wait_loadcnt 0xb
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v20
        v_and_b32 v97, 0x0f0f0f0f, v21
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v60, v151, 0
        v_dot2_f32_f16 v130, v61, v151, v130
        v_dot2_f32_f16 v130, v62, v151, v130
        v_dot2_f32_f16 v130, v63, v151, v130
        v_dot2_f32_f16 v131, v64, v151, 0
        v_dot2_f32_f16 v131, v65, v151, v131
        v_dot2_f32_f16 v131, v66, v151, v131
        v_dot2_f32_f16 v131, v67, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v22
        v_and_b32 v97, 0x0f0f0f0f, v23
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v68, v151, v130
        v_dot2_f32_f16 v130, v69, v151, v130
        v_dot2_f32_f16 v130, v70, v151, v130
        v_dot2_f32_f16 v130, v71, v151, v130
        v_dot2_f32_f16 v131, v72, v151, v131
        v_dot2_f32_f16 v131, v73, v151, v131
        v_dot2_f32_f16 v131, v74, v151, v131
        v_dot2_f32_f16 v131, v75, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[68:71], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[72:75], v[106:113]
        // sub-block 6's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v139, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v139, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v139, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v139, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v139, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v139, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v139, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v139, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v147, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v147, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v147, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v147, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v147, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v147, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v147, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v147, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v139, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v139, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v139, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v139, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v139, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v139, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v139, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v139, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v147, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v147, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v147, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v147, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v147, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v147, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v147, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v147, v131 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v20
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v21
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v76, v151, 0
        v_dot2_f32_f16 v130, v77, v151, v130
        v_dot2_f32_f16 v130, v78, v151, v130
        v_dot2_f32_f16 v130, v79, v151, v130
        v_dot2_f32_f16 v131, v80, v151, 0
        v_dot2_f32_f16 v131, v81, v151, v131
        v_dot2_f32_f16 v131, v82, v151, v131
        v_dot2_f32_f16 v131, v83, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v22
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v23
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v84, v151, v130
        v_dot2_f32_f16 v130, v85, v151, v130
        v_dot2_f32_f16 v130, v86, v151, v130
        v_dot2_f32_f16 v130, v87, v151, v130
        v_dot2_f32_f16 v131, v88, v151, v131
        v_dot2_f32_f16 v131, v89, v151, v131
        v_dot2_f32_f16 v131, v90, v151, v131
        v_dot2_f32_f16 v131, v91, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[84:87], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[88:91], v[106:113]
        // sub-block 7's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v140, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v140, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v140, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v140, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v140, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v140, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v140, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v140, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v148, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v148, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v148, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v148, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v148, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v148, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v148, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v148, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v140, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v140, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v140, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v140, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v140, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v140, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v140, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v140, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v148, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v148, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v148, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v148, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v148, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v148, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v148, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v148, v131 row_share:7 row_mask:0xf bank_mask:0xf
        s_branch .Lstep
.Llast:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v20
        v_and_b32 v97, 0x0f0f0f0f, v21
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v60, v151, 0
        v_dot2_f32_f16 v130, v61, v151, v130
        v_dot2_f32_f16 v130, v62, v151, v130
        v_dot2_f32_f16 v130, v63, v151, v130
        v_dot2_f32_f16 v131, v64, v151, 0
        v_dot2_f32_f16 v131, v65, v151, v131
        v_dot2_f32_f16 v131, v66, v151, v131
        v_dot2_f32_f16 v131, v67, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v22
        v_and_b32 v97, 0x0f0f0f0f, v23
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v68, v151, v130
        v_dot2_f32_f16 v130, v69, v151, v130
        v_dot2_f32_f16 v130, v70, v151, v130
        v_dot2_f32_f16 v130, v71, v151, v130
        v_dot2_f32_f16 v131, v72, v151, v131
        v_dot2_f32_f16 v131, v73, v151, v131
        v_dot2_f32_f16 v131, v74, v151, v131
        v_dot2_f32_f16 v131, v75, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[68:71], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[72:75], v[106:113]
        // sub-block 6's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v139, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v139, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v139, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v139, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v139, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v139, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v139, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v139, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v147, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v147, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v147, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v147, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v147, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v147, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v147, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v147, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v139, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v139, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v139, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v139, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v139, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v139, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v139, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v139, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v147, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v147, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v147, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v147, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v147, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v147, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v147, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v147, v131 row_share:7 row_mask:0xf bank_mask:0xf
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v20
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v21
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v76, v151, 0
        v_dot2_f32_f16 v130, v77, v151, v130
        v_dot2_f32_f16 v130, v78, v151, v130
        v_dot2_f32_f16 v130, v79, v151, v130
        v_dot2_f32_f16 v131, v80, v151, 0
        v_dot2_f32_f16 v131, v81, v151, v131
        v_dot2_f32_f16 v131, v82, v151, v131
        v_dot2_f32_f16 v131, v83, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v22
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v23
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v149, v96, 0x05020500
        v_perm_b32 v93, v149, v96, 0x05030501
        v_perm_b32 v94, v149, v97, 0x05020500
        v_perm_b32 v95, v149, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v150
        v_pk_add_f16 v93, v93, v150
        v_pk_add_f16 v94, v94, v150
        v_pk_add_f16 v95, v95, v150
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v130, v84, v151, v130
        v_dot2_f32_f16 v130, v85, v151, v130
        v_dot2_f32_f16 v130, v86, v151, v130
        v_dot2_f32_f16 v130, v87, v151, v130
        v_dot2_f32_f16 v131, v88, v151, v131
        v_dot2_f32_f16 v131, v89, v151, v131
        v_dot2_f32_f16 v131, v90, v151, v131
        v_dot2_f32_f16 v131, v91, v151, v131
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[84:87], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[88:91], v[106:113]
        // sub-block 7's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v132, v130, s40, s41
        v_add_f32 v130, v130, v132
        v_permlanex16_b32 v132, v131, s40, s41
        v_add_f32 v131, v131, v132
        v_fmac_f32_dpp v114, v140, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v140, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v140, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v140, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v140, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v140, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v140, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v140, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v148, v130 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v148, v130 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v148, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v148, v130 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v148, v130 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v148, v130 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v148, v130 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v148, v130 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v140, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v140, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v140, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v140, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v140, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v140, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v140, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v140, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v148, v131 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v148, v131 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v148, v131 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v148, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v148, v131 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v148, v131 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v148, v131 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v148, v131 row_share:7 row_mask:0xf bank_mask:0xf
        // the second slice's totals to local memory, then the first slice's sum of the two: first + second
        v_and_b32 v158, 63, v0
        v_mul_u32_u24 v158, 64, v158
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lfirst_slice
        ds_store_b128 v158, v[114:117] offset:0
        ds_store_b128 v158, v[118:121] offset:16
        ds_store_b128 v158, v[122:125] offset:32
        ds_store_b128 v158, v[126:129] offset:48
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfirst_slice:
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[8:11], v158 offset:0
        ds_load_b128 v[12:15], v158 offset:16
        ds_load_b128 v[16:19], v158 offset:32
        ds_load_b128 v[20:23], v158 offset:48
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v114, v114, v8
        v_add_f32 v115, v115, v9
        v_add_f32 v116, v116, v10
        v_add_f32 v117, v117, v11
        v_add_f32 v118, v118, v12
        v_add_f32 v119, v119, v13
        v_add_f32 v120, v120, v14
        v_add_f32 v121, v121, v15
        v_add_f32 v122, v122, v16
        v_add_f32 v123, v123, v17
        v_add_f32 v124, v124, v18
        v_add_f32 v125, v125, v19
        v_add_f32 v126, v126, v20
        v_add_f32 v127, v127, v21
        v_add_f32 v128, v128, v22
        v_add_f32 v129, v129, v23
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v157, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v156
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v114
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v114, v114, v11
        v_mul_f32 v114, v114, v118
        v_cvt_f16_f32 v114, v114
        v_mul_f32 v11, 0xbfb8aa3b, v115
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v115, v115, v11
        v_mul_f32 v115, v115, v119
        v_cvt_f16_f32 v115, v115
        v_mul_f32 v11, 0xbfb8aa3b, v116
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v116, v116, v11
        v_mul_f32 v116, v116, v120
        v_cvt_f16_f32 v116, v116
        v_mul_f32 v11, 0xbfb8aa3b, v117
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v117, v117, v11
        v_mul_f32 v117, v117, v121
        v_cvt_f16_f32 v117, v117
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v114, 0xffff, v114
        v_lshl_or_b32 v12, v116, 16, v114
        v_and_b32 v115, 0xffff, v115
        v_lshl_or_b32 v13, v117, 16, v115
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
        v_add_nc_u32 v8, v157, v3
        v_add_nc_u32 v8, 16, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v156
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v122
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v122, v122, v11
        v_mul_f32 v122, v122, v126
        v_cvt_f16_f32 v122, v122
        v_mul_f32 v11, 0xbfb8aa3b, v123
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v123, v123, v11
        v_mul_f32 v123, v123, v127
        v_cvt_f16_f32 v123, v123
        v_mul_f32 v11, 0xbfb8aa3b, v124
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v124, v124, v11
        v_mul_f32 v124, v124, v128
        v_cvt_f16_f32 v124, v124
        v_mul_f32 v11, 0xbfb8aa3b, v125
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v125, v125, v11
        v_mul_f32 v125, v125, v129
        v_cvt_f16_f32 v125, v125
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v122, 0xffff, v122
        v_lshl_or_b32 v12, v124, 16, v122
        v_and_b32 v123, 0xffff, v123
        v_lshl_or_b32 v13, v125, 16, v123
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
        v_add_nc_u32 v13, 0, v156
        v_add_nc_u32 v8, v157, v3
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
        v_mul_f32 v28, v114, v20
        v_fma_f32 v28, -v118, v24, v28
        v_mul_f32 v32, v118, v20
        v_fma_f32 v32, v114, v24, v32
        v_mul_f32 v29, v115, v21
        v_fma_f32 v29, -v119, v25, v29
        v_mul_f32 v33, v119, v21
        v_fma_f32 v33, v115, v25, v33
        v_mul_f32 v30, v116, v22
        v_fma_f32 v30, -v120, v26, v30
        v_mul_f32 v34, v120, v22
        v_fma_f32 v34, v116, v26, v34
        v_mul_f32 v31, v117, v23
        v_fma_f32 v31, -v121, v27, v31
        v_mul_f32 v35, v121, v23
        v_fma_f32 v35, v117, v27, v35
        v_mov_b32 v114, v28
        v_mov_b32 v118, v32
        v_mov_b32 v115, v29
        v_mov_b32 v119, v33
        v_mov_b32 v116, v30
        v_mov_b32 v120, v34
        v_mov_b32 v117, v31
        v_mov_b32 v121, v35
.Lepilogue_still0_0:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_0
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[114:117], s[46:47]
        global_store_dwordx4 v9, v[118:121], s[46:47] offset:256
.Lepilogue_keys0_0:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_0
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_and_b32 v114, 0xffff, v114
        v_lshl_or_b32 v36, v115, 16, v114
        v_and_b32 v116, 0xffff, v116
        v_lshl_or_b32 v37, v117, 16, v116
        v_and_b32 v118, 0xffff, v118
        v_lshl_or_b32 v38, v119, 16, v118
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v39, v121, 16, v120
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
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_and_b32 v114, 0xffff, v114
        v_lshl_or_b32 v36, v115, 16, v114
        v_and_b32 v116, 0xffff, v116
        v_lshl_or_b32 v37, v117, 16, v116
        v_and_b32 v118, 0xffff, v118
        v_lshl_or_b32 v38, v119, 16, v118
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v39, v121, 16, v120
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_0:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v157, v3
        v_add_nc_u32 v8, 16, v8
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
        s_cbranch_execz .Lepilogue_values0_1
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_1
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v122, v20
        v_fma_f32 v28, -v126, v24, v28
        v_mul_f32 v32, v126, v20
        v_fma_f32 v32, v122, v24, v32
        v_mul_f32 v29, v123, v21
        v_fma_f32 v29, -v127, v25, v29
        v_mul_f32 v33, v127, v21
        v_fma_f32 v33, v123, v25, v33
        v_mul_f32 v30, v124, v22
        v_fma_f32 v30, -v128, v26, v30
        v_mul_f32 v34, v128, v22
        v_fma_f32 v34, v124, v26, v34
        v_mul_f32 v31, v125, v23
        v_fma_f32 v31, -v129, v27, v31
        v_mul_f32 v35, v129, v23
        v_fma_f32 v35, v125, v27, v35
        v_mov_b32 v122, v28
        v_mov_b32 v126, v32
        v_mov_b32 v123, v29
        v_mov_b32 v127, v33
        v_mov_b32 v124, v30
        v_mov_b32 v128, v34
        v_mov_b32 v125, v31
        v_mov_b32 v129, v35
.Lepilogue_still0_1:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_1
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[122:125], s[46:47]
        global_store_dwordx4 v9, v[126:129], s[46:47] offset:256
.Lepilogue_keys0_1:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_1
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_and_b32 v122, 0xffff, v122
        v_lshl_or_b32 v36, v123, 16, v122
        v_and_b32 v124, 0xffff, v124
        v_lshl_or_b32 v37, v125, 16, v124
        v_and_b32 v126, 0xffff, v126
        v_lshl_or_b32 v38, v127, 16, v126
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v39, v129, 16, v128
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_1:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_1:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_1
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_and_b32 v122, 0xffff, v122
        v_lshl_or_b32 v36, v123, 16, v122
        v_and_b32 v124, 0xffff, v124
        v_lshl_or_b32 v37, v125, 16, v124
        v_and_b32 v126, 0xffff, v126
        v_lshl_or_b32 v38, v127, 16, v126
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v39, v129, 16, v128
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_1:
        s_mov_b32 exec_lo, s59
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v160, 3, v4
        v_add_u32 v158, v157, v3
        v_mul_lo_u32 v158, s11, v158
        v_add_u32 v159, v156, v160
        v_add_u32 v158, v159, v158
        v_lshlrev_b32 v158, 2, v158
        global_store_dwordx4 v158, v[114:117], s[4:5]
        global_store_dwordx4 v158, v[118:121], s[4:5] offset:16
        v_add_u32 v158, v157, v3
        v_add_u32 v158, 16, v158
        v_mul_lo_u32 v158, s11, v158
        v_add_u32 v159, v156, v160
        v_add_u32 v158, v159, v158
        v_lshlrev_b32 v158, 2, v158
        global_store_dwordx4 v158, v[122:125], s[4:5]
        global_store_dwordx4 v158, v[126:129], s[4:5] offset:16
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
