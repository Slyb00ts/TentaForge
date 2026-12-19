// =============================================================================
// File: q4k_step_gemm_f16_gfx1201_v1.s
// Description: gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18). The nibble codes enter the matrix instruction as exact integers, a sub-block of thirty-two values at a time; each sub-block's partial product is scaled by d * sc and its activation sum biased by -dmin * m in single precision, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_step_gemm_f16_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 6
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
        v_and_b32 v194, 1, v2
        v_lshlrev_b32 v192, 4, v194
        v_add_u32 v192, s17, v192
        v_mov_b32 v193, s19
        v_mov_b32 v183, 0x64006400
        v_mov_b32 v184, 0xe400e400
        v_mov_b32 v185, 0x3c003c00
        // this lane's row, read through the epilogue's pairing, and its sixteen bytes of a chunk
        v_add_u32 v194, v192, v3
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v195, 4, v194
        v_lshlrev_b32 v195, 3, v195
        v_bfe_u32 v196, v194, 3, 1
        v_lshl_add_u32 v195, v196, 2, v195
        v_and_b32 v196, 3, v194
        v_add_nc_u32 v195, v195, v196
        v_bfe_u32 v196, v194, 2, 1
        v_mul_u32_u24 v196, s48, v196
        v_add_nc_u32 v194, v195, v196
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v195, 0xffffff80, v194
        v_bfe_u32 v196, v194, 4, 3
        v_lshl_add_u32 v195, v196, 3, v195
        v_bfe_u32 v196, v194, 3, 1
        v_lshl_add_u32 v195, v196, 2, v195
        v_and_b32 v196, 3, v194
        v_add_nc_u32 v195, v195, v196
        v_bfe_u32 v196, v194, 2, 1
        v_lshl_add_u32 v195, v196, 6, v195
        v_cmp_gt_u32 vcc_lo, 2304, v194
        v_cndmask_b32 v194, v194, v195, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v195, s24, v194
        v_mul_lo_u32 v186, s23, v195
        v_and_b32 v195, s27, v194
        v_mul_u32_u24 v195, 144, v195
        v_add_u32 v186, v186, v195
        v_lshlrev_b32 v195, 4, v4
        v_add_u32 v186, v186, v195
        // the row whose scales this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v194, 3, v4
        v_add_u32 v194, v3, v194
        v_and_b32 v194, 15, v194
        v_add_u32 v194, v192, v194
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read1
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated1
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v195, 4, v194
        v_lshlrev_b32 v195, 3, v195
        v_bfe_u32 v196, v194, 3, 1
        v_lshl_add_u32 v195, v196, 2, v195
        v_and_b32 v196, 3, v194
        v_add_nc_u32 v195, v195, v196
        v_bfe_u32 v196, v194, 2, 1
        v_mul_u32_u24 v196, s48, v196
        v_add_nc_u32 v194, v195, v196
        s_branch .Lrow_read1
.Lrow_rotated1:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v195, 0xffffff80, v194
        v_bfe_u32 v196, v194, 4, 3
        v_lshl_add_u32 v195, v196, 3, v195
        v_bfe_u32 v196, v194, 3, 1
        v_lshl_add_u32 v195, v196, 2, v195
        v_and_b32 v196, 3, v194
        v_add_nc_u32 v195, v195, v196
        v_bfe_u32 v196, v194, 2, 1
        v_lshl_add_u32 v195, v196, 6, v195
        v_cmp_gt_u32 vcc_lo, 2304, v194
        v_cndmask_b32 v194, v194, v195, vcc_lo
.Lrow_read1:
        v_lshrrev_b32 v195, s24, v194
        v_mul_lo_u32 v187, s23, v195
        v_and_b32 v195, s27, v194
        v_mul_u32_u24 v195, 144, v195
        v_add_u32 v187, v187, v195
        // The activation tile is lane-major; this lane reads the tile's contraction step 2j + h, its half
        // A or B: sixteen times its column lane, 512 times its half.
        v_lshlrev_b32 v196, 4, v3
        v_lshl_add_u32 v196, v4, 9, v196
        v_lshrrev_b32 v195, 4, v193
        v_add_u32 v194, 0, v195
        v_mul_lo_u32 v188, s20, v194
        v_add_u32 v188, v188, v196
        v_add_u32 v194, 1, v195
        v_mul_lo_u32 v189, s20, v194
        v_add_u32 v189, v189, v196
        v_add_u32 v194, 2, v195
        v_mul_lo_u32 v190, s20, v194
        v_add_u32 v190, v190, v196
        v_add_u32 v194, 3, v195
        v_mul_lo_u32 v191, s20, v194
        v_add_u32 v191, v191, v196
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_mov_b32 v144, 0
        v_mov_b32 v145, 0
        v_mov_b32 v146, 0
        v_mov_b32 v147, 0
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        v_mov_b32 v152, 0
        v_mov_b32 v153, 0
        v_mov_b32 v154, 0
        v_mov_b32 v155, 0
        v_mov_b32 v156, 0
        v_mov_b32 v157, 0
        v_mov_b32 v158, 0
        v_mov_b32 v159, 0
        v_mov_b32 v160, 0
        v_mov_b32 v161, 0
        s_mov_b32 s21, 0
        // **The contraction cut in two**: 4 waves, this wave's slice (its wave over 2) begins at its share of the steps; the second slice's totals cross 8192 bytes of local memory
        v_readfirstlane_b32 s36, v2
        s_lshr_b32 s36, s36, 1
        s_lshr_b32 s22, s10, 1
        s_mul_i32 s37, s36, s22
        s_mul_i32 s38, s37, s26
        v_add_u32 v186, s38, v186
        v_add_u32 v187, s38, v187
        s_lshl_b32 s39, s37, 13
        v_add_u32 v188, s39, v188
        v_add_u32 v189, s39, v189
        v_add_u32 v190, s39, v190
        v_add_u32 v191, s39, v191
        // **Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the
        // step's header with the step's first) while this one is spent, the next step's first with the last.
        global_load_dwordx4 v[8:11], v186, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v186, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v187, s[6:7]
        global_load_dwordx4 v[28:31], v188, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v189, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v190, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v191, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v188, s[8:9] offset:256
        global_load_dwordx4 v[48:51], v189, s[8:9] offset:256
        global_load_dwordx4 v[52:55], v190, s[8:9] offset:256
        global_load_dwordx4 v[56:59], v191, s[8:9] offset:256
.Lstep:
        global_load_dwordx4 v[60:63], v188, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v189, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v190, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v191, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v188, s[8:9] offset:1280
        global_load_dwordx4 v[80:83], v189, s[8:9] offset:1280
        global_load_dwordx4 v[84:87], v190, s[8:9] offset:1280
        global_load_dwordx4 v[88:91], v191, s[8:9] offset:1280
        s_wait_loadcnt 0x8
        // the partner row's header: d and -dmin in f32, then each sub-block's six-bit pair
        v_cvt_f32_f16 v194, v24
        v_lshrrev_b32 v195, 16, v24
        v_cvt_f32_f16 v195, v195
        v_xor_b32 v195, 0x80000000, v195
        v_bfe_u32 v167, v25, 0, 6
        v_bfe_u32 v175, v26, 0, 6
        v_cvt_f32_u32 v167, v167
        v_cvt_f32_u32 v175, v175
        v_mul_f32 v167, v194, v167
        v_mul_f32 v175, v195, v175
        v_bfe_u32 v168, v25, 8, 6
        v_bfe_u32 v176, v26, 8, 6
        v_cvt_f32_u32 v168, v168
        v_cvt_f32_u32 v176, v176
        v_mul_f32 v168, v194, v168
        v_mul_f32 v176, v195, v176
        v_bfe_u32 v169, v25, 16, 6
        v_bfe_u32 v177, v26, 16, 6
        v_cvt_f32_u32 v169, v169
        v_cvt_f32_u32 v177, v177
        v_mul_f32 v169, v194, v169
        v_mul_f32 v177, v195, v177
        v_bfe_u32 v170, v25, 24, 6
        v_bfe_u32 v178, v26, 24, 6
        v_cvt_f32_u32 v170, v170
        v_cvt_f32_u32 v178, v178
        v_mul_f32 v170, v194, v170
        v_mul_f32 v178, v195, v178
        v_bfe_u32 v171, v27, 0, 4
        v_bfe_u32 v196, v25, 6, 2
        v_lshl_or_b32 v171, v196, 4, v171
        v_bfe_u32 v179, v27, 4, 4
        v_bfe_u32 v196, v26, 6, 2
        v_lshl_or_b32 v179, v196, 4, v179
        v_cvt_f32_u32 v171, v171
        v_cvt_f32_u32 v179, v179
        v_mul_f32 v171, v194, v171
        v_mul_f32 v179, v195, v179
        v_bfe_u32 v172, v27, 8, 4
        v_bfe_u32 v196, v25, 14, 2
        v_lshl_or_b32 v172, v196, 4, v172
        v_bfe_u32 v180, v27, 12, 4
        v_bfe_u32 v196, v26, 14, 2
        v_lshl_or_b32 v180, v196, 4, v180
        v_cvt_f32_u32 v172, v172
        v_cvt_f32_u32 v180, v180
        v_mul_f32 v172, v194, v172
        v_mul_f32 v180, v195, v180
        v_bfe_u32 v173, v27, 16, 4
        v_bfe_u32 v196, v25, 22, 2
        v_lshl_or_b32 v173, v196, 4, v173
        v_bfe_u32 v181, v27, 20, 4
        v_bfe_u32 v196, v26, 22, 2
        v_lshl_or_b32 v181, v196, 4, v181
        v_cvt_f32_u32 v173, v173
        v_cvt_f32_u32 v181, v181
        v_mul_f32 v173, v194, v173
        v_mul_f32 v181, v195, v181
        v_bfe_u32 v174, v27, 24, 4
        v_bfe_u32 v196, v25, 30, 2
        v_lshl_or_b32 v174, v196, 4, v174
        v_bfe_u32 v182, v27, 28, 4
        v_bfe_u32 v196, v26, 30, 2
        v_lshl_or_b32 v182, v196, 4, v182
        v_cvt_f32_u32 v174, v174
        v_cvt_f32_u32 v182, v182
        v_mul_f32 v174, v194, v174
        v_mul_f32 v182, v195, v182
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v8
        v_and_b32 v97, 0x0f0f0f0f, v9
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v28, v185, 0
        v_dot2_f32_f16 v162, v29, v185, v162
        v_dot2_f32_f16 v162, v30, v185, v162
        v_dot2_f32_f16 v162, v31, v185, v162
        v_dot2_f32_f16 v163, v32, v185, 0
        v_dot2_f32_f16 v163, v33, v185, v163
        v_dot2_f32_f16 v163, v34, v185, v163
        v_dot2_f32_f16 v163, v35, v185, v163
        v_dot2_f32_f16 v164, v36, v185, 0
        v_dot2_f32_f16 v164, v37, v185, v164
        v_dot2_f32_f16 v164, v38, v185, v164
        v_dot2_f32_f16 v164, v39, v185, v164
        v_dot2_f32_f16 v165, v40, v185, 0
        v_dot2_f32_f16 v165, v41, v185, v165
        v_dot2_f32_f16 v165, v42, v185, v165
        v_dot2_f32_f16 v165, v43, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[40:43], 0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v10
        v_and_b32 v97, 0x0f0f0f0f, v11
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v44, v185, v162
        v_dot2_f32_f16 v162, v45, v185, v162
        v_dot2_f32_f16 v162, v46, v185, v162
        v_dot2_f32_f16 v162, v47, v185, v162
        v_dot2_f32_f16 v163, v48, v185, v163
        v_dot2_f32_f16 v163, v49, v185, v163
        v_dot2_f32_f16 v163, v50, v185, v163
        v_dot2_f32_f16 v163, v51, v185, v163
        v_dot2_f32_f16 v164, v52, v185, v164
        v_dot2_f32_f16 v164, v53, v185, v164
        v_dot2_f32_f16 v164, v54, v185, v164
        v_dot2_f32_f16 v164, v55, v185, v164
        v_dot2_f32_f16 v165, v56, v185, v165
        v_dot2_f32_f16 v165, v57, v185, v165
        v_dot2_f32_f16 v165, v58, v185, v165
        v_dot2_f32_f16 v165, v59, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[44:47], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[48:51], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[52:55], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[56:59], v[122:129]
        // sub-block 0's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v167, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v167, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v167, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v167, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v167, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v167, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v167, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v167, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v175, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v175, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v175, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v175, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v175, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v175, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v175, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v175, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v167, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v167, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v167, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v167, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v167, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v167, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v167, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v167, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v175, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v175, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v175, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v175, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v175, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v175, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v175, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v175, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v167, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v167, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v167, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v167, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v167, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v167, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v167, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v167, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v175, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v175, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v175, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v175, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v175, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v175, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v175, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v175, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v167, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v167, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v167, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v167, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v167, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v167, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v167, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v167, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v175, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v175, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v175, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v175, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v175, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v175, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v175, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v175, v165 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[28:31], v188, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v189, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v190, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v191, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v188, s[8:9] offset:2304
        global_load_dwordx4 v[48:51], v189, s[8:9] offset:2304
        global_load_dwordx4 v[52:55], v190, s[8:9] offset:2304
        global_load_dwordx4 v[56:59], v191, s[8:9] offset:2304
        s_wait_loadcnt 0x8
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v8
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v9
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v60, v185, 0
        v_dot2_f32_f16 v162, v61, v185, v162
        v_dot2_f32_f16 v162, v62, v185, v162
        v_dot2_f32_f16 v162, v63, v185, v162
        v_dot2_f32_f16 v163, v64, v185, 0
        v_dot2_f32_f16 v163, v65, v185, v163
        v_dot2_f32_f16 v163, v66, v185, v163
        v_dot2_f32_f16 v163, v67, v185, v163
        v_dot2_f32_f16 v164, v68, v185, 0
        v_dot2_f32_f16 v164, v69, v185, v164
        v_dot2_f32_f16 v164, v70, v185, v164
        v_dot2_f32_f16 v164, v71, v185, v164
        v_dot2_f32_f16 v165, v72, v185, 0
        v_dot2_f32_f16 v165, v73, v185, v165
        v_dot2_f32_f16 v165, v74, v185, v165
        v_dot2_f32_f16 v165, v75, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[68:71], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[72:75], 0
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v10
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v11
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v76, v185, v162
        v_dot2_f32_f16 v162, v77, v185, v162
        v_dot2_f32_f16 v162, v78, v185, v162
        v_dot2_f32_f16 v162, v79, v185, v162
        v_dot2_f32_f16 v163, v80, v185, v163
        v_dot2_f32_f16 v163, v81, v185, v163
        v_dot2_f32_f16 v163, v82, v185, v163
        v_dot2_f32_f16 v163, v83, v185, v163
        v_dot2_f32_f16 v164, v84, v185, v164
        v_dot2_f32_f16 v164, v85, v185, v164
        v_dot2_f32_f16 v164, v86, v185, v164
        v_dot2_f32_f16 v164, v87, v185, v164
        v_dot2_f32_f16 v165, v88, v185, v165
        v_dot2_f32_f16 v165, v89, v185, v165
        v_dot2_f32_f16 v165, v90, v185, v165
        v_dot2_f32_f16 v165, v91, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[84:87], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[88:91], v[122:129]
        // sub-block 1's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v168, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v168, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v168, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v168, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v168, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v168, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v168, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v168, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v176, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v176, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v176, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v176, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v176, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v176, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v176, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v176, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v168, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v168, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v168, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v168, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v168, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v168, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v168, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v168, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v176, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v176, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v176, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v176, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v176, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v176, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v176, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v176, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v168, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v168, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v168, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v168, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v168, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v168, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v168, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v168, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v176, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v176, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v176, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v176, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v176, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v176, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v176, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v176, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v168, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v168, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v168, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v168, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v168, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v168, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v168, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v168, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v176, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v176, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v176, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v176, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v176, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v176, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v176, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v176, v165 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[60:63], v188, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v189, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v190, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v191, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v188, s[8:9] offset:3328
        global_load_dwordx4 v[80:83], v189, s[8:9] offset:3328
        global_load_dwordx4 v[84:87], v190, s[8:9] offset:3328
        global_load_dwordx4 v[88:91], v191, s[8:9] offset:3328
        s_wait_loadcnt 0x8
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v12
        v_and_b32 v97, 0x0f0f0f0f, v13
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v28, v185, 0
        v_dot2_f32_f16 v162, v29, v185, v162
        v_dot2_f32_f16 v162, v30, v185, v162
        v_dot2_f32_f16 v162, v31, v185, v162
        v_dot2_f32_f16 v163, v32, v185, 0
        v_dot2_f32_f16 v163, v33, v185, v163
        v_dot2_f32_f16 v163, v34, v185, v163
        v_dot2_f32_f16 v163, v35, v185, v163
        v_dot2_f32_f16 v164, v36, v185, 0
        v_dot2_f32_f16 v164, v37, v185, v164
        v_dot2_f32_f16 v164, v38, v185, v164
        v_dot2_f32_f16 v164, v39, v185, v164
        v_dot2_f32_f16 v165, v40, v185, 0
        v_dot2_f32_f16 v165, v41, v185, v165
        v_dot2_f32_f16 v165, v42, v185, v165
        v_dot2_f32_f16 v165, v43, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[40:43], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v14
        v_and_b32 v97, 0x0f0f0f0f, v15
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v44, v185, v162
        v_dot2_f32_f16 v162, v45, v185, v162
        v_dot2_f32_f16 v162, v46, v185, v162
        v_dot2_f32_f16 v162, v47, v185, v162
        v_dot2_f32_f16 v163, v48, v185, v163
        v_dot2_f32_f16 v163, v49, v185, v163
        v_dot2_f32_f16 v163, v50, v185, v163
        v_dot2_f32_f16 v163, v51, v185, v163
        v_dot2_f32_f16 v164, v52, v185, v164
        v_dot2_f32_f16 v164, v53, v185, v164
        v_dot2_f32_f16 v164, v54, v185, v164
        v_dot2_f32_f16 v164, v55, v185, v164
        v_dot2_f32_f16 v165, v56, v185, v165
        v_dot2_f32_f16 v165, v57, v185, v165
        v_dot2_f32_f16 v165, v58, v185, v165
        v_dot2_f32_f16 v165, v59, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[44:47], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[48:51], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[52:55], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[56:59], v[122:129]
        // sub-block 2's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v169, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v169, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v169, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v169, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v169, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v169, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v169, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v169, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v177, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v177, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v177, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v177, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v177, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v177, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v177, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v177, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v169, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v169, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v169, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v169, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v169, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v169, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v169, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v169, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v177, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v177, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v177, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v177, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v177, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v177, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v177, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v177, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v169, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v169, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v169, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v169, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v169, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v169, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v169, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v169, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v177, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v177, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v177, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v177, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v177, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v177, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v177, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v177, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v169, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v169, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v169, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v169, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v169, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v169, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v169, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v169, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v177, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v177, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v177, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v177, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v177, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v177, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v177, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v177, v165 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[16:19], v186, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v186, s[6:7] offset:112
        global_load_dwordx4 v[28:31], v188, s[8:9] offset:4096
        global_load_dwordx4 v[32:35], v189, s[8:9] offset:4096
        global_load_dwordx4 v[36:39], v190, s[8:9] offset:4096
        global_load_dwordx4 v[40:43], v191, s[8:9] offset:4096
        global_load_dwordx4 v[44:47], v188, s[8:9] offset:4352
        global_load_dwordx4 v[48:51], v189, s[8:9] offset:4352
        global_load_dwordx4 v[52:55], v190, s[8:9] offset:4352
        global_load_dwordx4 v[56:59], v191, s[8:9] offset:4352
        s_wait_loadcnt 0xa
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v12
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v13
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v60, v185, 0
        v_dot2_f32_f16 v162, v61, v185, v162
        v_dot2_f32_f16 v162, v62, v185, v162
        v_dot2_f32_f16 v162, v63, v185, v162
        v_dot2_f32_f16 v163, v64, v185, 0
        v_dot2_f32_f16 v163, v65, v185, v163
        v_dot2_f32_f16 v163, v66, v185, v163
        v_dot2_f32_f16 v163, v67, v185, v163
        v_dot2_f32_f16 v164, v68, v185, 0
        v_dot2_f32_f16 v164, v69, v185, v164
        v_dot2_f32_f16 v164, v70, v185, v164
        v_dot2_f32_f16 v164, v71, v185, v164
        v_dot2_f32_f16 v165, v72, v185, 0
        v_dot2_f32_f16 v165, v73, v185, v165
        v_dot2_f32_f16 v165, v74, v185, v165
        v_dot2_f32_f16 v165, v75, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[68:71], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[72:75], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v14
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v15
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v76, v185, v162
        v_dot2_f32_f16 v162, v77, v185, v162
        v_dot2_f32_f16 v162, v78, v185, v162
        v_dot2_f32_f16 v162, v79, v185, v162
        v_dot2_f32_f16 v163, v80, v185, v163
        v_dot2_f32_f16 v163, v81, v185, v163
        v_dot2_f32_f16 v163, v82, v185, v163
        v_dot2_f32_f16 v163, v83, v185, v163
        v_dot2_f32_f16 v164, v84, v185, v164
        v_dot2_f32_f16 v164, v85, v185, v164
        v_dot2_f32_f16 v164, v86, v185, v164
        v_dot2_f32_f16 v164, v87, v185, v164
        v_dot2_f32_f16 v165, v88, v185, v165
        v_dot2_f32_f16 v165, v89, v185, v165
        v_dot2_f32_f16 v165, v90, v185, v165
        v_dot2_f32_f16 v165, v91, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[84:87], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[88:91], v[122:129]
        // sub-block 3's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v170, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v170, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v170, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v170, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v170, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v170, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v170, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v170, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v178, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v178, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v178, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v178, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v178, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v178, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v178, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v178, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v170, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v170, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v170, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v170, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v170, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v170, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v170, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v170, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v178, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v178, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v178, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v178, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v178, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v178, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v178, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v178, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v170, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v170, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v170, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v170, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v170, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v170, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v170, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v170, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v178, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v178, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v178, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v178, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v178, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v178, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v178, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v178, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v170, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v170, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v170, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v170, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v170, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v170, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v170, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v170, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v178, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v178, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v178, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v178, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v178, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v178, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v178, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v178, v165 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[60:63], v188, s[8:9] offset:5120
        global_load_dwordx4 v[64:67], v189, s[8:9] offset:5120
        global_load_dwordx4 v[68:71], v190, s[8:9] offset:5120
        global_load_dwordx4 v[72:75], v191, s[8:9] offset:5120
        global_load_dwordx4 v[76:79], v188, s[8:9] offset:5376
        global_load_dwordx4 v[80:83], v189, s[8:9] offset:5376
        global_load_dwordx4 v[84:87], v190, s[8:9] offset:5376
        global_load_dwordx4 v[88:91], v191, s[8:9] offset:5376
        s_wait_loadcnt 0x8
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v16
        v_and_b32 v97, 0x0f0f0f0f, v17
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v28, v185, 0
        v_dot2_f32_f16 v162, v29, v185, v162
        v_dot2_f32_f16 v162, v30, v185, v162
        v_dot2_f32_f16 v162, v31, v185, v162
        v_dot2_f32_f16 v163, v32, v185, 0
        v_dot2_f32_f16 v163, v33, v185, v163
        v_dot2_f32_f16 v163, v34, v185, v163
        v_dot2_f32_f16 v163, v35, v185, v163
        v_dot2_f32_f16 v164, v36, v185, 0
        v_dot2_f32_f16 v164, v37, v185, v164
        v_dot2_f32_f16 v164, v38, v185, v164
        v_dot2_f32_f16 v164, v39, v185, v164
        v_dot2_f32_f16 v165, v40, v185, 0
        v_dot2_f32_f16 v165, v41, v185, v165
        v_dot2_f32_f16 v165, v42, v185, v165
        v_dot2_f32_f16 v165, v43, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[40:43], 0
        // sub-block 0's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v18
        v_and_b32 v97, 0x0f0f0f0f, v19
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v44, v185, v162
        v_dot2_f32_f16 v162, v45, v185, v162
        v_dot2_f32_f16 v162, v46, v185, v162
        v_dot2_f32_f16 v162, v47, v185, v162
        v_dot2_f32_f16 v163, v48, v185, v163
        v_dot2_f32_f16 v163, v49, v185, v163
        v_dot2_f32_f16 v163, v50, v185, v163
        v_dot2_f32_f16 v163, v51, v185, v163
        v_dot2_f32_f16 v164, v52, v185, v164
        v_dot2_f32_f16 v164, v53, v185, v164
        v_dot2_f32_f16 v164, v54, v185, v164
        v_dot2_f32_f16 v164, v55, v185, v164
        v_dot2_f32_f16 v165, v56, v185, v165
        v_dot2_f32_f16 v165, v57, v185, v165
        v_dot2_f32_f16 v165, v58, v185, v165
        v_dot2_f32_f16 v165, v59, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[44:47], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[48:51], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[52:55], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[56:59], v[122:129]
        // sub-block 4's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v171, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v171, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v171, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v171, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v171, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v171, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v171, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v171, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v179, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v179, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v179, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v179, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v179, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v179, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v179, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v179, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v171, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v171, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v171, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v171, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v171, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v171, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v171, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v171, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v179, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v179, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v179, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v179, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v179, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v179, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v179, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v179, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v171, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v171, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v171, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v171, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v171, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v171, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v171, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v171, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v179, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v179, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v179, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v179, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v179, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v179, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v179, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v179, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v171, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v171, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v171, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v171, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v171, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v171, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v171, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v171, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v179, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v179, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v179, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v179, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v179, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v179, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v179, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v179, v165 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[28:31], v188, s[8:9] offset:6144
        global_load_dwordx4 v[32:35], v189, s[8:9] offset:6144
        global_load_dwordx4 v[36:39], v190, s[8:9] offset:6144
        global_load_dwordx4 v[40:43], v191, s[8:9] offset:6144
        global_load_dwordx4 v[44:47], v188, s[8:9] offset:6400
        global_load_dwordx4 v[48:51], v189, s[8:9] offset:6400
        global_load_dwordx4 v[52:55], v190, s[8:9] offset:6400
        global_load_dwordx4 v[56:59], v191, s[8:9] offset:6400
        s_wait_loadcnt 0x8
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v16
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v17
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v60, v185, 0
        v_dot2_f32_f16 v162, v61, v185, v162
        v_dot2_f32_f16 v162, v62, v185, v162
        v_dot2_f32_f16 v162, v63, v185, v162
        v_dot2_f32_f16 v163, v64, v185, 0
        v_dot2_f32_f16 v163, v65, v185, v163
        v_dot2_f32_f16 v163, v66, v185, v163
        v_dot2_f32_f16 v163, v67, v185, v163
        v_dot2_f32_f16 v164, v68, v185, 0
        v_dot2_f32_f16 v164, v69, v185, v164
        v_dot2_f32_f16 v164, v70, v185, v164
        v_dot2_f32_f16 v164, v71, v185, v164
        v_dot2_f32_f16 v165, v72, v185, 0
        v_dot2_f32_f16 v165, v73, v185, v165
        v_dot2_f32_f16 v165, v74, v185, v165
        v_dot2_f32_f16 v165, v75, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[68:71], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[72:75], 0
        // sub-block 1's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v18
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v19
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v76, v185, v162
        v_dot2_f32_f16 v162, v77, v185, v162
        v_dot2_f32_f16 v162, v78, v185, v162
        v_dot2_f32_f16 v162, v79, v185, v162
        v_dot2_f32_f16 v163, v80, v185, v163
        v_dot2_f32_f16 v163, v81, v185, v163
        v_dot2_f32_f16 v163, v82, v185, v163
        v_dot2_f32_f16 v163, v83, v185, v163
        v_dot2_f32_f16 v164, v84, v185, v164
        v_dot2_f32_f16 v164, v85, v185, v164
        v_dot2_f32_f16 v164, v86, v185, v164
        v_dot2_f32_f16 v164, v87, v185, v164
        v_dot2_f32_f16 v165, v88, v185, v165
        v_dot2_f32_f16 v165, v89, v185, v165
        v_dot2_f32_f16 v165, v90, v185, v165
        v_dot2_f32_f16 v165, v91, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[84:87], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[88:91], v[122:129]
        // sub-block 5's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v172, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v172, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v172, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v172, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v172, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v172, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v172, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v172, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v180, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v180, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v180, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v180, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v180, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v180, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v180, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v180, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v172, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v172, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v172, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v172, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v172, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v172, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v172, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v172, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v180, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v180, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v180, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v180, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v180, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v180, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v180, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v180, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v172, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v172, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v172, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v172, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v172, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v172, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v172, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v172, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v180, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v180, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v180, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v180, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v180, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v180, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v180, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v180, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v172, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v172, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v172, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v172, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v172, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v172, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v172, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v172, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v180, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v180, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v180, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v180, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v180, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v180, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v180, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v180, v165 row_share:7 row_mask:0xf bank_mask:0xf
        global_load_dwordx4 v[60:63], v188, s[8:9] offset:7168
        global_load_dwordx4 v[64:67], v189, s[8:9] offset:7168
        global_load_dwordx4 v[68:71], v190, s[8:9] offset:7168
        global_load_dwordx4 v[72:75], v191, s[8:9] offset:7168
        global_load_dwordx4 v[76:79], v188, s[8:9] offset:7424
        global_load_dwordx4 v[80:83], v189, s[8:9] offset:7424
        global_load_dwordx4 v[84:87], v190, s[8:9] offset:7424
        global_load_dwordx4 v[88:91], v191, s[8:9] offset:7424
        s_wait_loadcnt 0x8
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v20
        v_and_b32 v97, 0x0f0f0f0f, v21
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v28, v185, 0
        v_dot2_f32_f16 v162, v29, v185, v162
        v_dot2_f32_f16 v162, v30, v185, v162
        v_dot2_f32_f16 v162, v31, v185, v162
        v_dot2_f32_f16 v163, v32, v185, 0
        v_dot2_f32_f16 v163, v33, v185, v163
        v_dot2_f32_f16 v163, v34, v185, v163
        v_dot2_f32_f16 v163, v35, v185, v163
        v_dot2_f32_f16 v164, v36, v185, 0
        v_dot2_f32_f16 v164, v37, v185, v164
        v_dot2_f32_f16 v164, v38, v185, v164
        v_dot2_f32_f16 v164, v39, v185, v164
        v_dot2_f32_f16 v165, v40, v185, 0
        v_dot2_f32_f16 v165, v41, v185, v165
        v_dot2_f32_f16 v165, v42, v185, v165
        v_dot2_f32_f16 v165, v43, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[28:31], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[40:43], 0
        // sub-block 2's low nibbles of eight bytes, each byte a code under the seed's exponent
        v_and_b32 v96, 0x0f0f0f0f, v22
        v_and_b32 v97, 0x0f0f0f0f, v23
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v44, v185, v162
        v_dot2_f32_f16 v162, v45, v185, v162
        v_dot2_f32_f16 v162, v46, v185, v162
        v_dot2_f32_f16 v162, v47, v185, v162
        v_dot2_f32_f16 v163, v48, v185, v163
        v_dot2_f32_f16 v163, v49, v185, v163
        v_dot2_f32_f16 v163, v50, v185, v163
        v_dot2_f32_f16 v163, v51, v185, v163
        v_dot2_f32_f16 v164, v52, v185, v164
        v_dot2_f32_f16 v164, v53, v185, v164
        v_dot2_f32_f16 v164, v54, v185, v164
        v_dot2_f32_f16 v164, v55, v185, v164
        v_dot2_f32_f16 v165, v56, v185, v165
        v_dot2_f32_f16 v165, v57, v185, v165
        v_dot2_f32_f16 v165, v58, v185, v165
        v_dot2_f32_f16 v165, v59, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[44:47], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[48:51], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[52:55], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[56:59], v[122:129]
        // sub-block 6's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v173, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v173, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v173, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v173, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v173, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v173, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v173, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v173, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v181, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v181, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v181, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v181, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v181, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v181, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v181, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v181, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v173, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v173, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v173, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v173, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v173, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v173, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v173, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v173, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v181, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v181, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v181, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v181, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v181, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v181, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v181, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v181, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v173, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v173, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v173, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v173, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v173, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v173, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v173, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v173, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v181, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v181, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v181, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v181, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v181, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v181, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v181, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v181, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v173, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v173, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v173, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v173, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v173, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v173, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v173, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v173, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v181, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v181, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v181, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v181, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v181, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v181, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v181, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v181, v165 row_share:7 row_mask:0xf bank_mask:0xf
        v_add_u32 v188, 8192, v188
        v_add_u32 v189, 8192, v189
        v_add_u32 v190, 8192, v190
        v_add_u32 v191, 8192, v191
        v_add_u32 v186, s26, v186
        v_add_u32 v187, s26, v187
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc0 .Llast
        global_load_dwordx4 v[8:11], v186, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v186, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v187, s[6:7]
        global_load_dwordx4 v[28:31], v188, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v189, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v190, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v191, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v188, s[8:9] offset:256
        global_load_dwordx4 v[48:51], v189, s[8:9] offset:256
        global_load_dwordx4 v[52:55], v190, s[8:9] offset:256
        global_load_dwordx4 v[56:59], v191, s[8:9] offset:256
        s_wait_loadcnt 0xb
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v20
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v21
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v60, v185, 0
        v_dot2_f32_f16 v162, v61, v185, v162
        v_dot2_f32_f16 v162, v62, v185, v162
        v_dot2_f32_f16 v162, v63, v185, v162
        v_dot2_f32_f16 v163, v64, v185, 0
        v_dot2_f32_f16 v163, v65, v185, v163
        v_dot2_f32_f16 v163, v66, v185, v163
        v_dot2_f32_f16 v163, v67, v185, v163
        v_dot2_f32_f16 v164, v68, v185, 0
        v_dot2_f32_f16 v164, v69, v185, v164
        v_dot2_f32_f16 v164, v70, v185, v164
        v_dot2_f32_f16 v164, v71, v185, v164
        v_dot2_f32_f16 v165, v72, v185, 0
        v_dot2_f32_f16 v165, v73, v185, v165
        v_dot2_f32_f16 v165, v74, v185, v165
        v_dot2_f32_f16 v165, v75, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[68:71], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[72:75], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v22
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v23
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v76, v185, v162
        v_dot2_f32_f16 v162, v77, v185, v162
        v_dot2_f32_f16 v162, v78, v185, v162
        v_dot2_f32_f16 v162, v79, v185, v162
        v_dot2_f32_f16 v163, v80, v185, v163
        v_dot2_f32_f16 v163, v81, v185, v163
        v_dot2_f32_f16 v163, v82, v185, v163
        v_dot2_f32_f16 v163, v83, v185, v163
        v_dot2_f32_f16 v164, v84, v185, v164
        v_dot2_f32_f16 v164, v85, v185, v164
        v_dot2_f32_f16 v164, v86, v185, v164
        v_dot2_f32_f16 v164, v87, v185, v164
        v_dot2_f32_f16 v165, v88, v185, v165
        v_dot2_f32_f16 v165, v89, v185, v165
        v_dot2_f32_f16 v165, v90, v185, v165
        v_dot2_f32_f16 v165, v91, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[84:87], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[88:91], v[122:129]
        // sub-block 7's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v174, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v174, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v174, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v174, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v174, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v174, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v174, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v174, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v182, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v182, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v182, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v182, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v182, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v182, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v182, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v182, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v174, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v174, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v174, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v174, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v174, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v174, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v174, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v174, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v182, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v182, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v182, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v182, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v182, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v182, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v182, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v182, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v174, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v174, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v174, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v174, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v174, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v174, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v174, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v174, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v182, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v182, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v182, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v182, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v182, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v182, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v182, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v182, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v174, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v174, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v174, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v174, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v174, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v174, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v174, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v174, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v182, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v182, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v182, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v182, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v182, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v182, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v182, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v182, v165 row_share:7 row_mask:0xf bank_mask:0xf
        s_branch .Lstep
.Llast:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v20
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v21
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v60, v185, 0
        v_dot2_f32_f16 v162, v61, v185, v162
        v_dot2_f32_f16 v162, v62, v185, v162
        v_dot2_f32_f16 v162, v63, v185, v162
        v_dot2_f32_f16 v163, v64, v185, 0
        v_dot2_f32_f16 v163, v65, v185, v163
        v_dot2_f32_f16 v163, v66, v185, v163
        v_dot2_f32_f16 v163, v67, v185, v163
        v_dot2_f32_f16 v164, v68, v185, 0
        v_dot2_f32_f16 v164, v69, v185, v164
        v_dot2_f32_f16 v164, v70, v185, v164
        v_dot2_f32_f16 v164, v71, v185, v164
        v_dot2_f32_f16 v165, v72, v185, 0
        v_dot2_f32_f16 v165, v73, v185, v165
        v_dot2_f32_f16 v165, v74, v185, v165
        v_dot2_f32_f16 v165, v75, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[60:63], 0
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[64:67], 0
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[68:71], 0
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[72:75], 0
        // sub-block 3's high nibbles of eight bytes, each byte a code under the seed's exponent
        v_lshrrev_b32 v96, 4, v22
        v_and_b32 v96, 0x0f0f0f0f, v96
        v_lshrrev_b32 v97, 4, v23
        v_and_b32 v97, 0x0f0f0f0f, v97
        v_perm_b32 v92, v183, v96, 0x05020500
        v_perm_b32 v93, v183, v96, 0x05030501
        v_perm_b32 v94, v183, v97, 0x05020500
        v_perm_b32 v95, v183, v97, 0x05030501
        // the codes are exact halves once the seed's 1024 is taken away
        v_pk_add_f16 v92, v92, v184
        v_pk_add_f16 v93, v93, v184
        v_pk_add_f16 v94, v94, v184
        v_pk_add_f16 v95, v95, v184
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v162, v76, v185, v162
        v_dot2_f32_f16 v162, v77, v185, v162
        v_dot2_f32_f16 v162, v78, v185, v162
        v_dot2_f32_f16 v162, v79, v185, v162
        v_dot2_f32_f16 v163, v80, v185, v163
        v_dot2_f32_f16 v163, v81, v185, v163
        v_dot2_f32_f16 v163, v82, v185, v163
        v_dot2_f32_f16 v163, v83, v185, v163
        v_dot2_f32_f16 v164, v84, v185, v164
        v_dot2_f32_f16 v164, v85, v185, v164
        v_dot2_f32_f16 v164, v86, v185, v164
        v_dot2_f32_f16 v164, v87, v185, v164
        v_dot2_f32_f16 v165, v88, v185, v165
        v_dot2_f32_f16 v165, v89, v185, v165
        v_dot2_f32_f16 v165, v90, v185, v165
        v_dot2_f32_f16 v165, v91, v185, v165
        v_wmma_f32_16x16x16_f16 v[98:105], v[92:95], v[76:79], v[98:105]
        v_wmma_f32_16x16x16_f16 v[106:113], v[92:95], v[80:83], v[106:113]
        v_wmma_f32_16x16x16_f16 v[114:121], v[92:95], v[84:87], v[114:121]
        v_wmma_f32_16x16x16_f16 v[122:129], v[92:95], v[88:91], v[122:129]
        // sub-block 7's end: the token's sum, then s * P, then b * X
        v_permlanex16_b32 v166, v162, s40, s41
        v_add_f32 v162, v162, v166
        v_permlanex16_b32 v166, v163, s40, s41
        v_add_f32 v163, v163, v166
        v_permlanex16_b32 v166, v164, s40, s41
        v_add_f32 v164, v164, v166
        v_permlanex16_b32 v166, v165, s40, s41
        v_add_f32 v165, v165, v166
        v_fmac_f32_dpp v130, v174, v98 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v174, v99 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v174, v100 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v174, v101 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v174, v102 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v174, v103 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v174, v104 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v174, v105 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v182, v162 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v182, v162 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v182, v162 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v182, v162 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v182, v162 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v182, v162 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v182, v162 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v182, v162 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v174, v106 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v174, v107 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v174, v108 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v174, v109 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v174, v110 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v174, v111 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v174, v112 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v174, v113 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v182, v163 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v182, v163 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v182, v163 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v182, v163 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v182, v163 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v182, v163 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v182, v163 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v182, v163 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v174, v114 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v174, v115 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v174, v116 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v174, v117 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v174, v118 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v174, v119 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v174, v120 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v174, v121 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v182, v164 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v182, v164 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v182, v164 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v182, v164 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v182, v164 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v182, v164 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v182, v164 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v182, v164 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v174, v122 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v174, v123 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v174, v124 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v174, v125 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v174, v126 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v174, v127 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v174, v128 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v174, v129 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v182, v165 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v182, v165 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v182, v165 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v182, v165 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v182, v165 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v182, v165 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v182, v165 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v182, v165 row_share:7 row_mask:0xf bank_mask:0xf
        // the second slice's totals to local memory, then the first slice's sum of the two: first + second
        v_and_b32 v194, 63, v0
        v_mul_u32_u24 v194, 128, v194
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lfirst_slice
        ds_store_b128 v194, v[130:133] offset:0
        ds_store_b128 v194, v[134:137] offset:16
        ds_store_b128 v194, v[138:141] offset:32
        ds_store_b128 v194, v[142:145] offset:48
        ds_store_b128 v194, v[146:149] offset:64
        ds_store_b128 v194, v[150:153] offset:80
        ds_store_b128 v194, v[154:157] offset:96
        ds_store_b128 v194, v[158:161] offset:112
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfirst_slice:
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[8:11], v194 offset:0
        ds_load_b128 v[12:15], v194 offset:16
        ds_load_b128 v[16:19], v194 offset:32
        ds_load_b128 v[20:23], v194 offset:48
        ds_load_b128 v[24:27], v194 offset:64
        ds_load_b128 v[28:31], v194 offset:80
        ds_load_b128 v[32:35], v194 offset:96
        ds_load_b128 v[36:39], v194 offset:112
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v130, v130, v8
        v_add_f32 v131, v131, v9
        v_add_f32 v132, v132, v10
        v_add_f32 v133, v133, v11
        v_add_f32 v134, v134, v12
        v_add_f32 v135, v135, v13
        v_add_f32 v136, v136, v14
        v_add_f32 v137, v137, v15
        v_add_f32 v138, v138, v16
        v_add_f32 v139, v139, v17
        v_add_f32 v140, v140, v18
        v_add_f32 v141, v141, v19
        v_add_f32 v142, v142, v20
        v_add_f32 v143, v143, v21
        v_add_f32 v144, v144, v22
        v_add_f32 v145, v145, v23
        v_add_f32 v146, v146, v24
        v_add_f32 v147, v147, v25
        v_add_f32 v148, v148, v26
        v_add_f32 v149, v149, v27
        v_add_f32 v150, v150, v28
        v_add_f32 v151, v151, v29
        v_add_f32 v152, v152, v30
        v_add_f32 v153, v153, v31
        v_add_f32 v154, v154, v32
        v_add_f32 v155, v155, v33
        v_add_f32 v156, v156, v34
        v_add_f32 v157, v157, v35
        v_add_f32 v158, v158, v36
        v_add_f32 v159, v159, v37
        v_add_f32 v160, v160, v38
        v_add_f32 v161, v161, v39
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v193, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v192
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v130
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v130, v130, v11
        v_mul_f32 v130, v130, v134
        v_cvt_f16_f32 v130, v130
        v_mul_f32 v11, 0xbfb8aa3b, v131
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v131, v131, v11
        v_mul_f32 v131, v131, v135
        v_cvt_f16_f32 v131, v131
        v_mul_f32 v11, 0xbfb8aa3b, v132
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v132, v132, v11
        v_mul_f32 v132, v132, v136
        v_cvt_f16_f32 v132, v132
        v_mul_f32 v11, 0xbfb8aa3b, v133
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v133, v133, v11
        v_mul_f32 v133, v133, v137
        v_cvt_f16_f32 v133, v133
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v130, 0xffff, v130
        v_lshl_or_b32 v12, v132, 16, v130
        v_and_b32 v131, 0xffff, v131
        v_lshl_or_b32 v13, v133, 16, v131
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
        v_add_nc_u32 v8, v193, v3
        v_add_nc_u32 v8, 16, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v192
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v138
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v138, v138, v11
        v_mul_f32 v138, v138, v142
        v_cvt_f16_f32 v138, v138
        v_mul_f32 v11, 0xbfb8aa3b, v139
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v139, v139, v11
        v_mul_f32 v139, v139, v143
        v_cvt_f16_f32 v139, v139
        v_mul_f32 v11, 0xbfb8aa3b, v140
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v140, v140, v11
        v_mul_f32 v140, v140, v144
        v_cvt_f16_f32 v140, v140
        v_mul_f32 v11, 0xbfb8aa3b, v141
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v141, v141, v11
        v_mul_f32 v141, v141, v145
        v_cvt_f16_f32 v141, v141
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v138, 0xffff, v138
        v_lshl_or_b32 v12, v140, 16, v138
        v_and_b32 v139, 0xffff, v139
        v_lshl_or_b32 v13, v141, 16, v139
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
        v_add_nc_u32 v8, v193, v3
        v_add_nc_u32 v8, 32, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v192
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v146
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v146, v146, v11
        v_mul_f32 v146, v146, v150
        v_cvt_f16_f32 v146, v146
        v_mul_f32 v11, 0xbfb8aa3b, v147
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v147, v147, v11
        v_mul_f32 v147, v147, v151
        v_cvt_f16_f32 v147, v147
        v_mul_f32 v11, 0xbfb8aa3b, v148
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v148, v148, v11
        v_mul_f32 v148, v148, v152
        v_cvt_f16_f32 v148, v148
        v_mul_f32 v11, 0xbfb8aa3b, v149
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v149, v149, v11
        v_mul_f32 v149, v149, v153
        v_cvt_f16_f32 v149, v149
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v146, 0xffff, v146
        v_lshl_or_b32 v12, v148, 16, v146
        v_and_b32 v147, 0xffff, v147
        v_lshl_or_b32 v13, v149, 16, v147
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
        v_add_nc_u32 v8, v193, v3
        v_add_nc_u32 v8, 48, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v192
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v154
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v154, v154, v11
        v_mul_f32 v154, v154, v158
        v_cvt_f16_f32 v154, v154
        v_mul_f32 v11, 0xbfb8aa3b, v155
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v155, v155, v11
        v_mul_f32 v155, v155, v159
        v_cvt_f16_f32 v155, v155
        v_mul_f32 v11, 0xbfb8aa3b, v156
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v156, v156, v11
        v_mul_f32 v156, v156, v160
        v_cvt_f16_f32 v156, v156
        v_mul_f32 v11, 0xbfb8aa3b, v157
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v157, v157, v11
        v_mul_f32 v157, v157, v161
        v_cvt_f16_f32 v157, v157
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v154, 0xffff, v154
        v_lshl_or_b32 v12, v156, 16, v154
        v_and_b32 v155, 0xffff, v155
        v_lshl_or_b32 v13, v157, 16, v155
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
        v_add_nc_u32 v13, 0, v192
        v_add_nc_u32 v8, v193, v3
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
        v_mul_f32 v28, v130, v20
        v_fma_f32 v28, -v134, v24, v28
        v_mul_f32 v32, v134, v20
        v_fma_f32 v32, v130, v24, v32
        v_mul_f32 v29, v131, v21
        v_fma_f32 v29, -v135, v25, v29
        v_mul_f32 v33, v135, v21
        v_fma_f32 v33, v131, v25, v33
        v_mul_f32 v30, v132, v22
        v_fma_f32 v30, -v136, v26, v30
        v_mul_f32 v34, v136, v22
        v_fma_f32 v34, v132, v26, v34
        v_mul_f32 v31, v133, v23
        v_fma_f32 v31, -v137, v27, v31
        v_mul_f32 v35, v137, v23
        v_fma_f32 v35, v133, v27, v35
        v_mov_b32 v130, v28
        v_mov_b32 v134, v32
        v_mov_b32 v131, v29
        v_mov_b32 v135, v33
        v_mov_b32 v132, v30
        v_mov_b32 v136, v34
        v_mov_b32 v133, v31
        v_mov_b32 v137, v35
.Lepilogue_still0_0:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_0
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[130:133], s[46:47]
        global_store_dwordx4 v9, v[134:137], s[46:47] offset:256
.Lepilogue_keys0_0:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_0
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_and_b32 v130, 0xffff, v130
        v_lshl_or_b32 v36, v131, 16, v130
        v_and_b32 v132, 0xffff, v132
        v_lshl_or_b32 v37, v133, 16, v132
        v_and_b32 v134, 0xffff, v134
        v_lshl_or_b32 v38, v135, 16, v134
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v39, v137, 16, v136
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
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_and_b32 v130, 0xffff, v130
        v_lshl_or_b32 v36, v131, 16, v130
        v_and_b32 v132, 0xffff, v132
        v_lshl_or_b32 v37, v133, 16, v132
        v_and_b32 v134, 0xffff, v134
        v_lshl_or_b32 v38, v135, 16, v134
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v39, v137, 16, v136
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_0:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v193, v3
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
        v_mul_f32 v28, v138, v20
        v_fma_f32 v28, -v142, v24, v28
        v_mul_f32 v32, v142, v20
        v_fma_f32 v32, v138, v24, v32
        v_mul_f32 v29, v139, v21
        v_fma_f32 v29, -v143, v25, v29
        v_mul_f32 v33, v143, v21
        v_fma_f32 v33, v139, v25, v33
        v_mul_f32 v30, v140, v22
        v_fma_f32 v30, -v144, v26, v30
        v_mul_f32 v34, v144, v22
        v_fma_f32 v34, v140, v26, v34
        v_mul_f32 v31, v141, v23
        v_fma_f32 v31, -v145, v27, v31
        v_mul_f32 v35, v145, v23
        v_fma_f32 v35, v141, v27, v35
        v_mov_b32 v138, v28
        v_mov_b32 v142, v32
        v_mov_b32 v139, v29
        v_mov_b32 v143, v33
        v_mov_b32 v140, v30
        v_mov_b32 v144, v34
        v_mov_b32 v141, v31
        v_mov_b32 v145, v35
.Lepilogue_still0_1:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_1
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[138:141], s[46:47]
        global_store_dwordx4 v9, v[142:145], s[46:47] offset:256
.Lepilogue_keys0_1:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_1
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_cvt_f16_f32 v144, v144
        v_cvt_f16_f32 v145, v145
        v_and_b32 v138, 0xffff, v138
        v_lshl_or_b32 v36, v139, 16, v138
        v_and_b32 v140, 0xffff, v140
        v_lshl_or_b32 v37, v141, 16, v140
        v_and_b32 v142, 0xffff, v142
        v_lshl_or_b32 v38, v143, 16, v142
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v39, v145, 16, v144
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
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_cvt_f16_f32 v144, v144
        v_cvt_f16_f32 v145, v145
        v_and_b32 v138, 0xffff, v138
        v_lshl_or_b32 v36, v139, 16, v138
        v_and_b32 v140, 0xffff, v140
        v_lshl_or_b32 v37, v141, 16, v140
        v_and_b32 v142, 0xffff, v142
        v_lshl_or_b32 v38, v143, 16, v142
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v39, v145, 16, v144
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_1:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v193, v3
        v_add_nc_u32 v8, 32, v8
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
        s_cbranch_execz .Lepilogue_values0_2
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_2
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v146, v20
        v_fma_f32 v28, -v150, v24, v28
        v_mul_f32 v32, v150, v20
        v_fma_f32 v32, v146, v24, v32
        v_mul_f32 v29, v147, v21
        v_fma_f32 v29, -v151, v25, v29
        v_mul_f32 v33, v151, v21
        v_fma_f32 v33, v147, v25, v33
        v_mul_f32 v30, v148, v22
        v_fma_f32 v30, -v152, v26, v30
        v_mul_f32 v34, v152, v22
        v_fma_f32 v34, v148, v26, v34
        v_mul_f32 v31, v149, v23
        v_fma_f32 v31, -v153, v27, v31
        v_mul_f32 v35, v153, v23
        v_fma_f32 v35, v149, v27, v35
        v_mov_b32 v146, v28
        v_mov_b32 v150, v32
        v_mov_b32 v147, v29
        v_mov_b32 v151, v33
        v_mov_b32 v148, v30
        v_mov_b32 v152, v34
        v_mov_b32 v149, v31
        v_mov_b32 v153, v35
.Lepilogue_still0_2:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_2
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[146:149], s[46:47]
        global_store_dwordx4 v9, v[150:153], s[46:47] offset:256
.Lepilogue_keys0_2:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_2
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v146, v146
        v_cvt_f16_f32 v147, v147
        v_cvt_f16_f32 v148, v148
        v_cvt_f16_f32 v149, v149
        v_cvt_f16_f32 v150, v150
        v_cvt_f16_f32 v151, v151
        v_cvt_f16_f32 v152, v152
        v_cvt_f16_f32 v153, v153
        v_and_b32 v146, 0xffff, v146
        v_lshl_or_b32 v36, v147, 16, v146
        v_and_b32 v148, 0xffff, v148
        v_lshl_or_b32 v37, v149, 16, v148
        v_and_b32 v150, 0xffff, v150
        v_lshl_or_b32 v38, v151, 16, v150
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v39, v153, 16, v152
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_2:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_2:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_2
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v146, v146
        v_cvt_f16_f32 v147, v147
        v_cvt_f16_f32 v148, v148
        v_cvt_f16_f32 v149, v149
        v_cvt_f16_f32 v150, v150
        v_cvt_f16_f32 v151, v151
        v_cvt_f16_f32 v152, v152
        v_cvt_f16_f32 v153, v153
        v_and_b32 v146, 0xffff, v146
        v_lshl_or_b32 v36, v147, 16, v146
        v_and_b32 v148, 0xffff, v148
        v_lshl_or_b32 v37, v149, 16, v148
        v_and_b32 v150, 0xffff, v150
        v_lshl_or_b32 v38, v151, 16, v150
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v39, v153, 16, v152
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_2:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v193, v3
        v_add_nc_u32 v8, 48, v8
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
        s_cbranch_execz .Lepilogue_values0_3
        // i: the lane's first pair in its head
        v_bfe_u32 v11, v13, 4, 3
        v_lshlrev_b32 v11, 3, v11
        v_lshl_add_u32 v11, v4, 2, v11
        s_bitcmp1_b32 s44, 8
        s_cbranch_scc0 .Lepilogue_still0_3
        v_lshlrev_b32 v9, 9, v16
        v_lshl_add_u32 v9, v11, 2, v9
        global_load_dwordx4 v[20:23], v9, s[50:51]
        global_load_dwordx4 v[24:27], v9, s[50:51] offset:256
        s_wait_loadcnt 0x0
        v_mul_f32 v28, v154, v20
        v_fma_f32 v28, -v158, v24, v28
        v_mul_f32 v32, v158, v20
        v_fma_f32 v32, v154, v24, v32
        v_mul_f32 v29, v155, v21
        v_fma_f32 v29, -v159, v25, v29
        v_mul_f32 v33, v159, v21
        v_fma_f32 v33, v155, v25, v33
        v_mul_f32 v30, v156, v22
        v_fma_f32 v30, -v160, v26, v30
        v_mul_f32 v34, v160, v22
        v_fma_f32 v34, v156, v26, v34
        v_mul_f32 v31, v157, v23
        v_fma_f32 v31, -v161, v27, v31
        v_mul_f32 v35, v161, v23
        v_fma_f32 v35, v157, v27, v35
        v_mov_b32 v154, v28
        v_mov_b32 v158, v32
        v_mov_b32 v155, v29
        v_mov_b32 v159, v33
        v_mov_b32 v156, v30
        v_mov_b32 v160, v34
        v_mov_b32 v157, v31
        v_mov_b32 v161, v35
.Lepilogue_still0_3:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_3
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[154:157], s[46:47]
        global_store_dwordx4 v9, v[158:161], s[46:47] offset:256
.Lepilogue_keys0_3:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_3
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v154, v154
        v_cvt_f16_f32 v155, v155
        v_cvt_f16_f32 v156, v156
        v_cvt_f16_f32 v157, v157
        v_cvt_f16_f32 v158, v158
        v_cvt_f16_f32 v159, v159
        v_cvt_f16_f32 v160, v160
        v_cvt_f16_f32 v161, v161
        v_and_b32 v154, 0xffff, v154
        v_lshl_or_b32 v36, v155, 16, v154
        v_and_b32 v156, 0xffff, v156
        v_lshl_or_b32 v37, v157, 16, v156
        v_and_b32 v158, 0xffff, v158
        v_lshl_or_b32 v38, v159, 16, v158
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v39, v161, 16, v160
        global_store_dwordx2 v9, v[36:37], s[52:53]
        global_store_dwordx2 v9, v[38:39], s[52:53] offset:128
.Lepilogue_keyed0_3:
        s_mov_b32 exec_lo, s62
.Lepilogue_values0_3:
        s_xor_b32 exec_lo, s61, exec_lo
        s_cbranch_execz .Lepilogue_next0_3
        // a value row: its eight halves, as they lie, to the cache row
        v_subrev_nc_u32 v9, 2304, v13
        v_lshl_add_u32 v9, v4, 3, v9
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v154, v154
        v_cvt_f16_f32 v155, v155
        v_cvt_f16_f32 v156, v156
        v_cvt_f16_f32 v157, v157
        v_cvt_f16_f32 v158, v158
        v_cvt_f16_f32 v159, v159
        v_cvt_f16_f32 v160, v160
        v_cvt_f16_f32 v161, v161
        v_and_b32 v154, 0xffff, v154
        v_lshl_or_b32 v36, v155, 16, v154
        v_and_b32 v156, 0xffff, v156
        v_lshl_or_b32 v37, v157, 16, v156
        v_and_b32 v158, 0xffff, v158
        v_lshl_or_b32 v38, v159, 16, v158
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v39, v161, 16, v160
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_3:
        s_mov_b32 exec_lo, s59
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v196, 3, v4
        v_add_u32 v194, v193, v3
        v_mul_lo_u32 v194, s11, v194
        v_add_u32 v195, v192, v196
        v_add_u32 v194, v195, v194
        v_lshlrev_b32 v194, 2, v194
        global_store_dwordx4 v194, v[130:133], s[4:5]
        global_store_dwordx4 v194, v[134:137], s[4:5] offset:16
        v_add_u32 v194, v193, v3
        v_add_u32 v194, 16, v194
        v_mul_lo_u32 v194, s11, v194
        v_add_u32 v195, v192, v196
        v_add_u32 v194, v195, v194
        v_lshlrev_b32 v194, 2, v194
        global_store_dwordx4 v194, v[138:141], s[4:5]
        global_store_dwordx4 v194, v[142:145], s[4:5] offset:16
        v_add_u32 v194, v193, v3
        v_add_u32 v194, 32, v194
        v_mul_lo_u32 v194, s11, v194
        v_add_u32 v195, v192, v196
        v_add_u32 v194, v195, v194
        v_lshlrev_b32 v194, 2, v194
        global_store_dwordx4 v194, v[146:149], s[4:5]
        global_store_dwordx4 v194, v[150:153], s[4:5] offset:16
        v_add_u32 v194, v193, v3
        v_add_u32 v194, 48, v194
        v_mul_lo_u32 v194, s11, v194
        v_add_u32 v195, v192, v196
        v_add_u32 v194, v195, v194
        v_lshlrev_b32 v194, 2, v194
        global_store_dwordx4 v194, v[154:157], s[4:5]
        global_store_dwordx4 v194, v[158:161], s[4:5] offset:16
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
