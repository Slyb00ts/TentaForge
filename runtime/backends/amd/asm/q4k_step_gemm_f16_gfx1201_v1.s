// =============================================================================
// File: q4k_step_gemm_f16_gfx1201_v1.s
// Description: gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18 and its note of 2026-12-19). A sub-block's scale enters the operand exactly (sc * q), one matrix chain a step is scaled once by d, and the minimum's term is a bfloat16 matrix product of the six-bit minimums with the token's exact sub-block sums split in three, scaled once by -dmin, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.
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
        s_mul_i32 s17, s16, 64
        s_lshl_b32 s19, s15, 6
        // A row group's steps sit together: a row is its group's base and its place inside.
        s_mul_i32 s23, s10, 144
        s_lshl_b32 s23, s23, s24
        s_lshl_b32 s26, 144, s24
        s_lshl_b32 s27, 1, s24
        s_add_i32 s27, s27, -1
        // one tile of sixteen tokens: steps * 256 columns * 16 tokens * 2 bytes
        s_lshl_b32 s20, s10, 13
        // the selectors that hand each lane its partner in the other half of the wave, and the upper half's lanes
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        s_mov_b32 s42, 0xffff0000
        // 8 waves: the slice (the wave over 4) in s36, the row wave in s35
        v_readfirstlane_b32 s36, v2
        s_and_b32 s35, s36, 3
        s_lshr_b32 s36, s36, 2
        v_mov_b32 v218, s35
        v_lshlrev_b32 v218, 4, v218
        v_add_u32 v218, s17, v218
        v_mov_b32 v219, s19
        v_mov_b32 v206, 0x3c003c00
        // local memory: this lane's eight words a token tile, and its own pairs' place among them
        v_lshlrev_b32 v214, 5, v1
        s_lshl_b32 s30, s35, 2
        v_add_u32 v215, s30, v214
        // this lane's row, read through the epilogue's pairing: its header, and its sixteen bytes of a chunk
        v_add_u32 v220, v218, v3
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v221, 4, v220
        v_lshlrev_b32 v221, 3, v221
        v_bfe_u32 v222, v220, 3, 1
        v_lshl_add_u32 v221, v222, 2, v221
        v_and_b32 v222, 3, v220
        v_add_nc_u32 v221, v221, v222
        v_bfe_u32 v222, v220, 2, 1
        v_mul_u32_u24 v222, s48, v222
        v_add_nc_u32 v220, v221, v222
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v221, 0xffffff80, v220
        v_bfe_u32 v222, v220, 4, 3
        v_lshl_add_u32 v221, v222, 3, v221
        v_bfe_u32 v222, v220, 3, 1
        v_lshl_add_u32 v221, v222, 2, v221
        v_and_b32 v222, 3, v220
        v_add_nc_u32 v221, v221, v222
        v_bfe_u32 v222, v220, 2, 1
        v_lshl_add_u32 v221, v222, 6, v221
        v_cmp_gt_u32 vcc_lo, 2304, v220
        v_cndmask_b32 v220, v220, v221, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v221, s24, v220
        v_mul_lo_u32 v209, s23, v221
        v_and_b32 v221, s27, v220
        v_mul_u32_u24 v221, 144, v221
        v_add_u32 v209, v209, v221
        v_lshlrev_b32 v221, 4, v4
        v_add_u32 v207, v209, v221
        // the row whose d and dmin this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v220, 3, v4
        v_add_u32 v220, v3, v220
        v_and_b32 v220, 15, v220
        v_add_u32 v220, v218, v220
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read1
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated1
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v221, 4, v220
        v_lshlrev_b32 v221, 3, v221
        v_bfe_u32 v222, v220, 3, 1
        v_lshl_add_u32 v221, v222, 2, v221
        v_and_b32 v222, 3, v220
        v_add_nc_u32 v221, v221, v222
        v_bfe_u32 v222, v220, 2, 1
        v_mul_u32_u24 v222, s48, v222
        v_add_nc_u32 v220, v221, v222
        s_branch .Lrow_read1
.Lrow_rotated1:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v221, 0xffffff80, v220
        v_bfe_u32 v222, v220, 4, 3
        v_lshl_add_u32 v221, v222, 3, v221
        v_bfe_u32 v222, v220, 3, 1
        v_lshl_add_u32 v221, v222, 2, v221
        v_and_b32 v222, 3, v220
        v_add_nc_u32 v221, v221, v222
        v_bfe_u32 v222, v220, 2, 1
        v_lshl_add_u32 v221, v222, 6, v221
        v_cmp_gt_u32 vcc_lo, 2304, v220
        s_wait_alu 0xfffd
        v_cndmask_b32 v220, v220, v221, vcc_lo
.Lrow_read1:
        v_lshrrev_b32 v221, s24, v220
        v_mul_lo_u32 v208, s23, v221
        v_and_b32 v221, s27, v220
        v_mul_u32_u24 v221, 144, v221
        v_add_u32 v208, v208, v221
        // The activation tile is lane-major; this lane reads the tile's contraction step 2j + h, its half
        // A or B: sixteen times its column lane, 512 times its half.
        v_lshlrev_b32 v222, 4, v3
        v_lshl_add_u32 v222, v4, 9, v222
        v_lshrrev_b32 v221, 4, v219
        v_add_u32 v220, 0, v221
        v_mul_lo_u32 v210, s20, v220
        v_add_u32 v210, v210, v222
        v_add_u32 v220, 1, v221
        v_mul_lo_u32 v211, s20, v220
        v_add_u32 v211, v211, v222
        v_add_u32 v220, 2, v221
        v_mul_lo_u32 v212, s20, v220
        v_add_u32 v212, v212, v222
        v_add_u32 v220, 3, v221
        v_mul_lo_u32 v213, s20, v220
        v_add_u32 v213, v213, v222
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
        v_mov_b32 v162, 0
        v_mov_b32 v163, 0
        v_mov_b32 v164, 0
        v_mov_b32 v165, 0
        v_mov_b32 v166, 0
        v_mov_b32 v167, 0
        s_mov_b32 s21, 0
        // **The contraction cut in two**: this wave's slice begins at its share of the steps; the shared sums take 16384 bytes of local memory and the second slice's totals 16384 more
        s_lshr_b32 s22, s10, 1
        s_wait_alu 0xfffe
        s_mul_i32 s37, s36, s22
        s_mul_i32 s38, s37, s26
        v_add_u32 v207, s38, v207
        v_add_u32 v208, s38, v208
        v_add_u32 v209, s38, v209
        s_lshl_b32 s39, s37, 13
        s_wait_alu 0xfffe
        v_add_u32 v210, s39, v210
        v_add_u32 v211, s39, v211
        v_add_u32 v212, s39, v212
        v_add_u32 v213, s39, v213
        // **Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the
        // step's headers with the step's first) while this one is spent, the next step's first with the last.
        global_load_dwordx4 v[8:11], v207, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v207, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v209, s[6:7]
        global_load_dword v28, v208, s[6:7]
        global_load_dwordx4 v[32:35], v210, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v211, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v212, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v213, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v210, s[8:9] offset:256
        global_load_dwordx4 v[52:55], v211, s[8:9] offset:256
        global_load_dwordx4 v[56:59], v212, s[8:9] offset:256
        global_load_dwordx4 v[60:63], v213, s[8:9] offset:256
.Lstep:
        global_load_dwordx4 v[64:67], v210, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v211, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v212, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v213, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v210, s[8:9] offset:1280
        global_load_dwordx4 v[84:87], v211, s[8:9] offset:1280
        global_load_dwordx4 v[88:91], v212, s[8:9] offset:1280
        global_load_dwordx4 v[92:95], v213, s[8:9] offset:1280
        s_wait_loadcnt 0x8
        // the partner row's d * 2^14 and -dmin in f32
        v_cvt_f32_f16 v204, v28
        v_mul_f32 v204, 0x46800000, v204
        v_lshrrev_b32 v220, 16, v28
        v_cvt_f32_f16 v205, v220
        v_xor_b32 v205, 0x80000000, v205
        // this lane's row's six-bit pairs: sc * 2^10 as two halves, m as bfloat16 pairs
        v_bfe_u32 v220, v25, 0, 6
        v_bfe_u32 v221, v26, 0, 6
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v176, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_mov_b32 v184, v221
        v_bfe_u32 v220, v25, 8, 6
        v_bfe_u32 v221, v26, 8, 6
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v177, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_perm_b32 v184, v221, v184, 0x07060302
        v_bfe_u32 v220, v25, 16, 6
        v_bfe_u32 v221, v26, 16, 6
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v178, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_mov_b32 v185, v221
        v_bfe_u32 v220, v25, 24, 6
        v_bfe_u32 v221, v26, 24, 6
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v179, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_perm_b32 v185, v221, v185, 0x07060302
        v_bfe_u32 v220, v27, 0, 4
        v_bfe_u32 v222, v25, 6, 2
        v_lshl_or_b32 v220, v222, 4, v220
        v_bfe_u32 v221, v27, 4, 4
        v_bfe_u32 v222, v26, 6, 2
        v_lshl_or_b32 v221, v222, 4, v221
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v180, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_mov_b32 v186, v221
        v_bfe_u32 v220, v27, 8, 4
        v_bfe_u32 v222, v25, 14, 2
        v_lshl_or_b32 v220, v222, 4, v220
        v_bfe_u32 v221, v27, 12, 4
        v_bfe_u32 v222, v26, 14, 2
        v_lshl_or_b32 v221, v222, 4, v221
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v181, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_perm_b32 v186, v221, v186, 0x07060302
        v_bfe_u32 v220, v27, 16, 4
        v_bfe_u32 v222, v25, 22, 2
        v_lshl_or_b32 v220, v222, 4, v220
        v_bfe_u32 v221, v27, 20, 4
        v_bfe_u32 v222, v26, 22, 2
        v_lshl_or_b32 v221, v222, 4, v221
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v182, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_mov_b32 v187, v221
        v_bfe_u32 v220, v27, 24, 4
        v_bfe_u32 v222, v25, 30, 2
        v_lshl_or_b32 v220, v222, 4, v220
        v_bfe_u32 v221, v27, 28, 4
        v_bfe_u32 v222, v26, 30, 2
        v_lshl_or_b32 v221, v222, 4, v221
        v_lshlrev_b32 v220, 10, v220
        v_cvt_f16_u16 v220, v220
        v_perm_b32 v183, v220, v220, 0x01000100
        v_cvt_f32_u32 v221, v221
        v_perm_b32 v187, v221, v187, 0x07060302
        // sub-block 0's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v8
        v_and_b32 v101, 0x0f0f0f0f, v9
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v176
        v_pk_mul_f16 v97, v97, v176
        v_pk_mul_f16 v98, v98, v176
        v_pk_mul_f16 v99, v99, v176
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[36:39], 0
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[40:43], 0
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[44:47], 0
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours0
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v32, v206, 0
        v_dot2_f32_f16 v196, v33, v206, v196
        v_dot2_f32_f16 v196, v34, v206, v196
        v_dot2_f32_f16 v196, v35, v206, v196
        v_dot2_f32_f16 v197, v36, v206, 0
        v_dot2_f32_f16 v197, v37, v206, v197
        v_dot2_f32_f16 v197, v38, v206, v197
        v_dot2_f32_f16 v197, v39, v206, v197
        v_dot2_f32_f16 v198, v40, v206, 0
        v_dot2_f32_f16 v198, v41, v206, v198
        v_dot2_f32_f16 v198, v42, v206, v198
        v_dot2_f32_f16 v198, v43, v206, v198
        v_dot2_f32_f16 v199, v44, v206, 0
        v_dot2_f32_f16 v199, v45, v206, v199
        v_dot2_f32_f16 v199, v46, v206, v199
        v_dot2_f32_f16 v199, v47, v206, v199
.Lnot_ours0:
        // sub-block 0's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v10
        v_and_b32 v101, 0x0f0f0f0f, v11
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v176
        v_pk_mul_f16 v97, v97, v176
        v_pk_mul_f16 v98, v98, v176
        v_pk_mul_f16 v99, v99, v176
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[60:63], v[128:135]
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours1
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v48, v206, v196
        v_dot2_f32_f16 v196, v49, v206, v196
        v_dot2_f32_f16 v196, v50, v206, v196
        v_dot2_f32_f16 v196, v51, v206, v196
        v_dot2_f32_f16 v197, v52, v206, v197
        v_dot2_f32_f16 v197, v53, v206, v197
        v_dot2_f32_f16 v197, v54, v206, v197
        v_dot2_f32_f16 v197, v55, v206, v197
        v_dot2_f32_f16 v198, v56, v206, v198
        v_dot2_f32_f16 v198, v57, v206, v198
        v_dot2_f32_f16 v198, v58, v206, v198
        v_dot2_f32_f16 v198, v59, v206, v198
        v_dot2_f32_f16 v199, v60, v206, v199
        v_dot2_f32_f16 v199, v61, v206, v199
        v_dot2_f32_f16 v199, v62, v206, v199
        v_dot2_f32_f16 v199, v63, v206, v199
        // token tile 0's sum of sub-block 0 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v188, v201, v203, s42
        v_cndmask_b32_e64 v189, v202, 0, s42
        // token tile 1's sum of sub-block 0 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v190, v201, v203, s42
        v_cndmask_b32_e64 v191, v202, 0, s42
        // token tile 2's sum of sub-block 0 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v192, v201, v203, s42
        v_cndmask_b32_e64 v193, v202, 0, s42
        // token tile 3's sum of sub-block 0 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v194, v201, v203, s42
        v_cndmask_b32_e64 v195, v202, 0, s42
.Lnot_ours1:
        global_load_dwordx4 v[32:35], v210, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v211, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v212, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v213, s[8:9] offset:2048
        global_load_dwordx4 v[48:51], v210, s[8:9] offset:2304
        global_load_dwordx4 v[52:55], v211, s[8:9] offset:2304
        global_load_dwordx4 v[56:59], v212, s[8:9] offset:2304
        global_load_dwordx4 v[60:63], v213, s[8:9] offset:2304
        s_wait_loadcnt 0x8
        // sub-block 1's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v8
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v9
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v177
        v_pk_mul_f16 v97, v97, v177
        v_pk_mul_f16 v98, v98, v177
        v_pk_mul_f16 v99, v99, v177
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[76:79], v[128:135]
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours2
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v64, v206, 0
        v_dot2_f32_f16 v196, v65, v206, v196
        v_dot2_f32_f16 v196, v66, v206, v196
        v_dot2_f32_f16 v196, v67, v206, v196
        v_dot2_f32_f16 v197, v68, v206, 0
        v_dot2_f32_f16 v197, v69, v206, v197
        v_dot2_f32_f16 v197, v70, v206, v197
        v_dot2_f32_f16 v197, v71, v206, v197
        v_dot2_f32_f16 v198, v72, v206, 0
        v_dot2_f32_f16 v198, v73, v206, v198
        v_dot2_f32_f16 v198, v74, v206, v198
        v_dot2_f32_f16 v198, v75, v206, v198
        v_dot2_f32_f16 v199, v76, v206, 0
        v_dot2_f32_f16 v199, v77, v206, v199
        v_dot2_f32_f16 v199, v78, v206, v199
        v_dot2_f32_f16 v199, v79, v206, v199
.Lnot_ours2:
        // sub-block 1's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v10
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v11
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v177
        v_pk_mul_f16 v97, v97, v177
        v_pk_mul_f16 v98, v98, v177
        v_pk_mul_f16 v99, v99, v177
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[92:95], v[128:135]
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours3
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v80, v206, v196
        v_dot2_f32_f16 v196, v81, v206, v196
        v_dot2_f32_f16 v196, v82, v206, v196
        v_dot2_f32_f16 v196, v83, v206, v196
        v_dot2_f32_f16 v197, v84, v206, v197
        v_dot2_f32_f16 v197, v85, v206, v197
        v_dot2_f32_f16 v197, v86, v206, v197
        v_dot2_f32_f16 v197, v87, v206, v197
        v_dot2_f32_f16 v198, v88, v206, v198
        v_dot2_f32_f16 v198, v89, v206, v198
        v_dot2_f32_f16 v198, v90, v206, v198
        v_dot2_f32_f16 v198, v91, v206, v198
        v_dot2_f32_f16 v199, v92, v206, v199
        v_dot2_f32_f16 v199, v93, v206, v199
        v_dot2_f32_f16 v199, v94, v206, v199
        v_dot2_f32_f16 v199, v95, v206, v199
        // token tile 0's sum of sub-block 1 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v188, v201, v188, 0x07060302
        v_perm_b32 v189, v202, v189, 0x07060302
        // token tile 1's sum of sub-block 1 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v190, v201, v190, 0x07060302
        v_perm_b32 v191, v202, v191, 0x07060302
        // token tile 2's sum of sub-block 1 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v192, v201, v192, 0x07060302
        v_perm_b32 v193, v202, v193, 0x07060302
        // token tile 3's sum of sub-block 1 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v194, v201, v194, 0x07060302
        v_perm_b32 v195, v202, v195, 0x07060302
.Lnot_ours3:
        global_load_dwordx4 v[64:67], v210, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v211, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v212, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v213, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v210, s[8:9] offset:3328
        global_load_dwordx4 v[84:87], v211, s[8:9] offset:3328
        global_load_dwordx4 v[88:91], v212, s[8:9] offset:3328
        global_load_dwordx4 v[92:95], v213, s[8:9] offset:3328
        s_wait_loadcnt 0x8
        // sub-block 2's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v12
        v_and_b32 v101, 0x0f0f0f0f, v13
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v178
        v_pk_mul_f16 v97, v97, v178
        v_pk_mul_f16 v98, v98, v178
        v_pk_mul_f16 v99, v99, v178
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[36:39], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[40:43], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[44:47], v[128:135]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours4
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v32, v206, 0
        v_dot2_f32_f16 v196, v33, v206, v196
        v_dot2_f32_f16 v196, v34, v206, v196
        v_dot2_f32_f16 v196, v35, v206, v196
        v_dot2_f32_f16 v197, v36, v206, 0
        v_dot2_f32_f16 v197, v37, v206, v197
        v_dot2_f32_f16 v197, v38, v206, v197
        v_dot2_f32_f16 v197, v39, v206, v197
        v_dot2_f32_f16 v198, v40, v206, 0
        v_dot2_f32_f16 v198, v41, v206, v198
        v_dot2_f32_f16 v198, v42, v206, v198
        v_dot2_f32_f16 v198, v43, v206, v198
        v_dot2_f32_f16 v199, v44, v206, 0
        v_dot2_f32_f16 v199, v45, v206, v199
        v_dot2_f32_f16 v199, v46, v206, v199
        v_dot2_f32_f16 v199, v47, v206, v199
.Lnot_ours4:
        // sub-block 2's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v14
        v_and_b32 v101, 0x0f0f0f0f, v15
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v178
        v_pk_mul_f16 v97, v97, v178
        v_pk_mul_f16 v98, v98, v178
        v_pk_mul_f16 v99, v99, v178
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[60:63], v[128:135]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours5
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v48, v206, v196
        v_dot2_f32_f16 v196, v49, v206, v196
        v_dot2_f32_f16 v196, v50, v206, v196
        v_dot2_f32_f16 v196, v51, v206, v196
        v_dot2_f32_f16 v197, v52, v206, v197
        v_dot2_f32_f16 v197, v53, v206, v197
        v_dot2_f32_f16 v197, v54, v206, v197
        v_dot2_f32_f16 v197, v55, v206, v197
        v_dot2_f32_f16 v198, v56, v206, v198
        v_dot2_f32_f16 v198, v57, v206, v198
        v_dot2_f32_f16 v198, v58, v206, v198
        v_dot2_f32_f16 v198, v59, v206, v198
        v_dot2_f32_f16 v199, v60, v206, v199
        v_dot2_f32_f16 v199, v61, v206, v199
        v_dot2_f32_f16 v199, v62, v206, v199
        v_dot2_f32_f16 v199, v63, v206, v199
        // token tile 0's sum of sub-block 2 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v188, v201, v203, s42
        v_cndmask_b32_e64 v189, v202, 0, s42
        // token tile 1's sum of sub-block 2 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v190, v201, v203, s42
        v_cndmask_b32_e64 v191, v202, 0, s42
        // token tile 2's sum of sub-block 2 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v192, v201, v203, s42
        v_cndmask_b32_e64 v193, v202, 0, s42
        // token tile 3's sum of sub-block 2 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v194, v201, v203, s42
        v_cndmask_b32_e64 v195, v202, 0, s42
.Lnot_ours5:
        global_load_dwordx4 v[16:19], v207, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v207, s[6:7] offset:112
        global_load_dwordx4 v[32:35], v210, s[8:9] offset:4096
        global_load_dwordx4 v[36:39], v211, s[8:9] offset:4096
        global_load_dwordx4 v[40:43], v212, s[8:9] offset:4096
        global_load_dwordx4 v[44:47], v213, s[8:9] offset:4096
        global_load_dwordx4 v[48:51], v210, s[8:9] offset:4352
        global_load_dwordx4 v[52:55], v211, s[8:9] offset:4352
        global_load_dwordx4 v[56:59], v212, s[8:9] offset:4352
        global_load_dwordx4 v[60:63], v213, s[8:9] offset:4352
        s_wait_loadcnt 0xa
        // sub-block 3's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v12
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v13
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v179
        v_pk_mul_f16 v97, v97, v179
        v_pk_mul_f16 v98, v98, v179
        v_pk_mul_f16 v99, v99, v179
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[76:79], v[128:135]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours6
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v64, v206, 0
        v_dot2_f32_f16 v196, v65, v206, v196
        v_dot2_f32_f16 v196, v66, v206, v196
        v_dot2_f32_f16 v196, v67, v206, v196
        v_dot2_f32_f16 v197, v68, v206, 0
        v_dot2_f32_f16 v197, v69, v206, v197
        v_dot2_f32_f16 v197, v70, v206, v197
        v_dot2_f32_f16 v197, v71, v206, v197
        v_dot2_f32_f16 v198, v72, v206, 0
        v_dot2_f32_f16 v198, v73, v206, v198
        v_dot2_f32_f16 v198, v74, v206, v198
        v_dot2_f32_f16 v198, v75, v206, v198
        v_dot2_f32_f16 v199, v76, v206, 0
        v_dot2_f32_f16 v199, v77, v206, v199
        v_dot2_f32_f16 v199, v78, v206, v199
        v_dot2_f32_f16 v199, v79, v206, v199
.Lnot_ours6:
        // sub-block 3's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v14
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v15
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v179
        v_pk_mul_f16 v97, v97, v179
        v_pk_mul_f16 v98, v98, v179
        v_pk_mul_f16 v99, v99, v179
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[92:95], v[128:135]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours7
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v80, v206, v196
        v_dot2_f32_f16 v196, v81, v206, v196
        v_dot2_f32_f16 v196, v82, v206, v196
        v_dot2_f32_f16 v196, v83, v206, v196
        v_dot2_f32_f16 v197, v84, v206, v197
        v_dot2_f32_f16 v197, v85, v206, v197
        v_dot2_f32_f16 v197, v86, v206, v197
        v_dot2_f32_f16 v197, v87, v206, v197
        v_dot2_f32_f16 v198, v88, v206, v198
        v_dot2_f32_f16 v198, v89, v206, v198
        v_dot2_f32_f16 v198, v90, v206, v198
        v_dot2_f32_f16 v198, v91, v206, v198
        v_dot2_f32_f16 v199, v92, v206, v199
        v_dot2_f32_f16 v199, v93, v206, v199
        v_dot2_f32_f16 v199, v94, v206, v199
        v_dot2_f32_f16 v199, v95, v206, v199
        // token tile 0's sum of sub-block 3 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v188, v201, v188, 0x07060302
        v_perm_b32 v189, v202, v189, 0x07060302
        // token tile 1's sum of sub-block 3 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v190, v201, v190, 0x07060302
        v_perm_b32 v191, v202, v191, 0x07060302
        // token tile 2's sum of sub-block 3 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v192, v201, v192, 0x07060302
        v_perm_b32 v193, v202, v193, 0x07060302
        // token tile 3's sum of sub-block 3 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v194, v201, v194, 0x07060302
        v_perm_b32 v195, v202, v195, 0x07060302
.Lnot_ours7:
        global_load_dwordx4 v[64:67], v210, s[8:9] offset:5120
        global_load_dwordx4 v[68:71], v211, s[8:9] offset:5120
        global_load_dwordx4 v[72:75], v212, s[8:9] offset:5120
        global_load_dwordx4 v[76:79], v213, s[8:9] offset:5120
        global_load_dwordx4 v[80:83], v210, s[8:9] offset:5376
        global_load_dwordx4 v[84:87], v211, s[8:9] offset:5376
        global_load_dwordx4 v[88:91], v212, s[8:9] offset:5376
        global_load_dwordx4 v[92:95], v213, s[8:9] offset:5376
        s_wait_loadcnt 0x8
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v16
        v_and_b32 v101, 0x0f0f0f0f, v17
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v180
        v_pk_mul_f16 v97, v97, v180
        v_pk_mul_f16 v98, v98, v180
        v_pk_mul_f16 v99, v99, v180
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[36:39], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[40:43], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[44:47], v[128:135]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours8
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v32, v206, 0
        v_dot2_f32_f16 v196, v33, v206, v196
        v_dot2_f32_f16 v196, v34, v206, v196
        v_dot2_f32_f16 v196, v35, v206, v196
        v_dot2_f32_f16 v197, v36, v206, 0
        v_dot2_f32_f16 v197, v37, v206, v197
        v_dot2_f32_f16 v197, v38, v206, v197
        v_dot2_f32_f16 v197, v39, v206, v197
        v_dot2_f32_f16 v198, v40, v206, 0
        v_dot2_f32_f16 v198, v41, v206, v198
        v_dot2_f32_f16 v198, v42, v206, v198
        v_dot2_f32_f16 v198, v43, v206, v198
        v_dot2_f32_f16 v199, v44, v206, 0
        v_dot2_f32_f16 v199, v45, v206, v199
        v_dot2_f32_f16 v199, v46, v206, v199
        v_dot2_f32_f16 v199, v47, v206, v199
.Lnot_ours8:
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v18
        v_and_b32 v101, 0x0f0f0f0f, v19
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v180
        v_pk_mul_f16 v97, v97, v180
        v_pk_mul_f16 v98, v98, v180
        v_pk_mul_f16 v99, v99, v180
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[60:63], v[128:135]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours9
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v48, v206, v196
        v_dot2_f32_f16 v196, v49, v206, v196
        v_dot2_f32_f16 v196, v50, v206, v196
        v_dot2_f32_f16 v196, v51, v206, v196
        v_dot2_f32_f16 v197, v52, v206, v197
        v_dot2_f32_f16 v197, v53, v206, v197
        v_dot2_f32_f16 v197, v54, v206, v197
        v_dot2_f32_f16 v197, v55, v206, v197
        v_dot2_f32_f16 v198, v56, v206, v198
        v_dot2_f32_f16 v198, v57, v206, v198
        v_dot2_f32_f16 v198, v58, v206, v198
        v_dot2_f32_f16 v198, v59, v206, v198
        v_dot2_f32_f16 v199, v60, v206, v199
        v_dot2_f32_f16 v199, v61, v206, v199
        v_dot2_f32_f16 v199, v62, v206, v199
        v_dot2_f32_f16 v199, v63, v206, v199
        // token tile 0's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v188, v201, v203, s42
        v_cndmask_b32_e64 v189, v202, 0, s42
        // token tile 1's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v190, v201, v203, s42
        v_cndmask_b32_e64 v191, v202, 0, s42
        // token tile 2's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v192, v201, v203, s42
        v_cndmask_b32_e64 v193, v202, 0, s42
        // token tile 3's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v194, v201, v203, s42
        v_cndmask_b32_e64 v195, v202, 0, s42
.Lnot_ours9:
        global_load_dwordx4 v[32:35], v210, s[8:9] offset:6144
        global_load_dwordx4 v[36:39], v211, s[8:9] offset:6144
        global_load_dwordx4 v[40:43], v212, s[8:9] offset:6144
        global_load_dwordx4 v[44:47], v213, s[8:9] offset:6144
        global_load_dwordx4 v[48:51], v210, s[8:9] offset:6400
        global_load_dwordx4 v[52:55], v211, s[8:9] offset:6400
        global_load_dwordx4 v[56:59], v212, s[8:9] offset:6400
        global_load_dwordx4 v[60:63], v213, s[8:9] offset:6400
        s_wait_loadcnt 0x8
        // sub-block 5's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v16
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v17
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v181
        v_pk_mul_f16 v97, v97, v181
        v_pk_mul_f16 v98, v98, v181
        v_pk_mul_f16 v99, v99, v181
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[76:79], v[128:135]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours10
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v64, v206, 0
        v_dot2_f32_f16 v196, v65, v206, v196
        v_dot2_f32_f16 v196, v66, v206, v196
        v_dot2_f32_f16 v196, v67, v206, v196
        v_dot2_f32_f16 v197, v68, v206, 0
        v_dot2_f32_f16 v197, v69, v206, v197
        v_dot2_f32_f16 v197, v70, v206, v197
        v_dot2_f32_f16 v197, v71, v206, v197
        v_dot2_f32_f16 v198, v72, v206, 0
        v_dot2_f32_f16 v198, v73, v206, v198
        v_dot2_f32_f16 v198, v74, v206, v198
        v_dot2_f32_f16 v198, v75, v206, v198
        v_dot2_f32_f16 v199, v76, v206, 0
        v_dot2_f32_f16 v199, v77, v206, v199
        v_dot2_f32_f16 v199, v78, v206, v199
        v_dot2_f32_f16 v199, v79, v206, v199
.Lnot_ours10:
        // sub-block 5's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v18
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v19
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v181
        v_pk_mul_f16 v97, v97, v181
        v_pk_mul_f16 v98, v98, v181
        v_pk_mul_f16 v99, v99, v181
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[92:95], v[128:135]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours11
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v80, v206, v196
        v_dot2_f32_f16 v196, v81, v206, v196
        v_dot2_f32_f16 v196, v82, v206, v196
        v_dot2_f32_f16 v196, v83, v206, v196
        v_dot2_f32_f16 v197, v84, v206, v197
        v_dot2_f32_f16 v197, v85, v206, v197
        v_dot2_f32_f16 v197, v86, v206, v197
        v_dot2_f32_f16 v197, v87, v206, v197
        v_dot2_f32_f16 v198, v88, v206, v198
        v_dot2_f32_f16 v198, v89, v206, v198
        v_dot2_f32_f16 v198, v90, v206, v198
        v_dot2_f32_f16 v198, v91, v206, v198
        v_dot2_f32_f16 v199, v92, v206, v199
        v_dot2_f32_f16 v199, v93, v206, v199
        v_dot2_f32_f16 v199, v94, v206, v199
        v_dot2_f32_f16 v199, v95, v206, v199
        // token tile 0's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v188, v201, v188, 0x07060302
        v_perm_b32 v189, v202, v189, 0x07060302
        // token tile 1's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v190, v201, v190, 0x07060302
        v_perm_b32 v191, v202, v191, 0x07060302
        // token tile 2's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v192, v201, v192, 0x07060302
        v_perm_b32 v193, v202, v193, 0x07060302
        // token tile 3's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v194, v201, v194, 0x07060302
        v_perm_b32 v195, v202, v195, 0x07060302
.Lnot_ours11:
        global_load_dwordx4 v[64:67], v210, s[8:9] offset:7168
        global_load_dwordx4 v[68:71], v211, s[8:9] offset:7168
        global_load_dwordx4 v[72:75], v212, s[8:9] offset:7168
        global_load_dwordx4 v[76:79], v213, s[8:9] offset:7168
        global_load_dwordx4 v[80:83], v210, s[8:9] offset:7424
        global_load_dwordx4 v[84:87], v211, s[8:9] offset:7424
        global_load_dwordx4 v[88:91], v212, s[8:9] offset:7424
        global_load_dwordx4 v[92:95], v213, s[8:9] offset:7424
        s_wait_loadcnt 0x8
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v20
        v_and_b32 v101, 0x0f0f0f0f, v21
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v182
        v_pk_mul_f16 v97, v97, v182
        v_pk_mul_f16 v98, v98, v182
        v_pk_mul_f16 v99, v99, v182
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[36:39], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[40:43], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[44:47], v[128:135]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours12
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v32, v206, 0
        v_dot2_f32_f16 v196, v33, v206, v196
        v_dot2_f32_f16 v196, v34, v206, v196
        v_dot2_f32_f16 v196, v35, v206, v196
        v_dot2_f32_f16 v197, v36, v206, 0
        v_dot2_f32_f16 v197, v37, v206, v197
        v_dot2_f32_f16 v197, v38, v206, v197
        v_dot2_f32_f16 v197, v39, v206, v197
        v_dot2_f32_f16 v198, v40, v206, 0
        v_dot2_f32_f16 v198, v41, v206, v198
        v_dot2_f32_f16 v198, v42, v206, v198
        v_dot2_f32_f16 v198, v43, v206, v198
        v_dot2_f32_f16 v199, v44, v206, 0
        v_dot2_f32_f16 v199, v45, v206, v199
        v_dot2_f32_f16 v199, v46, v206, v199
        v_dot2_f32_f16 v199, v47, v206, v199
.Lnot_ours12:
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v22
        v_and_b32 v101, 0x0f0f0f0f, v23
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v182
        v_pk_mul_f16 v97, v97, v182
        v_pk_mul_f16 v98, v98, v182
        v_pk_mul_f16 v99, v99, v182
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[60:63], v[128:135]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours13
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v48, v206, v196
        v_dot2_f32_f16 v196, v49, v206, v196
        v_dot2_f32_f16 v196, v50, v206, v196
        v_dot2_f32_f16 v196, v51, v206, v196
        v_dot2_f32_f16 v197, v52, v206, v197
        v_dot2_f32_f16 v197, v53, v206, v197
        v_dot2_f32_f16 v197, v54, v206, v197
        v_dot2_f32_f16 v197, v55, v206, v197
        v_dot2_f32_f16 v198, v56, v206, v198
        v_dot2_f32_f16 v198, v57, v206, v198
        v_dot2_f32_f16 v198, v58, v206, v198
        v_dot2_f32_f16 v198, v59, v206, v198
        v_dot2_f32_f16 v199, v60, v206, v199
        v_dot2_f32_f16 v199, v61, v206, v199
        v_dot2_f32_f16 v199, v62, v206, v199
        v_dot2_f32_f16 v199, v63, v206, v199
        // token tile 0's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v188, v201, v203, s42
        v_cndmask_b32_e64 v189, v202, 0, s42
        // token tile 1's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v190, v201, v203, s42
        v_cndmask_b32_e64 v191, v202, 0, s42
        // token tile 2's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v192, v201, v203, s42
        v_cndmask_b32_e64 v193, v202, 0, s42
        // token tile 3's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v194, v201, v203, s42
        v_cndmask_b32_e64 v195, v202, 0, s42
.Lnot_ours13:
        v_add_u32 v210, 8192, v210
        v_add_u32 v211, 8192, v211
        v_add_u32 v212, 8192, v212
        v_add_u32 v213, 8192, v213
        v_add_u32 v207, s26, v207
        v_add_u32 v208, s26, v208
        v_add_u32 v209, s26, v209
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc0 .Llast
        global_load_dwordx4 v[8:11], v207, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v207, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v209, s[6:7]
        global_load_dword v28, v208, s[6:7]
        global_load_dwordx4 v[32:35], v210, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v211, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v212, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v213, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v210, s[8:9] offset:256
        global_load_dwordx4 v[52:55], v211, s[8:9] offset:256
        global_load_dwordx4 v[56:59], v212, s[8:9] offset:256
        global_load_dwordx4 v[60:63], v213, s[8:9] offset:256
        s_wait_loadcnt 0xc
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v20
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v21
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v183
        v_pk_mul_f16 v97, v97, v183
        v_pk_mul_f16 v98, v98, v183
        v_pk_mul_f16 v99, v99, v183
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[76:79], v[128:135]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours14
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v64, v206, 0
        v_dot2_f32_f16 v196, v65, v206, v196
        v_dot2_f32_f16 v196, v66, v206, v196
        v_dot2_f32_f16 v196, v67, v206, v196
        v_dot2_f32_f16 v197, v68, v206, 0
        v_dot2_f32_f16 v197, v69, v206, v197
        v_dot2_f32_f16 v197, v70, v206, v197
        v_dot2_f32_f16 v197, v71, v206, v197
        v_dot2_f32_f16 v198, v72, v206, 0
        v_dot2_f32_f16 v198, v73, v206, v198
        v_dot2_f32_f16 v198, v74, v206, v198
        v_dot2_f32_f16 v198, v75, v206, v198
        v_dot2_f32_f16 v199, v76, v206, 0
        v_dot2_f32_f16 v199, v77, v206, v199
        v_dot2_f32_f16 v199, v78, v206, v199
        v_dot2_f32_f16 v199, v79, v206, v199
.Lnot_ours14:
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v22
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v23
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v183
        v_pk_mul_f16 v97, v97, v183
        v_pk_mul_f16 v98, v98, v183
        v_pk_mul_f16 v99, v99, v183
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[92:95], v[128:135]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours15
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v80, v206, v196
        v_dot2_f32_f16 v196, v81, v206, v196
        v_dot2_f32_f16 v196, v82, v206, v196
        v_dot2_f32_f16 v196, v83, v206, v196
        v_dot2_f32_f16 v197, v84, v206, v197
        v_dot2_f32_f16 v197, v85, v206, v197
        v_dot2_f32_f16 v197, v86, v206, v197
        v_dot2_f32_f16 v197, v87, v206, v197
        v_dot2_f32_f16 v198, v88, v206, v198
        v_dot2_f32_f16 v198, v89, v206, v198
        v_dot2_f32_f16 v198, v90, v206, v198
        v_dot2_f32_f16 v198, v91, v206, v198
        v_dot2_f32_f16 v199, v92, v206, v199
        v_dot2_f32_f16 v199, v93, v206, v199
        v_dot2_f32_f16 v199, v94, v206, v199
        v_dot2_f32_f16 v199, v95, v206, v199
        // token tile 0's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v188, v201, v188, 0x07060302
        v_perm_b32 v189, v202, v189, 0x07060302
        // token tile 1's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v190, v201, v190, 0x07060302
        v_perm_b32 v191, v202, v191, 0x07060302
        // token tile 2's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v192, v201, v192, 0x07060302
        v_perm_b32 v193, v202, v193, 0x07060302
        // token tile 3's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v194, v201, v194, 0x07060302
        v_perm_b32 v195, v202, v195, 0x07060302
.Lnot_ours15:
        // the slice's sums parts: this wave's pairs out, the barrier, the whole step's in
        s_and_b32 s28, s21, 1
        s_lshl_b32 s29, s36, 1
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, 4096
        s_wait_alu 0xfffe
        v_add_u32 v217, s29, v215
        v_add_u32 v216, s29, v214
        ds_store_b32 v217, v188 offset:0
        ds_store_b32 v217, v189 offset:16
        ds_store_b32 v217, v190 offset:1024
        ds_store_b32 v217, v191 offset:1040
        ds_store_b32 v217, v192 offset:2048
        ds_store_b32 v217, v193 offset:2064
        ds_store_b32 v217, v194 offset:3072
        ds_store_b32 v217, v195 offset:3088
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[64:67], v216 offset:0
        ds_load_b128 v[68:71], v216 offset:16
        ds_load_b128 v[72:75], v216 offset:1024
        ds_load_b128 v[76:79], v216 offset:1040
        ds_load_b128 v[80:83], v216 offset:2048
        ds_load_b128 v[84:87], v216 offset:2064
        ds_load_b128 v[88:91], v216 offset:3072
        ds_load_b128 v[92:95], v216 offset:3088
        s_wait_dscnt 0x0
        // the step's end: the minimum's product, then d * acc and -dmin * minimum
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[64:67], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[68:71], v[168:175]
        v_fmac_f32_dpp v136, v204, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v204, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v204, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v204, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v204, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v204, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v204, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v204, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[72:75], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[76:79], v[168:175]
        v_fmac_f32_dpp v144, v204, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v204, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v204, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v204, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v204, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v204, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v204, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v204, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[80:83], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[84:87], v[168:175]
        v_fmac_f32_dpp v152, v204, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v204, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v204, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v204, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v204, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v204, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v204, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v204, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[88:91], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[92:95], v[168:175]
        v_fmac_f32_dpp v160, v204, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v204, v129 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v204, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v204, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v204, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v204, v133 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v204, v134 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v204, v135 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        s_branch .Lstep
.Llast:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v20
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v21
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v183
        v_pk_mul_f16 v97, v97, v183
        v_pk_mul_f16 v98, v98, v183
        v_pk_mul_f16 v99, v99, v183
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[76:79], v[128:135]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours16
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v64, v206, 0
        v_dot2_f32_f16 v196, v65, v206, v196
        v_dot2_f32_f16 v196, v66, v206, v196
        v_dot2_f32_f16 v196, v67, v206, v196
        v_dot2_f32_f16 v197, v68, v206, 0
        v_dot2_f32_f16 v197, v69, v206, v197
        v_dot2_f32_f16 v197, v70, v206, v197
        v_dot2_f32_f16 v197, v71, v206, v197
        v_dot2_f32_f16 v198, v72, v206, 0
        v_dot2_f32_f16 v198, v73, v206, v198
        v_dot2_f32_f16 v198, v74, v206, v198
        v_dot2_f32_f16 v198, v75, v206, v198
        v_dot2_f32_f16 v199, v76, v206, 0
        v_dot2_f32_f16 v199, v77, v206, v199
        v_dot2_f32_f16 v199, v78, v206, v199
        v_dot2_f32_f16 v199, v79, v206, v199
.Lnot_ours16:
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v22
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v23
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v183
        v_pk_mul_f16 v97, v97, v183
        v_pk_mul_f16 v98, v98, v183
        v_pk_mul_f16 v99, v99, v183
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[96:99], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[96:99], v[92:95], v[128:135]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours17
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v196, v80, v206, v196
        v_dot2_f32_f16 v196, v81, v206, v196
        v_dot2_f32_f16 v196, v82, v206, v196
        v_dot2_f32_f16 v196, v83, v206, v196
        v_dot2_f32_f16 v197, v84, v206, v197
        v_dot2_f32_f16 v197, v85, v206, v197
        v_dot2_f32_f16 v197, v86, v206, v197
        v_dot2_f32_f16 v197, v87, v206, v197
        v_dot2_f32_f16 v198, v88, v206, v198
        v_dot2_f32_f16 v198, v89, v206, v198
        v_dot2_f32_f16 v198, v90, v206, v198
        v_dot2_f32_f16 v198, v91, v206, v198
        v_dot2_f32_f16 v199, v92, v206, v199
        v_dot2_f32_f16 v199, v93, v206, v199
        v_dot2_f32_f16 v199, v94, v206, v199
        v_dot2_f32_f16 v199, v95, v206, v199
        // token tile 0's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v196, s40, s41
        v_add_f32 v196, v196, v200
        v_and_b32 v201, 0xffff0000, v196
        v_sub_f32 v202, v196, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v188, v201, v188, 0x07060302
        v_perm_b32 v189, v202, v189, 0x07060302
        // token tile 1's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v197, s40, s41
        v_add_f32 v197, v197, v200
        v_and_b32 v201, 0xffff0000, v197
        v_sub_f32 v202, v197, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v190, v201, v190, 0x07060302
        v_perm_b32 v191, v202, v191, 0x07060302
        // token tile 2's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v198, s40, s41
        v_add_f32 v198, v198, v200
        v_and_b32 v201, 0xffff0000, v198
        v_sub_f32 v202, v198, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v192, v201, v192, 0x07060302
        v_perm_b32 v193, v202, v193, 0x07060302
        // token tile 3's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v200, v199, s40, s41
        v_add_f32 v199, v199, v200
        v_and_b32 v201, 0xffff0000, v199
        v_sub_f32 v202, v199, v201
        v_and_b32 v203, 0xffff0000, v202
        v_sub_f32 v202, v202, v203
        v_cndmask_b32_e64 v201, v201, v203, s42
        v_cndmask_b32_e64 v202, v202, 0, s42
        v_perm_b32 v194, v201, v194, 0x07060302
        v_perm_b32 v195, v202, v195, 0x07060302
.Lnot_ours17:
        // the slice's sums parts: this wave's pairs out, the barrier, the whole step's in
        s_and_b32 s28, s21, 1
        s_lshl_b32 s29, s36, 1
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, 4096
        s_wait_alu 0xfffe
        v_add_u32 v217, s29, v215
        v_add_u32 v216, s29, v214
        ds_store_b32 v217, v188 offset:0
        ds_store_b32 v217, v189 offset:16
        ds_store_b32 v217, v190 offset:1024
        ds_store_b32 v217, v191 offset:1040
        ds_store_b32 v217, v192 offset:2048
        ds_store_b32 v217, v193 offset:2064
        ds_store_b32 v217, v194 offset:3072
        ds_store_b32 v217, v195 offset:3088
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[64:67], v216 offset:0
        ds_load_b128 v[68:71], v216 offset:16
        ds_load_b128 v[72:75], v216 offset:1024
        ds_load_b128 v[76:79], v216 offset:1040
        ds_load_b128 v[80:83], v216 offset:2048
        ds_load_b128 v[84:87], v216 offset:2064
        ds_load_b128 v[88:91], v216 offset:3072
        ds_load_b128 v[92:95], v216 offset:3088
        s_wait_dscnt 0x0
        // the step's end: the minimum's product, then d * acc and -dmin * minimum
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[64:67], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[68:71], v[168:175]
        v_fmac_f32_dpp v136, v204, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v204, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v204, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v204, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v204, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v204, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v204, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v204, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v136, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v137, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v138, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v139, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v140, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v141, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v142, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v143, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[72:75], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[76:79], v[168:175]
        v_fmac_f32_dpp v144, v204, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v204, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v204, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v204, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v204, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v204, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v204, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v204, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v144, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v145, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v146, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v147, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v148, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v149, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v150, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v151, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[80:83], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[84:87], v[168:175]
        v_fmac_f32_dpp v152, v204, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v204, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v204, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v204, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v204, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v204, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v204, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v204, v127 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v152, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v153, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v154, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v155, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v156, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v157, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v158, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v159, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[88:91], 0
        v_wmma_f32_16x16x16_bf16 v[168:175], v[184:187], v[92:95], v[168:175]
        v_fmac_f32_dpp v160, v204, v128 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v204, v129 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v204, v130 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v204, v131 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v204, v132 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v204, v133 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v204, v134 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v204, v135 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v160, v205, v168 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v161, v205, v169 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v162, v205, v170 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v163, v205, v171 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v164, v205, v172 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v165, v205, v173 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v166, v205, v174 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v167, v205, v175 row_share:7 row_mask:0xf bank_mask:0xf
        // the second slice's totals to local memory, then the first slice's sum of the two: first + second
        v_and_b32 v220, 127, v0
        v_mul_u32_u24 v220, 128, v220
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lfirst_slice
        ds_store_b128 v220, v[136:139] offset:16384
        ds_store_b128 v220, v[140:143] offset:16400
        ds_store_b128 v220, v[144:147] offset:16416
        ds_store_b128 v220, v[148:151] offset:16432
        ds_store_b128 v220, v[152:155] offset:16448
        ds_store_b128 v220, v[156:159] offset:16464
        ds_store_b128 v220, v[160:163] offset:16480
        ds_store_b128 v220, v[164:167] offset:16496
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfirst_slice:
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[8:11], v220 offset:16384
        ds_load_b128 v[12:15], v220 offset:16400
        ds_load_b128 v[16:19], v220 offset:16416
        ds_load_b128 v[20:23], v220 offset:16432
        ds_load_b128 v[24:27], v220 offset:16448
        ds_load_b128 v[28:31], v220 offset:16464
        ds_load_b128 v[32:35], v220 offset:16480
        ds_load_b128 v[36:39], v220 offset:16496
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v136, v136, v8
        v_add_f32 v137, v137, v9
        v_add_f32 v138, v138, v10
        v_add_f32 v139, v139, v11
        v_add_f32 v140, v140, v12
        v_add_f32 v141, v141, v13
        v_add_f32 v142, v142, v14
        v_add_f32 v143, v143, v15
        v_add_f32 v144, v144, v16
        v_add_f32 v145, v145, v17
        v_add_f32 v146, v146, v18
        v_add_f32 v147, v147, v19
        v_add_f32 v148, v148, v20
        v_add_f32 v149, v149, v21
        v_add_f32 v150, v150, v22
        v_add_f32 v151, v151, v23
        v_add_f32 v152, v152, v24
        v_add_f32 v153, v153, v25
        v_add_f32 v154, v154, v26
        v_add_f32 v155, v155, v27
        v_add_f32 v156, v156, v28
        v_add_f32 v157, v157, v29
        v_add_f32 v158, v158, v30
        v_add_f32 v159, v159, v31
        v_add_f32 v160, v160, v32
        v_add_f32 v161, v161, v33
        v_add_f32 v162, v162, v34
        v_add_f32 v163, v163, v35
        v_add_f32 v164, v164, v36
        v_add_f32 v165, v165, v37
        v_add_f32 v166, v166, v38
        v_add_f32 v167, v167, v39
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v219, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v218
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v136
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v136, v136, v11
        v_mul_f32 v136, v136, v140
        v_cvt_f16_f32 v136, v136
        v_mul_f32 v11, 0xbfb8aa3b, v137
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v137, v137, v11
        v_mul_f32 v137, v137, v141
        v_cvt_f16_f32 v137, v137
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
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v12, v138, 16, v136
        v_and_b32 v137, 0xffff, v137
        v_lshl_or_b32 v13, v139, 16, v137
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
        v_add_nc_u32 v8, v219, v3
        v_add_nc_u32 v8, 16, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v218
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v144
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v144, v144, v11
        v_mul_f32 v144, v144, v148
        v_cvt_f16_f32 v144, v144
        v_mul_f32 v11, 0xbfb8aa3b, v145
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v145, v145, v11
        v_mul_f32 v145, v145, v149
        v_cvt_f16_f32 v145, v145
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
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v12, v146, 16, v144
        v_and_b32 v145, 0xffff, v145
        v_lshl_or_b32 v13, v147, 16, v145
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
        v_add_nc_u32 v8, v219, v3
        v_add_nc_u32 v8, 32, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v218
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v152
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v152, v152, v11
        v_mul_f32 v152, v152, v156
        v_cvt_f16_f32 v152, v152
        v_mul_f32 v11, 0xbfb8aa3b, v153
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v153, v153, v11
        v_mul_f32 v153, v153, v157
        v_cvt_f16_f32 v153, v153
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
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v12, v154, 16, v152
        v_and_b32 v153, 0xffff, v153
        v_lshl_or_b32 v13, v155, 16, v153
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
        v_add_nc_u32 v8, v219, v3
        v_add_nc_u32 v8, 48, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v218
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v160
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v160, v160, v11
        v_mul_f32 v160, v160, v164
        v_cvt_f16_f32 v160, v160
        v_mul_f32 v11, 0xbfb8aa3b, v161
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v161, v161, v11
        v_mul_f32 v161, v161, v165
        v_cvt_f16_f32 v161, v161
        v_mul_f32 v11, 0xbfb8aa3b, v162
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v162, v162, v11
        v_mul_f32 v162, v162, v166
        v_cvt_f16_f32 v162, v162
        v_mul_f32 v11, 0xbfb8aa3b, v163
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v163, v163, v11
        v_mul_f32 v163, v163, v167
        v_cvt_f16_f32 v163, v163
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v12, v162, 16, v160
        v_and_b32 v161, 0xffff, v161
        v_lshl_or_b32 v13, v163, 16, v161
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
        v_add_nc_u32 v13, 0, v218
        v_add_nc_u32 v8, v219, v3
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
        v_mul_f32 v28, v136, v20
        v_fma_f32 v28, -v140, v24, v28
        v_mul_f32 v32, v140, v20
        v_fma_f32 v32, v136, v24, v32
        v_mul_f32 v29, v137, v21
        v_fma_f32 v29, -v141, v25, v29
        v_mul_f32 v33, v141, v21
        v_fma_f32 v33, v137, v25, v33
        v_mul_f32 v30, v138, v22
        v_fma_f32 v30, -v142, v26, v30
        v_mul_f32 v34, v142, v22
        v_fma_f32 v34, v138, v26, v34
        v_mul_f32 v31, v139, v23
        v_fma_f32 v31, -v143, v27, v31
        v_mul_f32 v35, v143, v23
        v_fma_f32 v35, v139, v27, v35
        v_mov_b32 v136, v28
        v_mov_b32 v140, v32
        v_mov_b32 v137, v29
        v_mov_b32 v141, v33
        v_mov_b32 v138, v30
        v_mov_b32 v142, v34
        v_mov_b32 v139, v31
        v_mov_b32 v143, v35
.Lepilogue_still0_0:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_0
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[136:139], s[46:47]
        global_store_dwordx4 v9, v[140:143], s[46:47] offset:256
.Lepilogue_keys0_0:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_0
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v36, v137, 16, v136
        v_and_b32 v138, 0xffff, v138
        v_lshl_or_b32 v37, v139, 16, v138
        v_and_b32 v140, 0xffff, v140
        v_lshl_or_b32 v38, v141, 16, v140
        v_and_b32 v142, 0xffff, v142
        v_lshl_or_b32 v39, v143, 16, v142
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
        v_cvt_f16_f32 v136, v136
        v_cvt_f16_f32 v137, v137
        v_cvt_f16_f32 v138, v138
        v_cvt_f16_f32 v139, v139
        v_cvt_f16_f32 v140, v140
        v_cvt_f16_f32 v141, v141
        v_cvt_f16_f32 v142, v142
        v_cvt_f16_f32 v143, v143
        v_and_b32 v136, 0xffff, v136
        v_lshl_or_b32 v36, v137, 16, v136
        v_and_b32 v138, 0xffff, v138
        v_lshl_or_b32 v37, v139, 16, v138
        v_and_b32 v140, 0xffff, v140
        v_lshl_or_b32 v38, v141, 16, v140
        v_and_b32 v142, 0xffff, v142
        v_lshl_or_b32 v39, v143, 16, v142
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_0:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v219, v3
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
        v_mul_f32 v28, v144, v20
        v_fma_f32 v28, -v148, v24, v28
        v_mul_f32 v32, v148, v20
        v_fma_f32 v32, v144, v24, v32
        v_mul_f32 v29, v145, v21
        v_fma_f32 v29, -v149, v25, v29
        v_mul_f32 v33, v149, v21
        v_fma_f32 v33, v145, v25, v33
        v_mul_f32 v30, v146, v22
        v_fma_f32 v30, -v150, v26, v30
        v_mul_f32 v34, v150, v22
        v_fma_f32 v34, v146, v26, v34
        v_mul_f32 v31, v147, v23
        v_fma_f32 v31, -v151, v27, v31
        v_mul_f32 v35, v151, v23
        v_fma_f32 v35, v147, v27, v35
        v_mov_b32 v144, v28
        v_mov_b32 v148, v32
        v_mov_b32 v145, v29
        v_mov_b32 v149, v33
        v_mov_b32 v146, v30
        v_mov_b32 v150, v34
        v_mov_b32 v147, v31
        v_mov_b32 v151, v35
.Lepilogue_still0_1:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_1
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[144:147], s[46:47]
        global_store_dwordx4 v9, v[148:151], s[46:47] offset:256
.Lepilogue_keys0_1:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_1
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v144, v144
        v_cvt_f16_f32 v145, v145
        v_cvt_f16_f32 v146, v146
        v_cvt_f16_f32 v147, v147
        v_cvt_f16_f32 v148, v148
        v_cvt_f16_f32 v149, v149
        v_cvt_f16_f32 v150, v150
        v_cvt_f16_f32 v151, v151
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v36, v145, 16, v144
        v_and_b32 v146, 0xffff, v146
        v_lshl_or_b32 v37, v147, 16, v146
        v_and_b32 v148, 0xffff, v148
        v_lshl_or_b32 v38, v149, 16, v148
        v_and_b32 v150, 0xffff, v150
        v_lshl_or_b32 v39, v151, 16, v150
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
        v_cvt_f16_f32 v144, v144
        v_cvt_f16_f32 v145, v145
        v_cvt_f16_f32 v146, v146
        v_cvt_f16_f32 v147, v147
        v_cvt_f16_f32 v148, v148
        v_cvt_f16_f32 v149, v149
        v_cvt_f16_f32 v150, v150
        v_cvt_f16_f32 v151, v151
        v_and_b32 v144, 0xffff, v144
        v_lshl_or_b32 v36, v145, 16, v144
        v_and_b32 v146, 0xffff, v146
        v_lshl_or_b32 v37, v147, 16, v146
        v_and_b32 v148, 0xffff, v148
        v_lshl_or_b32 v38, v149, 16, v148
        v_and_b32 v150, 0xffff, v150
        v_lshl_or_b32 v39, v151, 16, v150
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_1:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v219, v3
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
        v_mul_f32 v28, v152, v20
        v_fma_f32 v28, -v156, v24, v28
        v_mul_f32 v32, v156, v20
        v_fma_f32 v32, v152, v24, v32
        v_mul_f32 v29, v153, v21
        v_fma_f32 v29, -v157, v25, v29
        v_mul_f32 v33, v157, v21
        v_fma_f32 v33, v153, v25, v33
        v_mul_f32 v30, v154, v22
        v_fma_f32 v30, -v158, v26, v30
        v_mul_f32 v34, v158, v22
        v_fma_f32 v34, v154, v26, v34
        v_mul_f32 v31, v155, v23
        v_fma_f32 v31, -v159, v27, v31
        v_mul_f32 v35, v159, v23
        v_fma_f32 v35, v155, v27, v35
        v_mov_b32 v152, v28
        v_mov_b32 v156, v32
        v_mov_b32 v153, v29
        v_mov_b32 v157, v33
        v_mov_b32 v154, v30
        v_mov_b32 v158, v34
        v_mov_b32 v155, v31
        v_mov_b32 v159, v35
.Lepilogue_still0_2:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_2
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[152:155], s[46:47]
        global_store_dwordx4 v9, v[156:159], s[46:47] offset:256
.Lepilogue_keys0_2:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_2
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v152, v152
        v_cvt_f16_f32 v153, v153
        v_cvt_f16_f32 v154, v154
        v_cvt_f16_f32 v155, v155
        v_cvt_f16_f32 v156, v156
        v_cvt_f16_f32 v157, v157
        v_cvt_f16_f32 v158, v158
        v_cvt_f16_f32 v159, v159
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v36, v153, 16, v152
        v_and_b32 v154, 0xffff, v154
        v_lshl_or_b32 v37, v155, 16, v154
        v_and_b32 v156, 0xffff, v156
        v_lshl_or_b32 v38, v157, 16, v156
        v_and_b32 v158, 0xffff, v158
        v_lshl_or_b32 v39, v159, 16, v158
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
        v_cvt_f16_f32 v152, v152
        v_cvt_f16_f32 v153, v153
        v_cvt_f16_f32 v154, v154
        v_cvt_f16_f32 v155, v155
        v_cvt_f16_f32 v156, v156
        v_cvt_f16_f32 v157, v157
        v_cvt_f16_f32 v158, v158
        v_cvt_f16_f32 v159, v159
        v_and_b32 v152, 0xffff, v152
        v_lshl_or_b32 v36, v153, 16, v152
        v_and_b32 v154, 0xffff, v154
        v_lshl_or_b32 v37, v155, 16, v154
        v_and_b32 v156, 0xffff, v156
        v_lshl_or_b32 v38, v157, 16, v156
        v_and_b32 v158, 0xffff, v158
        v_lshl_or_b32 v39, v159, 16, v158
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_2:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v219, v3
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
        v_mul_f32 v28, v160, v20
        v_fma_f32 v28, -v164, v24, v28
        v_mul_f32 v32, v164, v20
        v_fma_f32 v32, v160, v24, v32
        v_mul_f32 v29, v161, v21
        v_fma_f32 v29, -v165, v25, v29
        v_mul_f32 v33, v165, v21
        v_fma_f32 v33, v161, v25, v33
        v_mul_f32 v30, v162, v22
        v_fma_f32 v30, -v166, v26, v30
        v_mul_f32 v34, v166, v22
        v_fma_f32 v34, v162, v26, v34
        v_mul_f32 v31, v163, v23
        v_fma_f32 v31, -v167, v27, v31
        v_mul_f32 v35, v167, v23
        v_fma_f32 v35, v163, v27, v35
        v_mov_b32 v160, v28
        v_mov_b32 v164, v32
        v_mov_b32 v161, v29
        v_mov_b32 v165, v33
        v_mov_b32 v162, v30
        v_mov_b32 v166, v34
        v_mov_b32 v163, v31
        v_mov_b32 v167, v35
.Lepilogue_still0_3:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_3
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[160:163], s[46:47]
        global_store_dwordx4 v9, v[164:167], s[46:47] offset:256
.Lepilogue_keys0_3:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_3
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v160, v160
        v_cvt_f16_f32 v161, v161
        v_cvt_f16_f32 v162, v162
        v_cvt_f16_f32 v163, v163
        v_cvt_f16_f32 v164, v164
        v_cvt_f16_f32 v165, v165
        v_cvt_f16_f32 v166, v166
        v_cvt_f16_f32 v167, v167
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v36, v161, 16, v160
        v_and_b32 v162, 0xffff, v162
        v_lshl_or_b32 v37, v163, 16, v162
        v_and_b32 v164, 0xffff, v164
        v_lshl_or_b32 v38, v165, 16, v164
        v_and_b32 v166, 0xffff, v166
        v_lshl_or_b32 v39, v167, 16, v166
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
        v_cvt_f16_f32 v160, v160
        v_cvt_f16_f32 v161, v161
        v_cvt_f16_f32 v162, v162
        v_cvt_f16_f32 v163, v163
        v_cvt_f16_f32 v164, v164
        v_cvt_f16_f32 v165, v165
        v_cvt_f16_f32 v166, v166
        v_cvt_f16_f32 v167, v167
        v_and_b32 v160, 0xffff, v160
        v_lshl_or_b32 v36, v161, 16, v160
        v_and_b32 v162, 0xffff, v162
        v_lshl_or_b32 v37, v163, 16, v162
        v_and_b32 v164, 0xffff, v164
        v_lshl_or_b32 v38, v165, 16, v164
        v_and_b32 v166, 0xffff, v166
        v_lshl_or_b32 v39, v167, 16, v166
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_3:
        s_mov_b32 exec_lo, s59
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v222, 3, v4
        v_add_u32 v220, v219, v3
        v_mul_lo_u32 v220, s11, v220
        v_add_u32 v221, v218, v222
        v_add_u32 v220, v221, v220
        v_lshlrev_b32 v220, 2, v220
        global_store_dwordx4 v220, v[136:139], s[4:5]
        global_store_dwordx4 v220, v[140:143], s[4:5] offset:16
        v_add_u32 v220, v219, v3
        v_add_u32 v220, 16, v220
        v_mul_lo_u32 v220, s11, v220
        v_add_u32 v221, v218, v222
        v_add_u32 v220, v221, v220
        v_lshlrev_b32 v220, 2, v220
        global_store_dwordx4 v220, v[144:147], s[4:5]
        global_store_dwordx4 v220, v[148:151], s[4:5] offset:16
        v_add_u32 v220, v219, v3
        v_add_u32 v220, 32, v220
        v_mul_lo_u32 v220, s11, v220
        v_add_u32 v221, v218, v222
        v_add_u32 v220, v221, v220
        v_lshlrev_b32 v220, 2, v220
        global_store_dwordx4 v220, v[152:155], s[4:5]
        global_store_dwordx4 v220, v[156:159], s[4:5] offset:16
        v_add_u32 v220, v219, v3
        v_add_u32 v220, 48, v220
        v_mul_lo_u32 v220, s11, v220
        v_add_u32 v221, v218, v222
        v_add_u32 v220, v221, v220
        v_lshlrev_b32 v220, 2, v220
        global_store_dwordx4 v220, v[160:163], s[4:5]
        global_store_dwordx4 v220, v[164:167], s[4:5] offset:16
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
