// =============================================================================
// File: q4k_step_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18 and its note of 2026-12-19). A sub-block's scale enters the operand exactly (sc * q), one matrix chain a step is scaled once by d, and the minimum's term is a bfloat16 matrix product of the six-bit minimums with the token's exact sub-block sums split in three, scaled once by -dmin, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.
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
        s_mul_i32 s17, s16, 64
        s_lshl_b32 s19, s15, 5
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
        v_mov_b32 v178, s35
        v_lshlrev_b32 v178, 4, v178
        v_add_u32 v178, s17, v178
        v_mov_b32 v179, s19
        v_mov_b32 v168, 0x3c003c00
        // local memory: this lane's eight words a token tile, and its own pairs' place among them
        v_lshlrev_b32 v174, 5, v1
        s_lshl_b32 s30, s35, 2
        v_add_u32 v175, s30, v174
        // this lane's row, read through the epilogue's pairing: its header, and its sixteen bytes of a chunk
        v_add_u32 v180, v178, v3
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v181, 4, v180
        v_lshlrev_b32 v181, 3, v181
        v_bfe_u32 v182, v180, 3, 1
        v_lshl_add_u32 v181, v182, 2, v181
        v_and_b32 v182, 3, v180
        v_add_nc_u32 v181, v181, v182
        v_bfe_u32 v182, v180, 2, 1
        v_mul_u32_u24 v182, s48, v182
        v_add_nc_u32 v180, v181, v182
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v181, 0xffffff80, v180
        v_bfe_u32 v182, v180, 4, 3
        v_lshl_add_u32 v181, v182, 3, v181
        v_bfe_u32 v182, v180, 3, 1
        v_lshl_add_u32 v181, v182, 2, v181
        v_and_b32 v182, 3, v180
        v_add_nc_u32 v181, v181, v182
        v_bfe_u32 v182, v180, 2, 1
        v_lshl_add_u32 v181, v182, 6, v181
        v_cmp_gt_u32 vcc_lo, 2304, v180
        v_cndmask_b32 v180, v180, v181, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v181, s24, v180
        v_mul_lo_u32 v171, s23, v181
        v_and_b32 v181, s27, v180
        v_mul_u32_u24 v181, 144, v181
        v_add_u32 v171, v171, v181
        v_lshlrev_b32 v181, 4, v4
        v_add_u32 v169, v171, v181
        // the row whose d and dmin this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v180, 3, v4
        v_add_u32 v180, v3, v180
        v_and_b32 v180, 15, v180
        v_add_u32 v180, v178, v180
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read1
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated1
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v181, 4, v180
        v_lshlrev_b32 v181, 3, v181
        v_bfe_u32 v182, v180, 3, 1
        v_lshl_add_u32 v181, v182, 2, v181
        v_and_b32 v182, 3, v180
        v_add_nc_u32 v181, v181, v182
        v_bfe_u32 v182, v180, 2, 1
        v_mul_u32_u24 v182, s48, v182
        v_add_nc_u32 v180, v181, v182
        s_branch .Lrow_read1
.Lrow_rotated1:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v181, 0xffffff80, v180
        v_bfe_u32 v182, v180, 4, 3
        v_lshl_add_u32 v181, v182, 3, v181
        v_bfe_u32 v182, v180, 3, 1
        v_lshl_add_u32 v181, v182, 2, v181
        v_and_b32 v182, 3, v180
        v_add_nc_u32 v181, v181, v182
        v_bfe_u32 v182, v180, 2, 1
        v_lshl_add_u32 v181, v182, 6, v181
        v_cmp_gt_u32 vcc_lo, 2304, v180
        s_wait_alu 0xfffd
        v_cndmask_b32 v180, v180, v181, vcc_lo
.Lrow_read1:
        v_lshrrev_b32 v181, s24, v180
        v_mul_lo_u32 v170, s23, v181
        v_and_b32 v181, s27, v180
        v_mul_u32_u24 v181, 144, v181
        v_add_u32 v170, v170, v181
        // The activation tile is lane-major; this lane reads the tile's contraction step 2j + h, its half
        // A or B: sixteen times its column lane, 512 times its half.
        v_lshlrev_b32 v182, 4, v3
        v_lshl_add_u32 v182, v4, 9, v182
        v_lshrrev_b32 v181, 4, v179
        v_add_u32 v180, 0, v181
        v_mul_lo_u32 v172, s20, v180
        v_add_u32 v172, v172, v182
        v_add_u32 v180, 1, v181
        v_mul_lo_u32 v173, s20, v180
        v_add_u32 v173, v173, v182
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
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        s_mov_b32 s21, 0
        // **The contraction cut in two**: this wave's slice begins at its share of the steps; the shared sums take 8192 bytes of local memory and the second slice's totals 8192 more
        s_lshr_b32 s22, s10, 1
        s_wait_alu 0xfffe
        s_mul_i32 s37, s36, s22
        s_mul_i32 s38, s37, s26
        v_add_u32 v169, s38, v169
        v_add_u32 v170, s38, v170
        v_add_u32 v171, s38, v171
        s_lshl_b32 s39, s37, 13
        s_wait_alu 0xfffe
        v_add_u32 v172, s39, v172
        v_add_u32 v173, s39, v173
        // **Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the
        // step's headers with the step's first) while this one is spent, the next step's first with the last.
        global_load_dwordx4 v[8:11], v169, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v169, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v171, s[6:7]
        global_load_dword v28, v170, s[6:7]
        global_load_dwordx4 v[32:35], v172, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v173, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v172, s[8:9] offset:256
        global_load_dwordx4 v[44:47], v173, s[8:9] offset:256
        global_load_dwordx4 v[48:51], v172, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v173, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v172, s[8:9] offset:1280
        global_load_dwordx4 v[60:63], v173, s[8:9] offset:1280
.Lstep:
        global_load_dwordx4 v[64:67], v172, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v173, s[8:9] offset:2048
        global_load_dwordx4 v[72:75], v172, s[8:9] offset:2304
        global_load_dwordx4 v[76:79], v173, s[8:9] offset:2304
        global_load_dwordx4 v[80:83], v172, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v173, s[8:9] offset:3072
        global_load_dwordx4 v[88:91], v172, s[8:9] offset:3328
        global_load_dwordx4 v[92:95], v173, s[8:9] offset:3328
        s_wait_loadcnt 0x8
        // the partner row's d * 2^14 and -dmin in f32
        v_cvt_f32_f16 v166, v28
        v_mul_f32 v166, 0x46800000, v166
        v_lshrrev_b32 v180, 16, v28
        v_cvt_f32_f16 v167, v180
        v_xor_b32 v167, 0x80000000, v167
        // this lane's row's six-bit pairs: sc * 2^10 as two halves, m as bfloat16 pairs
        v_bfe_u32 v180, v25, 0, 6
        v_bfe_u32 v181, v26, 0, 6
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v144, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_mov_b32 v152, v181
        v_bfe_u32 v180, v25, 8, 6
        v_bfe_u32 v181, v26, 8, 6
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v145, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_perm_b32 v152, v181, v152, 0x07060302
        v_bfe_u32 v180, v25, 16, 6
        v_bfe_u32 v181, v26, 16, 6
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v146, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_mov_b32 v153, v181
        v_bfe_u32 v180, v25, 24, 6
        v_bfe_u32 v181, v26, 24, 6
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v147, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_perm_b32 v153, v181, v153, 0x07060302
        v_bfe_u32 v180, v27, 0, 4
        v_bfe_u32 v182, v25, 6, 2
        v_lshl_or_b32 v180, v182, 4, v180
        v_bfe_u32 v181, v27, 4, 4
        v_bfe_u32 v182, v26, 6, 2
        v_lshl_or_b32 v181, v182, 4, v181
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v148, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_mov_b32 v154, v181
        v_bfe_u32 v180, v27, 8, 4
        v_bfe_u32 v182, v25, 14, 2
        v_lshl_or_b32 v180, v182, 4, v180
        v_bfe_u32 v181, v27, 12, 4
        v_bfe_u32 v182, v26, 14, 2
        v_lshl_or_b32 v181, v182, 4, v181
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v149, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_perm_b32 v154, v181, v154, 0x07060302
        v_bfe_u32 v180, v27, 16, 4
        v_bfe_u32 v182, v25, 22, 2
        v_lshl_or_b32 v180, v182, 4, v180
        v_bfe_u32 v181, v27, 20, 4
        v_bfe_u32 v182, v26, 22, 2
        v_lshl_or_b32 v181, v182, 4, v181
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v150, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_mov_b32 v155, v181
        v_bfe_u32 v180, v27, 24, 4
        v_bfe_u32 v182, v25, 30, 2
        v_lshl_or_b32 v180, v182, 4, v180
        v_bfe_u32 v181, v27, 28, 4
        v_bfe_u32 v182, v26, 30, 2
        v_lshl_or_b32 v181, v182, 4, v181
        v_lshlrev_b32 v180, 10, v180
        v_cvt_f16_u16 v180, v180
        v_perm_b32 v151, v180, v180, 0x01000100
        v_cvt_f32_u32 v181, v181
        v_perm_b32 v155, v181, v155, 0x07060302
        // sub-block 0's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v8
        v_and_b32 v101, 0x0f0f0f0f, v9
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v144
        v_pk_mul_f16 v97, v97, v144
        v_pk_mul_f16 v98, v98, v144
        v_pk_mul_f16 v99, v99, v144
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[32:35], 0
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[36:39], 0
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours0
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v32, v168, 0
        v_dot2_f32_f16 v160, v33, v168, v160
        v_dot2_f32_f16 v160, v34, v168, v160
        v_dot2_f32_f16 v160, v35, v168, v160
        v_dot2_f32_f16 v161, v36, v168, 0
        v_dot2_f32_f16 v161, v37, v168, v161
        v_dot2_f32_f16 v161, v38, v168, v161
        v_dot2_f32_f16 v161, v39, v168, v161
.Lnot_ours0:
        // sub-block 0's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v10
        v_and_b32 v101, 0x0f0f0f0f, v11
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v144
        v_pk_mul_f16 v97, v97, v144
        v_pk_mul_f16 v98, v98, v144
        v_pk_mul_f16 v99, v99, v144
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[44:47], v[112:119]
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours1
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v40, v168, v160
        v_dot2_f32_f16 v160, v41, v168, v160
        v_dot2_f32_f16 v160, v42, v168, v160
        v_dot2_f32_f16 v160, v43, v168, v160
        v_dot2_f32_f16 v161, v44, v168, v161
        v_dot2_f32_f16 v161, v45, v168, v161
        v_dot2_f32_f16 v161, v46, v168, v161
        v_dot2_f32_f16 v161, v47, v168, v161
        // token tile 0's sum of sub-block 0 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v156, v163, v165, s42
        v_cndmask_b32_e64 v157, v164, 0, s42
        // token tile 1's sum of sub-block 0 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v158, v163, v165, s42
        v_cndmask_b32_e64 v159, v164, 0, s42
.Lnot_ours1:
        // sub-block 1's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v8
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v9
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v145
        v_pk_mul_f16 v97, v97, v145
        v_pk_mul_f16 v98, v98, v145
        v_pk_mul_f16 v99, v99, v145
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[52:55], v[112:119]
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours2
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v48, v168, 0
        v_dot2_f32_f16 v160, v49, v168, v160
        v_dot2_f32_f16 v160, v50, v168, v160
        v_dot2_f32_f16 v160, v51, v168, v160
        v_dot2_f32_f16 v161, v52, v168, 0
        v_dot2_f32_f16 v161, v53, v168, v161
        v_dot2_f32_f16 v161, v54, v168, v161
        v_dot2_f32_f16 v161, v55, v168, v161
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
        v_pk_mul_f16 v96, v96, v145
        v_pk_mul_f16 v97, v97, v145
        v_pk_mul_f16 v98, v98, v145
        v_pk_mul_f16 v99, v99, v145
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[60:63], v[112:119]
        s_cmp_eq_u32 s35, 0
        s_cbranch_scc0 .Lnot_ours3
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v56, v168, v160
        v_dot2_f32_f16 v160, v57, v168, v160
        v_dot2_f32_f16 v160, v58, v168, v160
        v_dot2_f32_f16 v160, v59, v168, v160
        v_dot2_f32_f16 v161, v60, v168, v161
        v_dot2_f32_f16 v161, v61, v168, v161
        v_dot2_f32_f16 v161, v62, v168, v161
        v_dot2_f32_f16 v161, v63, v168, v161
        // token tile 0's sum of sub-block 1 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v156, v163, v156, 0x07060302
        v_perm_b32 v157, v164, v157, 0x07060302
        // token tile 1's sum of sub-block 1 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v158, v163, v158, 0x07060302
        v_perm_b32 v159, v164, v159, 0x07060302
.Lnot_ours3:
        global_load_dwordx4 v[16:19], v169, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v169, s[6:7] offset:112
        global_load_dwordx4 v[32:35], v172, s[8:9] offset:4096
        global_load_dwordx4 v[36:39], v173, s[8:9] offset:4096
        global_load_dwordx4 v[40:43], v172, s[8:9] offset:4352
        global_load_dwordx4 v[44:47], v173, s[8:9] offset:4352
        global_load_dwordx4 v[48:51], v172, s[8:9] offset:5120
        global_load_dwordx4 v[52:55], v173, s[8:9] offset:5120
        global_load_dwordx4 v[56:59], v172, s[8:9] offset:5376
        global_load_dwordx4 v[60:63], v173, s[8:9] offset:5376
        s_wait_loadcnt 0xa
        // sub-block 2's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v12
        v_and_b32 v101, 0x0f0f0f0f, v13
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v146
        v_pk_mul_f16 v97, v97, v146
        v_pk_mul_f16 v98, v98, v146
        v_pk_mul_f16 v99, v99, v146
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours4
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v64, v168, 0
        v_dot2_f32_f16 v160, v65, v168, v160
        v_dot2_f32_f16 v160, v66, v168, v160
        v_dot2_f32_f16 v160, v67, v168, v160
        v_dot2_f32_f16 v161, v68, v168, 0
        v_dot2_f32_f16 v161, v69, v168, v161
        v_dot2_f32_f16 v161, v70, v168, v161
        v_dot2_f32_f16 v161, v71, v168, v161
.Lnot_ours4:
        // sub-block 2's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v14
        v_and_b32 v101, 0x0f0f0f0f, v15
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v146
        v_pk_mul_f16 v97, v97, v146
        v_pk_mul_f16 v98, v98, v146
        v_pk_mul_f16 v99, v99, v146
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[76:79], v[112:119]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours5
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v72, v168, v160
        v_dot2_f32_f16 v160, v73, v168, v160
        v_dot2_f32_f16 v160, v74, v168, v160
        v_dot2_f32_f16 v160, v75, v168, v160
        v_dot2_f32_f16 v161, v76, v168, v161
        v_dot2_f32_f16 v161, v77, v168, v161
        v_dot2_f32_f16 v161, v78, v168, v161
        v_dot2_f32_f16 v161, v79, v168, v161
        // token tile 0's sum of sub-block 2 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v156, v163, v165, s42
        v_cndmask_b32_e64 v157, v164, 0, s42
        // token tile 1's sum of sub-block 2 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v158, v163, v165, s42
        v_cndmask_b32_e64 v159, v164, 0, s42
.Lnot_ours5:
        // sub-block 3's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v12
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v13
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v147
        v_pk_mul_f16 v97, v97, v147
        v_pk_mul_f16 v98, v98, v147
        v_pk_mul_f16 v99, v99, v147
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours6
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v80, v168, 0
        v_dot2_f32_f16 v160, v81, v168, v160
        v_dot2_f32_f16 v160, v82, v168, v160
        v_dot2_f32_f16 v160, v83, v168, v160
        v_dot2_f32_f16 v161, v84, v168, 0
        v_dot2_f32_f16 v161, v85, v168, v161
        v_dot2_f32_f16 v161, v86, v168, v161
        v_dot2_f32_f16 v161, v87, v168, v161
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
        v_pk_mul_f16 v96, v96, v147
        v_pk_mul_f16 v97, v97, v147
        v_pk_mul_f16 v98, v98, v147
        v_pk_mul_f16 v99, v99, v147
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[88:91], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[92:95], v[112:119]
        s_cmp_eq_u32 s35, 1
        s_cbranch_scc0 .Lnot_ours7
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v88, v168, v160
        v_dot2_f32_f16 v160, v89, v168, v160
        v_dot2_f32_f16 v160, v90, v168, v160
        v_dot2_f32_f16 v160, v91, v168, v160
        v_dot2_f32_f16 v161, v92, v168, v161
        v_dot2_f32_f16 v161, v93, v168, v161
        v_dot2_f32_f16 v161, v94, v168, v161
        v_dot2_f32_f16 v161, v95, v168, v161
        // token tile 0's sum of sub-block 3 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v156, v163, v156, 0x07060302
        v_perm_b32 v157, v164, v157, 0x07060302
        // token tile 1's sum of sub-block 3 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v158, v163, v158, 0x07060302
        v_perm_b32 v159, v164, v159, 0x07060302
.Lnot_ours7:
        global_load_dwordx4 v[64:67], v172, s[8:9] offset:6144
        global_load_dwordx4 v[68:71], v173, s[8:9] offset:6144
        global_load_dwordx4 v[72:75], v172, s[8:9] offset:6400
        global_load_dwordx4 v[76:79], v173, s[8:9] offset:6400
        global_load_dwordx4 v[80:83], v172, s[8:9] offset:7168
        global_load_dwordx4 v[84:87], v173, s[8:9] offset:7168
        global_load_dwordx4 v[88:91], v172, s[8:9] offset:7424
        global_load_dwordx4 v[92:95], v173, s[8:9] offset:7424
        s_wait_loadcnt 0x8
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v16
        v_and_b32 v101, 0x0f0f0f0f, v17
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v148
        v_pk_mul_f16 v97, v97, v148
        v_pk_mul_f16 v98, v98, v148
        v_pk_mul_f16 v99, v99, v148
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[36:39], v[112:119]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours8
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v32, v168, 0
        v_dot2_f32_f16 v160, v33, v168, v160
        v_dot2_f32_f16 v160, v34, v168, v160
        v_dot2_f32_f16 v160, v35, v168, v160
        v_dot2_f32_f16 v161, v36, v168, 0
        v_dot2_f32_f16 v161, v37, v168, v161
        v_dot2_f32_f16 v161, v38, v168, v161
        v_dot2_f32_f16 v161, v39, v168, v161
.Lnot_ours8:
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v18
        v_and_b32 v101, 0x0f0f0f0f, v19
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v148
        v_pk_mul_f16 v97, v97, v148
        v_pk_mul_f16 v98, v98, v148
        v_pk_mul_f16 v99, v99, v148
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[44:47], v[112:119]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours9
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v40, v168, v160
        v_dot2_f32_f16 v160, v41, v168, v160
        v_dot2_f32_f16 v160, v42, v168, v160
        v_dot2_f32_f16 v160, v43, v168, v160
        v_dot2_f32_f16 v161, v44, v168, v161
        v_dot2_f32_f16 v161, v45, v168, v161
        v_dot2_f32_f16 v161, v46, v168, v161
        v_dot2_f32_f16 v161, v47, v168, v161
        // token tile 0's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v156, v163, v165, s42
        v_cndmask_b32_e64 v157, v164, 0, s42
        // token tile 1's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v158, v163, v165, s42
        v_cndmask_b32_e64 v159, v164, 0, s42
.Lnot_ours9:
        // sub-block 5's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v16
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v17
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v149
        v_pk_mul_f16 v97, v97, v149
        v_pk_mul_f16 v98, v98, v149
        v_pk_mul_f16 v99, v99, v149
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[52:55], v[112:119]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours10
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v48, v168, 0
        v_dot2_f32_f16 v160, v49, v168, v160
        v_dot2_f32_f16 v160, v50, v168, v160
        v_dot2_f32_f16 v160, v51, v168, v160
        v_dot2_f32_f16 v161, v52, v168, 0
        v_dot2_f32_f16 v161, v53, v168, v161
        v_dot2_f32_f16 v161, v54, v168, v161
        v_dot2_f32_f16 v161, v55, v168, v161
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
        v_pk_mul_f16 v96, v96, v149
        v_pk_mul_f16 v97, v97, v149
        v_pk_mul_f16 v98, v98, v149
        v_pk_mul_f16 v99, v99, v149
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[60:63], v[112:119]
        s_cmp_eq_u32 s35, 2
        s_cbranch_scc0 .Lnot_ours11
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v56, v168, v160
        v_dot2_f32_f16 v160, v57, v168, v160
        v_dot2_f32_f16 v160, v58, v168, v160
        v_dot2_f32_f16 v160, v59, v168, v160
        v_dot2_f32_f16 v161, v60, v168, v161
        v_dot2_f32_f16 v161, v61, v168, v161
        v_dot2_f32_f16 v161, v62, v168, v161
        v_dot2_f32_f16 v161, v63, v168, v161
        // token tile 0's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v156, v163, v156, 0x07060302
        v_perm_b32 v157, v164, v157, 0x07060302
        // token tile 1's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v158, v163, v158, 0x07060302
        v_perm_b32 v159, v164, v159, 0x07060302
.Lnot_ours11:
        v_add_u32 v172, 8192, v172
        v_add_u32 v173, 8192, v173
        v_add_u32 v169, s26, v169
        v_add_u32 v170, s26, v170
        v_add_u32 v171, s26, v171
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc0 .Llast
        global_load_dwordx4 v[8:11], v169, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v169, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v171, s[6:7]
        global_load_dword v28, v170, s[6:7]
        global_load_dwordx4 v[32:35], v172, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v173, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v172, s[8:9] offset:256
        global_load_dwordx4 v[44:47], v173, s[8:9] offset:256
        global_load_dwordx4 v[48:51], v172, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v173, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v172, s[8:9] offset:1280
        global_load_dwordx4 v[60:63], v173, s[8:9] offset:1280
        s_wait_loadcnt 0xc
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v20
        v_and_b32 v101, 0x0f0f0f0f, v21
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v150
        v_pk_mul_f16 v97, v97, v150
        v_pk_mul_f16 v98, v98, v150
        v_pk_mul_f16 v99, v99, v150
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours12
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v64, v168, 0
        v_dot2_f32_f16 v160, v65, v168, v160
        v_dot2_f32_f16 v160, v66, v168, v160
        v_dot2_f32_f16 v160, v67, v168, v160
        v_dot2_f32_f16 v161, v68, v168, 0
        v_dot2_f32_f16 v161, v69, v168, v161
        v_dot2_f32_f16 v161, v70, v168, v161
        v_dot2_f32_f16 v161, v71, v168, v161
.Lnot_ours12:
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v22
        v_and_b32 v101, 0x0f0f0f0f, v23
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v150
        v_pk_mul_f16 v97, v97, v150
        v_pk_mul_f16 v98, v98, v150
        v_pk_mul_f16 v99, v99, v150
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[76:79], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours13
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v72, v168, v160
        v_dot2_f32_f16 v160, v73, v168, v160
        v_dot2_f32_f16 v160, v74, v168, v160
        v_dot2_f32_f16 v160, v75, v168, v160
        v_dot2_f32_f16 v161, v76, v168, v161
        v_dot2_f32_f16 v161, v77, v168, v161
        v_dot2_f32_f16 v161, v78, v168, v161
        v_dot2_f32_f16 v161, v79, v168, v161
        // token tile 0's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v156, v163, v165, s42
        v_cndmask_b32_e64 v157, v164, 0, s42
        // token tile 1's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v158, v163, v165, s42
        v_cndmask_b32_e64 v159, v164, 0, s42
.Lnot_ours13:
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v20
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v21
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v151
        v_pk_mul_f16 v97, v97, v151
        v_pk_mul_f16 v98, v98, v151
        v_pk_mul_f16 v99, v99, v151
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours14
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v80, v168, 0
        v_dot2_f32_f16 v160, v81, v168, v160
        v_dot2_f32_f16 v160, v82, v168, v160
        v_dot2_f32_f16 v160, v83, v168, v160
        v_dot2_f32_f16 v161, v84, v168, 0
        v_dot2_f32_f16 v161, v85, v168, v161
        v_dot2_f32_f16 v161, v86, v168, v161
        v_dot2_f32_f16 v161, v87, v168, v161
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
        v_pk_mul_f16 v96, v96, v151
        v_pk_mul_f16 v97, v97, v151
        v_pk_mul_f16 v98, v98, v151
        v_pk_mul_f16 v99, v99, v151
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[88:91], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[92:95], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours15
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v88, v168, v160
        v_dot2_f32_f16 v160, v89, v168, v160
        v_dot2_f32_f16 v160, v90, v168, v160
        v_dot2_f32_f16 v160, v91, v168, v160
        v_dot2_f32_f16 v161, v92, v168, v161
        v_dot2_f32_f16 v161, v93, v168, v161
        v_dot2_f32_f16 v161, v94, v168, v161
        v_dot2_f32_f16 v161, v95, v168, v161
        // token tile 0's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v156, v163, v156, 0x07060302
        v_perm_b32 v157, v164, v157, 0x07060302
        // token tile 1's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v158, v163, v158, 0x07060302
        v_perm_b32 v159, v164, v159, 0x07060302
.Lnot_ours15:
        // the slice's sums parts: this wave's pairs out, the barrier, the whole step's in
        s_and_b32 s28, s21, 1
        s_lshl_b32 s29, s36, 1
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, 2048
        s_wait_alu 0xfffe
        v_add_u32 v177, s29, v175
        v_add_u32 v176, s29, v174
        ds_store_b32 v177, v156 offset:0
        ds_store_b32 v177, v157 offset:16
        ds_store_b32 v177, v158 offset:1024
        ds_store_b32 v177, v159 offset:1040
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[64:67], v176 offset:0
        ds_load_b128 v[68:71], v176 offset:16
        ds_load_b128 v[72:75], v176 offset:1024
        ds_load_b128 v[76:79], v176 offset:1040
        s_wait_dscnt 0x0
        // the step's end: the minimum's product, then d * acc and -dmin * minimum
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[64:67], 0
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[68:71], v[136:143]
        v_fmac_f32_dpp v120, v166, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v166, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v166, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v166, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v166, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v166, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v166, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v166, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v167, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v167, v137 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v167, v138 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v167, v139 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v167, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v167, v141 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v167, v142 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v167, v143 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[72:75], 0
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[76:79], v[136:143]
        v_fmac_f32_dpp v128, v166, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v166, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v166, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v166, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v166, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v166, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v166, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v166, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v167, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v167, v137 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v167, v138 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v167, v139 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v167, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v167, v141 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v167, v142 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v167, v143 row_share:7 row_mask:0xf bank_mask:0xf
        s_branch .Lstep
.Llast:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v20
        v_and_b32 v101, 0x0f0f0f0f, v21
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v150
        v_pk_mul_f16 v97, v97, v150
        v_pk_mul_f16 v98, v98, v150
        v_pk_mul_f16 v99, v99, v150
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[68:71], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours16
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v64, v168, 0
        v_dot2_f32_f16 v160, v65, v168, v160
        v_dot2_f32_f16 v160, v66, v168, v160
        v_dot2_f32_f16 v160, v67, v168, v160
        v_dot2_f32_f16 v161, v68, v168, 0
        v_dot2_f32_f16 v161, v69, v168, v161
        v_dot2_f32_f16 v161, v70, v168, v161
        v_dot2_f32_f16 v161, v71, v168, v161
.Lnot_ours16:
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v22
        v_and_b32 v101, 0x0f0f0f0f, v23
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v150
        v_pk_mul_f16 v97, v97, v150
        v_pk_mul_f16 v98, v98, v150
        v_pk_mul_f16 v99, v99, v150
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[76:79], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours17
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v72, v168, v160
        v_dot2_f32_f16 v160, v73, v168, v160
        v_dot2_f32_f16 v160, v74, v168, v160
        v_dot2_f32_f16 v160, v75, v168, v160
        v_dot2_f32_f16 v161, v76, v168, v161
        v_dot2_f32_f16 v161, v77, v168, v161
        v_dot2_f32_f16 v161, v78, v168, v161
        v_dot2_f32_f16 v161, v79, v168, v161
        // token tile 0's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v156, v163, v165, s42
        v_cndmask_b32_e64 v157, v164, 0, s42
        // token tile 1's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v158, v163, v165, s42
        v_cndmask_b32_e64 v159, v164, 0, s42
.Lnot_ours17:
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v20
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v21
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v151
        v_pk_mul_f16 v97, v97, v151
        v_pk_mul_f16 v98, v98, v151
        v_pk_mul_f16 v99, v99, v151
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[84:87], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours18
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v80, v168, 0
        v_dot2_f32_f16 v160, v81, v168, v160
        v_dot2_f32_f16 v160, v82, v168, v160
        v_dot2_f32_f16 v160, v83, v168, v160
        v_dot2_f32_f16 v161, v84, v168, 0
        v_dot2_f32_f16 v161, v85, v168, v161
        v_dot2_f32_f16 v161, v86, v168, v161
        v_dot2_f32_f16 v161, v87, v168, v161
.Lnot_ours18:
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v22
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v23
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v151
        v_pk_mul_f16 v97, v97, v151
        v_pk_mul_f16 v98, v98, v151
        v_pk_mul_f16 v99, v99, v151
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[88:91], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[96:99], v[92:95], v[112:119]
        s_cmp_eq_u32 s35, 3
        s_cbranch_scc0 .Lnot_ours19
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v160, v88, v168, v160
        v_dot2_f32_f16 v160, v89, v168, v160
        v_dot2_f32_f16 v160, v90, v168, v160
        v_dot2_f32_f16 v160, v91, v168, v160
        v_dot2_f32_f16 v161, v92, v168, v161
        v_dot2_f32_f16 v161, v93, v168, v161
        v_dot2_f32_f16 v161, v94, v168, v161
        v_dot2_f32_f16 v161, v95, v168, v161
        // token tile 0's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v162, v160, s40, s41
        v_add_f32 v160, v160, v162
        v_and_b32 v163, 0xffff0000, v160
        v_sub_f32 v164, v160, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v156, v163, v156, 0x07060302
        v_perm_b32 v157, v164, v157, 0x07060302
        // token tile 1's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v162, v161, s40, s41
        v_add_f32 v161, v161, v162
        v_and_b32 v163, 0xffff0000, v161
        v_sub_f32 v164, v161, v163
        v_and_b32 v165, 0xffff0000, v164
        v_sub_f32 v164, v164, v165
        v_cndmask_b32_e64 v163, v163, v165, s42
        v_cndmask_b32_e64 v164, v164, 0, s42
        v_perm_b32 v158, v163, v158, 0x07060302
        v_perm_b32 v159, v164, v159, 0x07060302
.Lnot_ours19:
        // the slice's sums parts: this wave's pairs out, the barrier, the whole step's in
        s_and_b32 s28, s21, 1
        s_lshl_b32 s29, s36, 1
        s_wait_alu 0xfffe
        s_add_u32 s29, s29, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, 2048
        s_wait_alu 0xfffe
        v_add_u32 v177, s29, v175
        v_add_u32 v176, s29, v174
        ds_store_b32 v177, v156 offset:0
        ds_store_b32 v177, v157 offset:16
        ds_store_b32 v177, v158 offset:1024
        ds_store_b32 v177, v159 offset:1040
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[64:67], v176 offset:0
        ds_load_b128 v[68:71], v176 offset:16
        ds_load_b128 v[72:75], v176 offset:1024
        ds_load_b128 v[76:79], v176 offset:1040
        s_wait_dscnt 0x0
        // the step's end: the minimum's product, then d * acc and -dmin * minimum
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[64:67], 0
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[68:71], v[136:143]
        v_fmac_f32_dpp v120, v166, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v166, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v166, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v166, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v166, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v166, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v166, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v166, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v120, v167, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v121, v167, v137 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v122, v167, v138 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v123, v167, v139 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v124, v167, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v125, v167, v141 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v126, v167, v142 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v127, v167, v143 row_share:7 row_mask:0xf bank_mask:0xf
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[72:75], 0
        v_wmma_f32_16x16x16_bf16 v[136:143], v[152:155], v[76:79], v[136:143]
        v_fmac_f32_dpp v128, v166, v112 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v166, v113 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v166, v114 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v166, v115 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v166, v116 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v166, v117 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v166, v118 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v166, v119 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v128, v167, v136 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v129, v167, v137 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v130, v167, v138 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v131, v167, v139 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v132, v167, v140 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v133, v167, v141 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v134, v167, v142 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v135, v167, v143 row_share:7 row_mask:0xf bank_mask:0xf
        // the second slice's totals to local memory, then the first slice's sum of the two: first + second
        v_and_b32 v180, 127, v0
        v_mul_u32_u24 v180, 64, v180
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lfirst_slice
        ds_store_b128 v180, v[120:123] offset:8192
        ds_store_b128 v180, v[124:127] offset:8208
        ds_store_b128 v180, v[128:131] offset:8224
        ds_store_b128 v180, v[132:135] offset:8240
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfirst_slice:
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[8:11], v180 offset:8192
        ds_load_b128 v[12:15], v180 offset:8208
        ds_load_b128 v[16:19], v180 offset:8224
        ds_load_b128 v[20:23], v180 offset:8240
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v120, v120, v8
        v_add_f32 v121, v121, v9
        v_add_f32 v122, v122, v10
        v_add_f32 v123, v123, v11
        v_add_f32 v124, v124, v12
        v_add_f32 v125, v125, v13
        v_add_f32 v126, v126, v14
        v_add_f32 v127, v127, v15
        v_add_f32 v128, v128, v16
        v_add_f32 v129, v129, v17
        v_add_f32 v130, v130, v18
        v_add_f32 v131, v131, v19
        v_add_f32 v132, v132, v20
        v_add_f32 v133, v133, v21
        v_add_f32 v134, v134, v22
        v_add_f32 v135, v135, v23
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v179, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v178
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v120
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v120, v120, v11
        v_mul_f32 v120, v120, v124
        v_cvt_f16_f32 v120, v120
        v_mul_f32 v11, 0xbfb8aa3b, v121
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v121, v121, v11
        v_mul_f32 v121, v121, v125
        v_cvt_f16_f32 v121, v121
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
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v12, v122, 16, v120
        v_and_b32 v121, 0xffff, v121
        v_lshl_or_b32 v13, v123, 16, v121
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
        v_add_nc_u32 v8, v179, v3
        v_add_nc_u32 v8, 16, v8
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v178
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v128
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v128, v128, v11
        v_mul_f32 v128, v128, v132
        v_cvt_f16_f32 v128, v128
        v_mul_f32 v11, 0xbfb8aa3b, v129
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v129, v129, v11
        v_mul_f32 v129, v129, v133
        v_cvt_f16_f32 v129, v129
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
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v12, v130, 16, v128
        v_and_b32 v129, 0xffff, v129
        v_lshl_or_b32 v13, v131, 16, v129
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
        v_add_nc_u32 v13, 0, v178
        v_add_nc_u32 v8, v179, v3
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
        v_mul_f32 v28, v120, v20
        v_fma_f32 v28, -v124, v24, v28
        v_mul_f32 v32, v124, v20
        v_fma_f32 v32, v120, v24, v32
        v_mul_f32 v29, v121, v21
        v_fma_f32 v29, -v125, v25, v29
        v_mul_f32 v33, v125, v21
        v_fma_f32 v33, v121, v25, v33
        v_mul_f32 v30, v122, v22
        v_fma_f32 v30, -v126, v26, v30
        v_mul_f32 v34, v126, v22
        v_fma_f32 v34, v122, v26, v34
        v_mul_f32 v31, v123, v23
        v_fma_f32 v31, -v127, v27, v31
        v_mul_f32 v35, v127, v23
        v_fma_f32 v35, v123, v27, v35
        v_mov_b32 v120, v28
        v_mov_b32 v124, v32
        v_mov_b32 v121, v29
        v_mov_b32 v125, v33
        v_mov_b32 v122, v30
        v_mov_b32 v126, v34
        v_mov_b32 v123, v31
        v_mov_b32 v127, v35
.Lepilogue_still0_0:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_0
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[120:123], s[46:47]
        global_store_dwordx4 v9, v[124:127], s[46:47] offset:256
.Lepilogue_keys0_0:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_0
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v36, v121, 16, v120
        v_and_b32 v122, 0xffff, v122
        v_lshl_or_b32 v37, v123, 16, v122
        v_and_b32 v124, 0xffff, v124
        v_lshl_or_b32 v38, v125, 16, v124
        v_and_b32 v126, 0xffff, v126
        v_lshl_or_b32 v39, v127, 16, v126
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
        v_cvt_f16_f32 v120, v120
        v_cvt_f16_f32 v121, v121
        v_cvt_f16_f32 v122, v122
        v_cvt_f16_f32 v123, v123
        v_cvt_f16_f32 v124, v124
        v_cvt_f16_f32 v125, v125
        v_cvt_f16_f32 v126, v126
        v_cvt_f16_f32 v127, v127
        v_and_b32 v120, 0xffff, v120
        v_lshl_or_b32 v36, v121, 16, v120
        v_and_b32 v122, 0xffff, v122
        v_lshl_or_b32 v37, v123, 16, v122
        v_and_b32 v124, 0xffff, v124
        v_lshl_or_b32 v38, v125, 16, v124
        v_and_b32 v126, 0xffff, v126
        v_lshl_or_b32 v39, v127, 16, v126
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_0:
        s_mov_b32 exec_lo, s59
        v_add_nc_u32 v8, v179, v3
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
        v_mul_f32 v28, v128, v20
        v_fma_f32 v28, -v132, v24, v28
        v_mul_f32 v32, v132, v20
        v_fma_f32 v32, v128, v24, v32
        v_mul_f32 v29, v129, v21
        v_fma_f32 v29, -v133, v25, v29
        v_mul_f32 v33, v133, v21
        v_fma_f32 v33, v129, v25, v33
        v_mul_f32 v30, v130, v22
        v_fma_f32 v30, -v134, v26, v30
        v_mul_f32 v34, v134, v22
        v_fma_f32 v34, v130, v26, v34
        v_mul_f32 v31, v131, v23
        v_fma_f32 v31, -v135, v27, v31
        v_mul_f32 v35, v135, v23
        v_fma_f32 v35, v131, v27, v35
        v_mov_b32 v128, v28
        v_mov_b32 v132, v32
        v_mov_b32 v129, v29
        v_mov_b32 v133, v33
        v_mov_b32 v130, v30
        v_mov_b32 v134, v34
        v_mov_b32 v131, v31
        v_mov_b32 v135, v35
.Lepilogue_still0_1:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_1
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[128:131], s[46:47]
        global_store_dwordx4 v9, v[132:135], s[46:47] offset:256
.Lepilogue_keys0_1:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_1
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v36, v129, 16, v128
        v_and_b32 v130, 0xffff, v130
        v_lshl_or_b32 v37, v131, 16, v130
        v_and_b32 v132, 0xffff, v132
        v_lshl_or_b32 v38, v133, 16, v132
        v_and_b32 v134, 0xffff, v134
        v_lshl_or_b32 v39, v135, 16, v134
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
        v_cvt_f16_f32 v128, v128
        v_cvt_f16_f32 v129, v129
        v_cvt_f16_f32 v130, v130
        v_cvt_f16_f32 v131, v131
        v_cvt_f16_f32 v132, v132
        v_cvt_f16_f32 v133, v133
        v_cvt_f16_f32 v134, v134
        v_cvt_f16_f32 v135, v135
        v_and_b32 v128, 0xffff, v128
        v_lshl_or_b32 v36, v129, 16, v128
        v_and_b32 v130, 0xffff, v130
        v_lshl_or_b32 v37, v131, 16, v130
        v_and_b32 v132, 0xffff, v132
        v_lshl_or_b32 v38, v133, 16, v132
        v_and_b32 v134, 0xffff, v134
        v_lshl_or_b32 v39, v135, 16, v134
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_1:
        s_mov_b32 exec_lo, s59
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v182, 3, v4
        v_add_u32 v180, v179, v3
        v_mul_lo_u32 v180, s11, v180
        v_add_u32 v181, v178, v182
        v_add_u32 v180, v181, v180
        v_lshlrev_b32 v180, 2, v180
        global_store_dwordx4 v180, v[120:123], s[4:5]
        global_store_dwordx4 v180, v[124:127], s[4:5] offset:16
        v_add_u32 v180, v179, v3
        v_add_u32 v180, 16, v180
        v_mul_lo_u32 v180, s11, v180
        v_add_u32 v181, v178, v182
        v_add_u32 v180, v181, v180
        v_lshlrev_b32 v180, 2, v180
        global_store_dwordx4 v180, v[128:131], s[4:5]
        global_store_dwordx4 v180, v[132:135], s[4:5] offset:16
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
