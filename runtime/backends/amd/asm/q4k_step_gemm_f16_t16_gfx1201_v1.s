// =============================================================================
// File: q4k_step_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18 and its note of 2026-12-19). A sub-block's scale enters the operand exactly (sc * q), one matrix chain a step is scaled once by d, and the minimum's term is a bfloat16 matrix product of the six-bit minimums with the token's exact sub-block sums split in three, scaled once by -dmin, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.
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
        // the selectors that hand each lane its partner in the other half of the wave, and the upper half's lanes
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        s_mov_b32 s42, 0xffff0000
        // 4 waves: the slice (the wave over 2) in s36, the row wave in s35
        v_readfirstlane_b32 s36, v2
        s_and_b32 s35, s36, 1
        s_lshr_b32 s36, s36, 1
        v_mov_b32 v164, s35
        v_lshlrev_b32 v164, 4, v164
        v_add_u32 v164, s17, v164
        v_mov_b32 v165, s19
        v_mov_b32 v155, 0x3c003c00
        // local memory: this lane's eight words a token tile, and its own pairs' place among them
        v_lshlrev_b32 v160, 5, v1
        s_lshl_b32 s30, s35, 4
        v_add_u32 v161, s30, v160
        // this lane's row, read through the epilogue's pairing: its header, and its sixteen bytes of a chunk
        v_add_u32 v166, v164, v3
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read0
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated0
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v167, 4, v166
        v_lshlrev_b32 v167, 3, v167
        v_bfe_u32 v168, v166, 3, 1
        v_lshl_add_u32 v167, v168, 2, v167
        v_and_b32 v168, 3, v166
        v_add_nc_u32 v167, v167, v168
        v_bfe_u32 v168, v166, 2, 1
        v_mul_u32_u24 v168, s48, v168
        v_add_nc_u32 v166, v167, v168
        s_branch .Lrow_read0
.Lrow_rotated0:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v167, 0xffffff80, v166
        v_bfe_u32 v168, v166, 4, 3
        v_lshl_add_u32 v167, v168, 3, v167
        v_bfe_u32 v168, v166, 3, 1
        v_lshl_add_u32 v167, v168, 2, v167
        v_and_b32 v168, 3, v166
        v_add_nc_u32 v167, v167, v168
        v_bfe_u32 v168, v166, 2, 1
        v_lshl_add_u32 v167, v168, 6, v167
        v_cmp_gt_u32 vcc_lo, 2304, v166
        v_cndmask_b32 v166, v166, v167, vcc_lo
.Lrow_read0:
        v_lshrrev_b32 v167, s24, v166
        v_mul_lo_u32 v158, s23, v167
        v_and_b32 v167, s27, v166
        v_mul_u32_u24 v167, 144, v167
        v_add_u32 v158, v158, v167
        v_lshlrev_b32 v167, 4, v4
        v_add_u32 v156, v158, v167
        // the row whose d and dmin this lane holds for the others: (lane + 8 * half) mod 16
        v_lshlrev_b32 v166, 3, v4
        v_add_u32 v166, v3, v166
        v_and_b32 v166, 15, v166
        v_add_u32 v166, v164, v166
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrow_read1
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lrow_rotated1
        // the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4
        v_lshrrev_b32 v167, 4, v166
        v_lshlrev_b32 v167, 3, v167
        v_bfe_u32 v168, v166, 3, 1
        v_lshl_add_u32 v167, v168, 2, v167
        v_and_b32 v168, 3, v166
        v_add_nc_u32 v167, v167, v168
        v_bfe_u32 v168, v166, 2, 1
        v_mul_u32_u24 v168, s48, v168
        v_add_nc_u32 v166, v167, v168
        s_branch .Lrow_read1
.Lrow_rotated1:
        // a head's value i and i + 64, the same pattern inside each head of the rotated rows
        v_and_b32 v167, 0xffffff80, v166
        v_bfe_u32 v168, v166, 4, 3
        v_lshl_add_u32 v167, v168, 3, v167
        v_bfe_u32 v168, v166, 3, 1
        v_lshl_add_u32 v167, v168, 2, v167
        v_and_b32 v168, 3, v166
        v_add_nc_u32 v167, v167, v168
        v_bfe_u32 v168, v166, 2, 1
        v_lshl_add_u32 v167, v168, 6, v167
        v_cmp_gt_u32 vcc_lo, 2304, v166
        s_wait_alu 0xfffd
        v_cndmask_b32 v166, v166, v167, vcc_lo
.Lrow_read1:
        v_lshrrev_b32 v167, s24, v166
        v_mul_lo_u32 v157, s23, v167
        v_and_b32 v167, s27, v166
        v_mul_u32_u24 v167, 144, v167
        v_add_u32 v157, v157, v167
        // The activation tile is lane-major; this lane reads the tile's contraction step 2j + h, its half
        // A or B: sixteen times its column lane, 512 times its half.
        v_lshlrev_b32 v168, 4, v3
        v_lshl_add_u32 v168, v4, 9, v168
        v_lshrrev_b32 v167, 4, v165
        v_add_u32 v166, 0, v167
        v_mul_lo_u32 v159, s20, v166
        v_add_u32 v159, v159, v168
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        s_mov_b32 s21, 0
        // **The contraction cut in two**: this wave's slice begins at its share of the steps; the shared sums take 0 bytes of local memory and the second slice's totals 2048 more
        s_lshr_b32 s22, s10, 1
        s_wait_alu 0xfffe
        s_mul_i32 s37, s36, s22
        s_mul_i32 s38, s37, s26
        v_add_u32 v156, s38, v156
        v_add_u32 v157, s38, v157
        v_add_u32 v158, s38, v158
        s_lshl_b32 s39, s37, 13
        s_wait_alu 0xfffe
        v_add_u32 v159, s39, v159
        // **Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the
        // step's headers with the step's first) while this one is spent, the next step's first with the last.
        global_load_dwordx4 v[8:11], v156, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v156, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v158, s[6:7]
        global_load_dword v28, v157, s[6:7]
        global_load_dwordx4 v[32:35], v159, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v159, s[8:9] offset:256
        global_load_dwordx4 v[40:43], v159, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v159, s[8:9] offset:1280
        global_load_dwordx4 v[48:51], v159, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v159, s[8:9] offset:2304
        global_load_dwordx4 v[56:59], v159, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v159, s[8:9] offset:3328
.Lstep:
        global_load_dwordx4 v[16:19], v156, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v156, s[6:7] offset:112
        global_load_dwordx4 v[64:67], v159, s[8:9] offset:4096
        global_load_dwordx4 v[68:71], v159, s[8:9] offset:4352
        global_load_dwordx4 v[72:75], v159, s[8:9] offset:5120
        global_load_dwordx4 v[76:79], v159, s[8:9] offset:5376
        global_load_dwordx4 v[80:83], v159, s[8:9] offset:6144
        global_load_dwordx4 v[84:87], v159, s[8:9] offset:6400
        global_load_dwordx4 v[88:91], v159, s[8:9] offset:7168
        global_load_dwordx4 v[92:95], v159, s[8:9] offset:7424
        s_wait_loadcnt 0xa
        // the partner row's d * 2^14 and -dmin in f32
        v_cvt_f32_f16 v153, v28
        v_mul_f32 v153, 0x46800000, v153
        v_lshrrev_b32 v166, 16, v28
        v_cvt_f32_f16 v154, v166
        v_xor_b32 v154, 0x80000000, v154
        // this lane's row's six-bit pairs: sc * 2^10 as two halves, m as bfloat16 pairs
        v_bfe_u32 v166, v25, 0, 6
        v_bfe_u32 v167, v26, 0, 6
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v128, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_mov_b32 v136, v167
        v_bfe_u32 v166, v25, 8, 6
        v_bfe_u32 v167, v26, 8, 6
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v129, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_perm_b32 v136, v167, v136, 0x07060302
        v_bfe_u32 v166, v25, 16, 6
        v_bfe_u32 v167, v26, 16, 6
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v130, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_mov_b32 v137, v167
        v_bfe_u32 v166, v25, 24, 6
        v_bfe_u32 v167, v26, 24, 6
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v131, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_perm_b32 v137, v167, v137, 0x07060302
        v_bfe_u32 v166, v27, 0, 4
        v_bfe_u32 v168, v25, 6, 2
        v_lshl_or_b32 v166, v168, 4, v166
        v_bfe_u32 v167, v27, 4, 4
        v_bfe_u32 v168, v26, 6, 2
        v_lshl_or_b32 v167, v168, 4, v167
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v132, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_mov_b32 v138, v167
        v_bfe_u32 v166, v27, 8, 4
        v_bfe_u32 v168, v25, 14, 2
        v_lshl_or_b32 v166, v168, 4, v166
        v_bfe_u32 v167, v27, 12, 4
        v_bfe_u32 v168, v26, 14, 2
        v_lshl_or_b32 v167, v168, 4, v167
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v133, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_perm_b32 v138, v167, v138, 0x07060302
        v_bfe_u32 v166, v27, 16, 4
        v_bfe_u32 v168, v25, 22, 2
        v_lshl_or_b32 v166, v168, 4, v166
        v_bfe_u32 v167, v27, 20, 4
        v_bfe_u32 v168, v26, 22, 2
        v_lshl_or_b32 v167, v168, 4, v167
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v134, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_mov_b32 v139, v167
        v_bfe_u32 v166, v27, 24, 4
        v_bfe_u32 v168, v25, 30, 2
        v_lshl_or_b32 v166, v168, 4, v166
        v_bfe_u32 v167, v27, 28, 4
        v_bfe_u32 v168, v26, 30, 2
        v_lshl_or_b32 v167, v168, 4, v167
        v_lshlrev_b32 v166, 10, v166
        v_cvt_f16_u16 v166, v166
        v_perm_b32 v135, v166, v166, 0x01000100
        v_cvt_f32_u32 v167, v167
        v_perm_b32 v139, v167, v139, 0x07060302
        // sub-block 0's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v8
        v_and_b32 v101, 0x0f0f0f0f, v9
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v128
        v_pk_mul_f16 v97, v97, v128
        v_pk_mul_f16 v98, v98, v128
        v_pk_mul_f16 v99, v99, v128
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[32:35], 0
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v32, v155, 0
        v_dot2_f32_f16 v148, v33, v155, v148
        v_dot2_f32_f16 v148, v34, v155, v148
        v_dot2_f32_f16 v148, v35, v155, v148
        // sub-block 0's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v10
        v_and_b32 v101, 0x0f0f0f0f, v11
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v128
        v_pk_mul_f16 v97, v97, v128
        v_pk_mul_f16 v98, v98, v128
        v_pk_mul_f16 v99, v99, v128
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[36:39], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v36, v155, v148
        v_dot2_f32_f16 v148, v37, v155, v148
        v_dot2_f32_f16 v148, v38, v155, v148
        v_dot2_f32_f16 v148, v39, v155, v148
        // token tile 0's sum of sub-block 0 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v140, v150, v152, s42
        v_cndmask_b32_e64 v144, v151, 0, s42
        // sub-block 1's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v8
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v9
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v129
        v_pk_mul_f16 v97, v97, v129
        v_pk_mul_f16 v98, v98, v129
        v_pk_mul_f16 v99, v99, v129
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[40:43], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v40, v155, 0
        v_dot2_f32_f16 v148, v41, v155, v148
        v_dot2_f32_f16 v148, v42, v155, v148
        v_dot2_f32_f16 v148, v43, v155, v148
        // sub-block 1's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v10
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v11
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v129
        v_pk_mul_f16 v97, v97, v129
        v_pk_mul_f16 v98, v98, v129
        v_pk_mul_f16 v99, v99, v129
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[44:47], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v44, v155, v148
        v_dot2_f32_f16 v148, v45, v155, v148
        v_dot2_f32_f16 v148, v46, v155, v148
        v_dot2_f32_f16 v148, v47, v155, v148
        // token tile 0's sum of sub-block 1 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v150, v150, v152, s42
        v_cndmask_b32_e64 v151, v151, 0, s42
        v_perm_b32 v140, v150, v140, 0x07060302
        v_perm_b32 v144, v151, v144, 0x07060302
        // sub-block 2's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v12
        v_and_b32 v101, 0x0f0f0f0f, v13
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v130
        v_pk_mul_f16 v97, v97, v130
        v_pk_mul_f16 v98, v98, v130
        v_pk_mul_f16 v99, v99, v130
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[48:51], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v48, v155, 0
        v_dot2_f32_f16 v148, v49, v155, v148
        v_dot2_f32_f16 v148, v50, v155, v148
        v_dot2_f32_f16 v148, v51, v155, v148
        // sub-block 2's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v14
        v_and_b32 v101, 0x0f0f0f0f, v15
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v130
        v_pk_mul_f16 v97, v97, v130
        v_pk_mul_f16 v98, v98, v130
        v_pk_mul_f16 v99, v99, v130
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[52:55], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v52, v155, v148
        v_dot2_f32_f16 v148, v53, v155, v148
        v_dot2_f32_f16 v148, v54, v155, v148
        v_dot2_f32_f16 v148, v55, v155, v148
        // token tile 0's sum of sub-block 2 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v141, v150, v152, s42
        v_cndmask_b32_e64 v145, v151, 0, s42
        // sub-block 3's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v12
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v13
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v131
        v_pk_mul_f16 v97, v97, v131
        v_pk_mul_f16 v98, v98, v131
        v_pk_mul_f16 v99, v99, v131
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[56:59], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v56, v155, 0
        v_dot2_f32_f16 v148, v57, v155, v148
        v_dot2_f32_f16 v148, v58, v155, v148
        v_dot2_f32_f16 v148, v59, v155, v148
        // sub-block 3's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v14
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v15
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v131
        v_pk_mul_f16 v97, v97, v131
        v_pk_mul_f16 v98, v98, v131
        v_pk_mul_f16 v99, v99, v131
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[60:63], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v60, v155, v148
        v_dot2_f32_f16 v148, v61, v155, v148
        v_dot2_f32_f16 v148, v62, v155, v148
        v_dot2_f32_f16 v148, v63, v155, v148
        // token tile 0's sum of sub-block 3 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v150, v150, v152, s42
        v_cndmask_b32_e64 v151, v151, 0, s42
        v_perm_b32 v141, v150, v141, 0x07060302
        v_perm_b32 v145, v151, v145, 0x07060302
        v_add_u32 v159, 8192, v159
        v_add_u32 v156, s26, v156
        v_add_u32 v157, s26, v157
        v_add_u32 v158, s26, v158
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s22
        s_cbranch_scc0 .Llast
        global_load_dwordx4 v[8:11], v156, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v156, s[6:7] offset:48
        global_load_dwordx4 v[24:27], v158, s[6:7]
        global_load_dword v28, v157, s[6:7]
        global_load_dwordx4 v[32:35], v159, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v159, s[8:9] offset:256
        global_load_dwordx4 v[40:43], v159, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v159, s[8:9] offset:1280
        global_load_dwordx4 v[48:51], v159, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v159, s[8:9] offset:2304
        global_load_dwordx4 v[56:59], v159, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v159, s[8:9] offset:3328
        s_wait_loadcnt 0xc
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v16
        v_and_b32 v101, 0x0f0f0f0f, v17
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v132
        v_pk_mul_f16 v97, v97, v132
        v_pk_mul_f16 v98, v98, v132
        v_pk_mul_f16 v99, v99, v132
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v64, v155, 0
        v_dot2_f32_f16 v148, v65, v155, v148
        v_dot2_f32_f16 v148, v66, v155, v148
        v_dot2_f32_f16 v148, v67, v155, v148
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v18
        v_and_b32 v101, 0x0f0f0f0f, v19
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v132
        v_pk_mul_f16 v97, v97, v132
        v_pk_mul_f16 v98, v98, v132
        v_pk_mul_f16 v99, v99, v132
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[68:71], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v68, v155, v148
        v_dot2_f32_f16 v148, v69, v155, v148
        v_dot2_f32_f16 v148, v70, v155, v148
        v_dot2_f32_f16 v148, v71, v155, v148
        // token tile 0's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v142, v150, v152, s42
        v_cndmask_b32_e64 v146, v151, 0, s42
        // sub-block 5's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v16
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v17
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v133
        v_pk_mul_f16 v97, v97, v133
        v_pk_mul_f16 v98, v98, v133
        v_pk_mul_f16 v99, v99, v133
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[72:75], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v72, v155, 0
        v_dot2_f32_f16 v148, v73, v155, v148
        v_dot2_f32_f16 v148, v74, v155, v148
        v_dot2_f32_f16 v148, v75, v155, v148
        // sub-block 5's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v18
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v19
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v133
        v_pk_mul_f16 v97, v97, v133
        v_pk_mul_f16 v98, v98, v133
        v_pk_mul_f16 v99, v99, v133
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[76:79], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v76, v155, v148
        v_dot2_f32_f16 v148, v77, v155, v148
        v_dot2_f32_f16 v148, v78, v155, v148
        v_dot2_f32_f16 v148, v79, v155, v148
        // token tile 0's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v150, v150, v152, s42
        v_cndmask_b32_e64 v151, v151, 0, s42
        v_perm_b32 v142, v150, v142, 0x07060302
        v_perm_b32 v146, v151, v146, 0x07060302
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v20
        v_and_b32 v101, 0x0f0f0f0f, v21
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v134
        v_pk_mul_f16 v97, v97, v134
        v_pk_mul_f16 v98, v98, v134
        v_pk_mul_f16 v99, v99, v134
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v80, v155, 0
        v_dot2_f32_f16 v148, v81, v155, v148
        v_dot2_f32_f16 v148, v82, v155, v148
        v_dot2_f32_f16 v148, v83, v155, v148
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v22
        v_and_b32 v101, 0x0f0f0f0f, v23
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v134
        v_pk_mul_f16 v97, v97, v134
        v_pk_mul_f16 v98, v98, v134
        v_pk_mul_f16 v99, v99, v134
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[84:87], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v84, v155, v148
        v_dot2_f32_f16 v148, v85, v155, v148
        v_dot2_f32_f16 v148, v86, v155, v148
        v_dot2_f32_f16 v148, v87, v155, v148
        // token tile 0's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v143, v150, v152, s42
        v_cndmask_b32_e64 v147, v151, 0, s42
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v20
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v21
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v135
        v_pk_mul_f16 v97, v97, v135
        v_pk_mul_f16 v98, v98, v135
        v_pk_mul_f16 v99, v99, v135
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[88:91], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v88, v155, 0
        v_dot2_f32_f16 v148, v89, v155, v148
        v_dot2_f32_f16 v148, v90, v155, v148
        v_dot2_f32_f16 v148, v91, v155, v148
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v22
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v23
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v135
        v_pk_mul_f16 v97, v97, v135
        v_pk_mul_f16 v98, v98, v135
        v_pk_mul_f16 v99, v99, v135
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[92:95], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v92, v155, v148
        v_dot2_f32_f16 v148, v93, v155, v148
        v_dot2_f32_f16 v148, v94, v155, v148
        v_dot2_f32_f16 v148, v95, v155, v148
        // token tile 0's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v150, v150, v152, s42
        v_cndmask_b32_e64 v151, v151, 0, s42
        v_perm_b32 v143, v150, v143, 0x07060302
        v_perm_b32 v147, v151, v147, 0x07060302
        // the step's end: the minimum's product, then d * acc and -dmin * minimum
        v_wmma_f32_16x16x16_bf16 v[120:127], v[136:139], v[140:143], 0
        v_wmma_f32_16x16x16_bf16 v[120:127], v[136:139], v[144:147], v[120:127]
        v_fmac_f32_dpp v112, v153, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v153, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v153, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v153, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v153, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v153, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v153, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v153, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v154, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v154, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v154, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v154, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v154, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v154, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v154, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v154, v127 row_share:7 row_mask:0xf bank_mask:0xf
        s_branch .Lstep
.Llast:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v16
        v_and_b32 v101, 0x0f0f0f0f, v17
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v132
        v_pk_mul_f16 v97, v97, v132
        v_pk_mul_f16 v98, v98, v132
        v_pk_mul_f16 v99, v99, v132
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[64:67], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v64, v155, 0
        v_dot2_f32_f16 v148, v65, v155, v148
        v_dot2_f32_f16 v148, v66, v155, v148
        v_dot2_f32_f16 v148, v67, v155, v148
        // sub-block 4's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v18
        v_and_b32 v101, 0x0f0f0f0f, v19
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v132
        v_pk_mul_f16 v97, v97, v132
        v_pk_mul_f16 v98, v98, v132
        v_pk_mul_f16 v99, v99, v132
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[68:71], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v68, v155, v148
        v_dot2_f32_f16 v148, v69, v155, v148
        v_dot2_f32_f16 v148, v70, v155, v148
        v_dot2_f32_f16 v148, v71, v155, v148
        // token tile 0's sum of sub-block 4 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v142, v150, v152, s42
        v_cndmask_b32_e64 v146, v151, 0, s42
        // sub-block 5's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v16
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v17
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v133
        v_pk_mul_f16 v97, v97, v133
        v_pk_mul_f16 v98, v98, v133
        v_pk_mul_f16 v99, v99, v133
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[72:75], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v72, v155, 0
        v_dot2_f32_f16 v148, v73, v155, v148
        v_dot2_f32_f16 v148, v74, v155, v148
        v_dot2_f32_f16 v148, v75, v155, v148
        // sub-block 5's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v18
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v19
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v133
        v_pk_mul_f16 v97, v97, v133
        v_pk_mul_f16 v98, v98, v133
        v_pk_mul_f16 v99, v99, v133
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[76:79], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v76, v155, v148
        v_dot2_f32_f16 v148, v77, v155, v148
        v_dot2_f32_f16 v148, v78, v155, v148
        v_dot2_f32_f16 v148, v79, v155, v148
        // token tile 0's sum of sub-block 5 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v150, v150, v152, s42
        v_cndmask_b32_e64 v151, v151, 0, s42
        v_perm_b32 v142, v150, v142, 0x07060302
        v_perm_b32 v146, v151, v146, 0x07060302
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v20
        v_and_b32 v101, 0x0f0f0f0f, v21
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v134
        v_pk_mul_f16 v97, v97, v134
        v_pk_mul_f16 v98, v98, v134
        v_pk_mul_f16 v99, v99, v134
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[80:83], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v80, v155, 0
        v_dot2_f32_f16 v148, v81, v155, v148
        v_dot2_f32_f16 v148, v82, v155, v148
        v_dot2_f32_f16 v148, v83, v155, v148
        // sub-block 6's low nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_and_b32 v100, 0x0f0f0f0f, v22
        v_and_b32 v101, 0x0f0f0f0f, v23
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v134
        v_pk_mul_f16 v97, v97, v134
        v_pk_mul_f16 v98, v98, v134
        v_pk_mul_f16 v99, v99, v134
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[84:87], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v84, v155, v148
        v_dot2_f32_f16 v148, v85, v155, v148
        v_dot2_f32_f16 v148, v86, v155, v148
        v_dot2_f32_f16 v148, v87, v155, v148
        // token tile 0's sum of sub-block 6 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v143, v150, v152, s42
        v_cndmask_b32_e64 v147, v151, 0, s42
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v20
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v21
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v135
        v_pk_mul_f16 v97, v97, v135
        v_pk_mul_f16 v98, v98, v135
        v_pk_mul_f16 v99, v99, v135
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[88:91], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v88, v155, 0
        v_dot2_f32_f16 v148, v89, v155, v148
        v_dot2_f32_f16 v148, v90, v155, v148
        v_dot2_f32_f16 v148, v91, v155, v148
        // sub-block 7's high nibbles of eight bytes, each a subnormal code, times sc * 2^10
        v_lshrrev_b32 v100, 4, v22
        v_and_b32 v100, 0x0f0f0f0f, v100
        v_lshrrev_b32 v101, 4, v23
        v_and_b32 v101, 0x0f0f0f0f, v101
        v_perm_b32 v96, v100, v100, 0x0c020c00
        v_perm_b32 v97, v100, v100, 0x0c030c01
        v_perm_b32 v98, v101, v101, 0x0c020c00
        v_perm_b32 v99, v101, v101, 0x0c030c01
        v_pk_mul_f16 v96, v96, v135
        v_pk_mul_f16 v97, v97, v135
        v_pk_mul_f16 v98, v98, v135
        v_pk_mul_f16 v99, v99, v135
        v_wmma_f32_16x16x16_f16 v[104:111], v[96:99], v[92:95], v[104:111]
        // this lane's eight columns of the token's activations, summed for the minimum
        v_dot2_f32_f16 v148, v92, v155, v148
        v_dot2_f32_f16 v148, v93, v155, v148
        v_dot2_f32_f16 v148, v94, v155, v148
        v_dot2_f32_f16 v148, v95, v155, v148
        // token tile 0's sum of sub-block 7 and its three bfloat16 parts
        v_permlanex16_b32 v149, v148, s40, s41
        v_add_f32 v148, v148, v149
        v_and_b32 v150, 0xffff0000, v148
        v_sub_f32 v151, v148, v150
        v_and_b32 v152, 0xffff0000, v151
        v_sub_f32 v151, v151, v152
        v_cndmask_b32_e64 v150, v150, v152, s42
        v_cndmask_b32_e64 v151, v151, 0, s42
        v_perm_b32 v143, v150, v143, 0x07060302
        v_perm_b32 v147, v151, v147, 0x07060302
        // the step's end: the minimum's product, then d * acc and -dmin * minimum
        v_wmma_f32_16x16x16_bf16 v[120:127], v[136:139], v[140:143], 0
        v_wmma_f32_16x16x16_bf16 v[120:127], v[136:139], v[144:147], v[120:127]
        v_fmac_f32_dpp v112, v153, v104 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v153, v105 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v153, v106 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v153, v107 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v153, v108 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v153, v109 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v153, v110 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v153, v111 row_share:7 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v112, v154, v120 row_share:0 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v113, v154, v121 row_share:1 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v114, v154, v122 row_share:2 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v115, v154, v123 row_share:3 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v116, v154, v124 row_share:4 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v117, v154, v125 row_share:5 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v118, v154, v126 row_share:6 row_mask:0xf bank_mask:0xf
        v_fmac_f32_dpp v119, v154, v127 row_share:7 row_mask:0xf bank_mask:0xf
        // the second slice's totals to local memory, then the first slice's sum of the two: first + second
        v_and_b32 v166, 63, v0
        v_mul_u32_u24 v166, 32, v166
        s_cmp_eq_u32 s36, 0
        s_cbranch_scc1 .Lfirst_slice
        ds_store_b128 v166, v[112:115] offset:0
        ds_store_b128 v166, v[116:119] offset:16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_endpgm
.Lfirst_slice:
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[8:11], v166 offset:0
        ds_load_b128 v[12:15], v166 offset:16
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v112, v112, v8
        v_add_f32 v113, v113, v9
        v_add_f32 v114, v114, v10
        v_add_f32 v115, v115, v11
        v_add_f32 v116, v116, v12
        v_add_f32 v117, v117, v13
        v_add_f32 v118, v118, v14
        v_add_f32 v119, v119, v15
        s_cmp_eq_u32 s58, 0
        s_cbranch_scc1 .Lrows_out
        // VoxOps' denormal mode for the epilogue's arithmetic
        s_denorm_mode 0xf
        s_mov_b32 s59, exec_lo
        s_cmp_eq_u32 s58, 1
        s_cbranch_scc0 .Lepilogue_rope
        s_lshl_b32 s60, s48, 5
        v_add_nc_u32 v8, v165, v3
        v_cmp_gt_u32 vcc_lo, s45, v8
        s_and_b32 exec_lo, s59, vcc_lo
        // j: the tile's first pair, the lane's four from it
        v_lshrrev_b32 v9, 4, v164
        v_lshlrev_b32 v9, 3, v9
        v_lshl_add_u32 v9, v4, 2, v9
        v_mul_f32 v11, 0xbfb8aa3b, v112
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v112, v112, v11
        v_mul_f32 v112, v112, v116
        v_cvt_f16_f32 v112, v112
        v_mul_f32 v11, 0xbfb8aa3b, v113
        v_exp_f32 v11, v11
        v_add_f32 v11, 1.0, v11
        v_rcp_f32 v11, v11
        v_mul_f32 v113, v113, v11
        v_mul_f32 v113, v113, v117
        v_cvt_f16_f32 v113, v113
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
        // j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v12, v114, 16, v112
        v_and_b32 v113, 0xffff, v113
        v_lshl_or_b32 v13, v115, 16, v113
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
        v_add_nc_u32 v13, 0, v164
        v_add_nc_u32 v8, v165, v3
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
        v_mul_f32 v28, v112, v20
        v_fma_f32 v28, -v116, v24, v28
        v_mul_f32 v32, v116, v20
        v_fma_f32 v32, v112, v24, v32
        v_mul_f32 v29, v113, v21
        v_fma_f32 v29, -v117, v25, v29
        v_mul_f32 v33, v117, v21
        v_fma_f32 v33, v113, v25, v33
        v_mul_f32 v30, v114, v22
        v_fma_f32 v30, -v118, v26, v30
        v_mul_f32 v34, v118, v22
        v_fma_f32 v34, v114, v26, v34
        v_mul_f32 v31, v115, v23
        v_fma_f32 v31, -v119, v27, v31
        v_mul_f32 v35, v119, v23
        v_fma_f32 v35, v115, v27, v35
        v_mov_b32 v112, v28
        v_mov_b32 v116, v32
        v_mov_b32 v113, v29
        v_mov_b32 v117, v33
        v_mov_b32 v114, v30
        v_mov_b32 v118, v34
        v_mov_b32 v115, v31
        v_mov_b32 v119, v35
.Lepilogue_still0_0:
        v_cmp_gt_u32 vcc_lo, 2048, v13
        s_and_saveexec_b32 s62, vcc_lo
        s_cbranch_execz .Lepilogue_keys0_0
        // a query head: its rotated halves to the queries' row
        v_and_b32 v9, 0xffffff80, v13
        v_add_nc_u32 v9, v9, v11
        v_lshlrev_b32 v9, 2, v9
        v_lshl_add_u32 v9, v8, 13, v9
        global_store_dwordx4 v9, v[112:115], s[46:47]
        global_store_dwordx4 v9, v[116:119], s[46:47] offset:256
.Lepilogue_keys0_0:
        s_xor_b32 exec_lo, s62, exec_lo
        s_cbranch_execz .Lepilogue_keyed0_0
        // a key head: its rotated halves, half, to the cache row
        v_and_b32 v9, 0xffffff80, v13
        v_subrev_nc_u32 v9, 2048, v9
        v_add_nc_u32 v9, v9, v11
        v_lshl_add_u32 v9, v9, 1, v10
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v36, v113, 16, v112
        v_and_b32 v114, 0xffff, v114
        v_lshl_or_b32 v37, v115, 16, v114
        v_and_b32 v116, 0xffff, v116
        v_lshl_or_b32 v38, v117, 16, v116
        v_and_b32 v118, 0xffff, v118
        v_lshl_or_b32 v39, v119, 16, v118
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
        v_cvt_f16_f32 v112, v112
        v_cvt_f16_f32 v113, v113
        v_cvt_f16_f32 v114, v114
        v_cvt_f16_f32 v115, v115
        v_cvt_f16_f32 v116, v116
        v_cvt_f16_f32 v117, v117
        v_cvt_f16_f32 v118, v118
        v_cvt_f16_f32 v119, v119
        v_and_b32 v112, 0xffff, v112
        v_lshl_or_b32 v36, v113, 16, v112
        v_and_b32 v114, 0xffff, v114
        v_lshl_or_b32 v37, v115, 16, v114
        v_and_b32 v116, 0xffff, v116
        v_lshl_or_b32 v38, v117, 16, v116
        v_and_b32 v118, 0xffff, v118
        v_lshl_or_b32 v39, v119, 16, v118
        global_store_dwordx4 v9, v[36:39], s[54:55]
.Lepilogue_next0_0:
        s_mov_b32 exec_lo, s59
.Lepilogue_done:
        s_mov_b32 exec_lo, s59
        s_branch .Lepilogue_end
.Lrows_out:
        // the result, token major
        v_lshlrev_b32 v168, 3, v4
        v_add_u32 v166, v165, v3
        v_mul_lo_u32 v166, s11, v166
        v_add_u32 v167, v164, v168
        v_add_u32 v166, v167, v166
        v_lshlrev_b32 v166, 2, v166
        global_store_dwordx4 v166, v[112:115], s[4:5]
        global_store_dwordx4 v166, v[116:119], s[4:5] offset:16
.Lepilogue_end:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
