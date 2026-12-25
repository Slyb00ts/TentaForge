// =============================================================================
// File: w4a8_down_wmma16_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 expert down product on the matrix unit (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations in the operand layout, each block's integer exact on v_wmma_i32_16x16x16_iu8 from an accumulator of 1.5 * 2^23, f32(f32(I) * f32(d * s)) dual-issued and added in eight canonical pieces in ascending block order, folded by the balanced tree as they end; a row's bits are the vector program's; denormals kept, nothing fused, a NaN canonical.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_down_wmma16_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] slots, s[6:7] the plane's offset, s[8:9] a codes and s[10:11] a scales in the operand
        // layout, s[12:13] y, s16 R, s17 K, s18 ceil(R/128), s19 its magic, s2 ceil(R/128) passes, s3
        // its magic
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx2 s[2:3], s[0:1], 0x40
        s_wait_kmcnt 0x0
        s_mov_b32 s20, ttmp9
        s_mul_hi_u32 s21, s20, s3
        s_mul_i32 s22, s21, s2
        s_sub_u32 s22, s20, s22
        s_cmp_ge_u32 s22, s2
        s_cbranch_scc0 .Ldnm_split
        s_add_u32 s21, s21, 1
        s_sub_u32 s22, s22, s2
.Ldnm_split:
        s_mul_hi_u32 s44, s22, s19
        s_mul_i32 s45, s44, s18
        s_sub_u32 s45, s22, s45
        s_cmp_ge_u32 s45, s18
        s_cbranch_scc0 .Ldnm_split2
        s_add_u32 s44, s44, 1
        s_sub_u32 s45, s45, s18
.Ldnm_split2:
        s_lshl_b32 s23, s21, 4
        s_load_dwordx4 s[24:27], s[4:5], s23
        s_wait_kmcnt 0x0
        s_lshl_b32 s32, s44, 4
        s_cmp_ge_u32 s32, s27
        s_cbranch_scc1 .Ldnm_end
        // the pass's tile of the operand layout: (first + n0) / 64
        s_add_u32 s56, s26, s32
        s_bfe_u32 s57, s56, 0x20004
        s_lshr_b32 s56, s56, 6
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 4, v1
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v117, 5, v0
        v_readfirstlane_b32 s52, v117
        s_mov_b32 s38, 0x03020100
        s_mov_b32 s39, 0x0c080604
        s_mov_b32 s40, 0xfdfeff00
        s_mov_b32 s41, 0xf4f8fafc
        s_mov_b32 s42, 0x04040404
        s_mov_b32 s55, 0x4b400000
        v_dual_mov_b32 v73, s55 :: v_dual_mov_b32 v74, s55
        v_dual_mov_b32 v75, s55 :: v_dual_mov_b32 v76, s55
        v_dual_mov_b32 v77, s55 :: v_dual_mov_b32 v78, s55
        v_dual_mov_b32 v79, s55 :: v_dual_mov_b32 v80, s55
        s_add_u32 s24, s24, s6
        s_addc_u32 s25, s25, s7
        s_lshr_b32 s28, s17, 5
        // the wave's row tile: group 8 rb + w, none past the plane's groups
        s_lshl_b32 s43, s45, 3
        s_add_u32 s43, s43, s52
        s_add_u32 s105, s16, 15
        s_lshr_b32 s105, s105, 4
        s_cmp_ge_u32 s43, s105
        s_cbranch_scc1 .Ldnm_end
        s_mul_i32 s23, s28, 272
        s_mul_i32 s23, s23, s43
        v_lshlrev_b32 v117, 6, v2
        v_lshl_add_u32 v4, v3, 2, v117
        v_add_nc_u32 v4, s23, v4
        v_lshlrev_b32 v117, 3, v2
        v_add_nc_u32 v5, 256, v117
        v_add_nc_u32 v5, s23, v5
        // a one-tile pass reads its token tile tt0 of the layout's four
        s_lshl_b32 s53, s57, 4
        v_lshl_add_u32 v6, v1, 6, s53
        s_lshl_b32 s53, s57, 2
        s_wait_alu 0xfffe
        v_lshl_add_u32 v7, v3, 4, s53
        s_mov_b64 s[34:35], s[24:25]
        s_mul_i32 s23, s56, s28
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, 2048
        s_wait_alu 0xfffe
        s_add_u32 s46, s8, s23
        s_addc_u32 s47, s9, 0
        s_mul_i32 s23, s56, s28
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, 256
        s_wait_alu 0xfffe
        s_add_u32 s48, s10, s23
        s_addc_u32 s49, s11, 0
        global_load_dword v8, v4, s[34:35] offset:0
        global_load_dword v9, v4, s[34:35] offset:128
        global_load_dwordx2 v[10:11], v5, s[34:35]
        global_load_dwordx4 v[12:15], v6, s[46:47] offset:0
        global_load_dword v28, v7, s[48:49]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s46, s46, 2048
        s_addc_u32 s47, s47, 0
        s_add_u32 s48, s48, 256
        s_addc_u32 s49, s49, 0
        s_mov_b32 s54, 0
        v_mov_b32 v127, 0
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        // the wave's stash: 4 KiB of the group segment, a register every 128 bytes
        s_mul_i32 s23, s52, 4096
        v_lshlrev_b32 v68, 2, v1
        s_wait_alu 0xfffe
        v_add_nc_u32 v68, s23, v68
        s_mov_b32 s31, 0
        s_mov_b32 s50, 0
.Ldnm_check:
        s_cmp_ge_u32 s31, 8
        s_cbranch_scc1 .Ldnm_walked
        s_add_u32 s51, s31, 1
        s_mul_i32 s51, s51, s28
        s_lshr_b32 s51, s51, 3
        s_cmp_eq_u32 s51, s50
        s_cbranch_scc0 .Ldnm_next
        s_cmp_eq_u32 s31, 0
        s_cbranch_scc1 .Ldnm_fold0
        s_cmp_eq_u32 s31, 1
        s_cbranch_scc1 .Ldnm_fold1
        s_cmp_eq_u32 s31, 2
        s_cbranch_scc1 .Ldnm_fold2
        s_cmp_eq_u32 s31, 3
        s_cbranch_scc1 .Ldnm_fold3
        s_cmp_eq_u32 s31, 4
        s_cbranch_scc1 .Ldnm_fold4
        s_cmp_eq_u32 s31, 5
        s_cbranch_scc1 .Ldnm_fold5
        s_cmp_eq_u32 s31, 6
        s_cbranch_scc1 .Ldnm_fold6
        s_cmp_eq_u32 s31, 7
        s_cbranch_scc1 .Ldnm_fold7
.Ldnm_fold0:
        v_dual_mov_b32 v135, v127 :: v_dual_mov_b32 v136, v128
        v_dual_mov_b32 v137, v129 :: v_dual_mov_b32 v138, v130
        v_dual_mov_b32 v139, v131 :: v_dual_mov_b32 v140, v132
        v_dual_mov_b32 v141, v133 :: v_dual_mov_b32 v142, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
.Ldnm_fold1:
        v_dual_add_f32 v135, v135, v127 :: v_dual_add_f32 v136, v136, v128
        v_dual_add_f32 v137, v137, v129 :: v_dual_add_f32 v138, v138, v130
        v_dual_add_f32 v139, v139, v131 :: v_dual_add_f32 v140, v140, v132
        v_dual_add_f32 v141, v141, v133 :: v_dual_add_f32 v142, v142, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
.Ldnm_fold2:
        v_dual_mov_b32 v143, v127 :: v_dual_mov_b32 v144, v128
        v_dual_mov_b32 v145, v129 :: v_dual_mov_b32 v146, v130
        v_dual_mov_b32 v147, v131 :: v_dual_mov_b32 v148, v132
        v_dual_mov_b32 v149, v133 :: v_dual_mov_b32 v150, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
.Ldnm_fold3:
        v_dual_add_f32 v143, v143, v127 :: v_dual_add_f32 v144, v144, v128
        v_dual_add_f32 v145, v145, v129 :: v_dual_add_f32 v146, v146, v130
        v_dual_add_f32 v147, v147, v131 :: v_dual_add_f32 v148, v148, v132
        v_dual_add_f32 v149, v149, v133 :: v_dual_add_f32 v150, v150, v134
        v_dual_add_f32 v135, v135, v143 :: v_dual_add_f32 v136, v136, v144
        v_dual_add_f32 v137, v137, v145 :: v_dual_add_f32 v138, v138, v146
        v_dual_add_f32 v139, v139, v147 :: v_dual_add_f32 v140, v140, v148
        v_dual_add_f32 v141, v141, v149 :: v_dual_add_f32 v142, v142, v150
        ds_store_b32 v68, v135 offset:0
        ds_store_b32 v68, v136 offset:128
        ds_store_b32 v68, v137 offset:256
        ds_store_b32 v68, v138 offset:384
        ds_store_b32 v68, v139 offset:512
        ds_store_b32 v68, v140 offset:640
        ds_store_b32 v68, v141 offset:768
        ds_store_b32 v68, v142 offset:896
        s_wait_dscnt 0x0
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
.Ldnm_fold4:
        v_dual_mov_b32 v143, v127 :: v_dual_mov_b32 v144, v128
        v_dual_mov_b32 v145, v129 :: v_dual_mov_b32 v146, v130
        v_dual_mov_b32 v147, v131 :: v_dual_mov_b32 v148, v132
        v_dual_mov_b32 v149, v133 :: v_dual_mov_b32 v150, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
.Ldnm_fold5:
        v_dual_add_f32 v143, v143, v127 :: v_dual_add_f32 v144, v144, v128
        v_dual_add_f32 v145, v145, v129 :: v_dual_add_f32 v146, v146, v130
        v_dual_add_f32 v147, v147, v131 :: v_dual_add_f32 v148, v148, v132
        v_dual_add_f32 v149, v149, v133 :: v_dual_add_f32 v150, v150, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
.Ldnm_fold6:
        v_dual_mov_b32 v135, v127 :: v_dual_mov_b32 v136, v128
        v_dual_mov_b32 v137, v129 :: v_dual_mov_b32 v138, v130
        v_dual_mov_b32 v139, v131 :: v_dual_mov_b32 v140, v132
        v_dual_mov_b32 v141, v133 :: v_dual_mov_b32 v142, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
.Ldnm_fold7:
        v_dual_add_f32 v135, v135, v127 :: v_dual_add_f32 v136, v136, v128
        v_dual_add_f32 v137, v137, v129 :: v_dual_add_f32 v138, v138, v130
        v_dual_add_f32 v139, v139, v131 :: v_dual_add_f32 v140, v140, v132
        v_dual_add_f32 v141, v141, v133 :: v_dual_add_f32 v142, v142, v134
        v_dual_add_f32 v143, v143, v135 :: v_dual_add_f32 v144, v144, v136
        v_dual_add_f32 v145, v145, v137 :: v_dual_add_f32 v146, v146, v138
        v_dual_add_f32 v147, v147, v139 :: v_dual_add_f32 v148, v148, v140
        v_dual_add_f32 v149, v149, v141 :: v_dual_add_f32 v150, v150, v142
        ds_load_b32 v135, v68 offset:0
        ds_load_b32 v136, v68 offset:128
        ds_load_b32 v137, v68 offset:256
        ds_load_b32 v138, v68 offset:384
        ds_load_b32 v139, v68 offset:512
        ds_load_b32 v140, v68 offset:640
        ds_load_b32 v141, v68 offset:768
        ds_load_b32 v142, v68 offset:896
        s_wait_dscnt 0x0
        v_dual_add_f32 v135, v135, v143 :: v_dual_add_f32 v136, v136, v144
        v_dual_add_f32 v137, v137, v145 :: v_dual_add_f32 v138, v138, v146
        v_dual_add_f32 v139, v139, v147 :: v_dual_add_f32 v140, v140, v148
        v_dual_add_f32 v141, v141, v149 :: v_dual_add_f32 v142, v142, v150
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Ldnm_check
        // the next block, from the bank its operands were loaded into
.Ldnm_next:
        s_cmp_ge_u32 s50, s28
        s_cbranch_scc1 .Ldnm_walked
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s54, 0
        s_cbranch_scc0 .Ldnm_block1
.Ldnm_block0:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Ldnm_ahead0
        global_load_dword v32, v4, s[34:35] offset:0
        global_load_dword v33, v4, s[34:35] offset:128
        global_load_dwordx2 v[34:35], v5, s[34:35]
        global_load_dwordx4 v[36:39], v6, s[46:47] offset:0
        global_load_dword v52, v7, s[48:49]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s46, s46, 2048
        s_addc_u32 s47, s47, 0
        s_add_u32 s48, s48, 256
        s_addc_u32 s49, s49, 0
        s_wait_loadcnt 0x5
        s_branch .Ldnm_ready0
.Ldnm_ahead0:
        s_wait_loadcnt 0x0
.Ldnm_ready0:
        v_and_b32 v113, 0x07070707, v8
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v8
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v56, v115, v114, v116
        v_lshrrev_b32 v116, 4, v8
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v8
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v57, v115, v114, v116
        v_and_b32 v113, 0x07070707, v9
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v9
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v58, v115, v114, v116
        v_lshrrev_b32 v116, 4, v9
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v9
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v59, v115, v114, v116
        v_bfe_u32 v117, v10, 0, 8
        v_ldexp_f32 v60, 0x00200000, v117
        v_bfe_u32 v118, v10, 8, 8
        v_ldexp_f32 v61, 0x00200000, v118
        v_bfe_u32 v117, v10, 16, 8
        v_ldexp_f32 v62, 0x00200000, v117
        v_bfe_u32 v118, v10, 24, 8
        v_ldexp_f32 v63, 0x00200000, v118
        v_bfe_u32 v117, v11, 0, 8
        v_ldexp_f32 v64, 0x00200000, v117
        v_bfe_u32 v118, v11, 8, 8
        v_ldexp_f32 v65, 0x00200000, v118
        v_bfe_u32 v117, v11, 16, 8
        v_ldexp_f32 v66, 0x00200000, v117
        v_bfe_u32 v118, v11, 24, 8
        v_ldexp_f32 v67, 0x00200000, v118
        v_mov_b32 v69, v28
        v_wmma_i32_16x16x16_iu8 v[81:88], v[56:57], v[12:13], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[81:88], v[58:59], v[14:15], v[81:88] neg_lo:[1,1,0]
        v_dual_subrev_f32 v81, s55, v81 :: v_dual_subrev_f32 v82, s55, v82
        v_dual_subrev_f32 v83, s55, v83 :: v_dual_subrev_f32 v84, s55, v84
        v_dual_subrev_f32 v85, s55, v85 :: v_dual_subrev_f32 v86, s55, v86
        v_dual_subrev_f32 v87, s55, v87 :: v_dual_subrev_f32 v88, s55, v88
        v_dual_mul_f32 v119, v60, v28 :: v_dual_mul_f32 v120, v61, v69
        v_dual_mul_f32 v121, v62, v28 :: v_dual_mul_f32 v122, v63, v69
        v_dual_mul_f32 v123, v64, v28 :: v_dual_mul_f32 v124, v65, v69
        v_dual_mul_f32 v125, v66, v28 :: v_dual_mul_f32 v126, v67, v69
        v_dual_mul_f32 v81, v81, v119 :: v_dual_mul_f32 v82, v82, v120
        v_dual_mul_f32 v83, v83, v121 :: v_dual_mul_f32 v84, v84, v122
        v_dual_mul_f32 v85, v85, v123 :: v_dual_mul_f32 v86, v86, v124
        v_dual_mul_f32 v87, v87, v125 :: v_dual_mul_f32 v88, v88, v126
        v_dual_add_f32 v127, v127, v81 :: v_dual_add_f32 v128, v128, v82
        v_dual_add_f32 v129, v129, v83 :: v_dual_add_f32 v130, v130, v84
        v_dual_add_f32 v131, v131, v85 :: v_dual_add_f32 v132, v132, v86
        v_dual_add_f32 v133, v133, v87 :: v_dual_add_f32 v134, v134, v88
        s_add_u32 s50, s50, 1
        s_mov_b32 s54, 1
        s_branch .Ldnm_check
.Ldnm_block1:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Ldnm_ahead1
        global_load_dword v8, v4, s[34:35] offset:0
        global_load_dword v9, v4, s[34:35] offset:128
        global_load_dwordx2 v[10:11], v5, s[34:35]
        global_load_dwordx4 v[12:15], v6, s[46:47] offset:0
        global_load_dword v28, v7, s[48:49]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s46, s46, 2048
        s_addc_u32 s47, s47, 0
        s_add_u32 s48, s48, 256
        s_addc_u32 s49, s49, 0
        s_wait_loadcnt 0x5
        s_branch .Ldnm_ready1
.Ldnm_ahead1:
        s_wait_loadcnt 0x0
.Ldnm_ready1:
        v_and_b32 v113, 0x07070707, v32
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v32
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v56, v115, v114, v116
        v_lshrrev_b32 v116, 4, v32
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v32
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v57, v115, v114, v116
        v_and_b32 v113, 0x07070707, v33
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 1, v33
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v58, v115, v114, v116
        v_lshrrev_b32 v116, 4, v33
        v_and_b32 v113, 0x07070707, v116
        v_perm_b32 v114, s39, s38, v113
        v_perm_b32 v115, s41, s40, v113
        v_lshrrev_b32 v116, 5, v33
        v_and_or_b32 v116, v116, s42, 0x03020100
        v_perm_b32 v59, v115, v114, v116
        v_bfe_u32 v117, v34, 0, 8
        v_ldexp_f32 v60, 0x00200000, v117
        v_bfe_u32 v118, v34, 8, 8
        v_ldexp_f32 v61, 0x00200000, v118
        v_bfe_u32 v117, v34, 16, 8
        v_ldexp_f32 v62, 0x00200000, v117
        v_bfe_u32 v118, v34, 24, 8
        v_ldexp_f32 v63, 0x00200000, v118
        v_bfe_u32 v117, v35, 0, 8
        v_ldexp_f32 v64, 0x00200000, v117
        v_bfe_u32 v118, v35, 8, 8
        v_ldexp_f32 v65, 0x00200000, v118
        v_bfe_u32 v117, v35, 16, 8
        v_ldexp_f32 v66, 0x00200000, v117
        v_bfe_u32 v118, v35, 24, 8
        v_ldexp_f32 v67, 0x00200000, v118
        v_mov_b32 v69, v52
        v_wmma_i32_16x16x16_iu8 v[81:88], v[56:57], v[36:37], v[73:80] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[81:88], v[58:59], v[38:39], v[81:88] neg_lo:[1,1,0]
        v_dual_subrev_f32 v81, s55, v81 :: v_dual_subrev_f32 v82, s55, v82
        v_dual_subrev_f32 v83, s55, v83 :: v_dual_subrev_f32 v84, s55, v84
        v_dual_subrev_f32 v85, s55, v85 :: v_dual_subrev_f32 v86, s55, v86
        v_dual_subrev_f32 v87, s55, v87 :: v_dual_subrev_f32 v88, s55, v88
        v_dual_mul_f32 v119, v60, v52 :: v_dual_mul_f32 v120, v61, v69
        v_dual_mul_f32 v121, v62, v52 :: v_dual_mul_f32 v122, v63, v69
        v_dual_mul_f32 v123, v64, v52 :: v_dual_mul_f32 v124, v65, v69
        v_dual_mul_f32 v125, v66, v52 :: v_dual_mul_f32 v126, v67, v69
        v_dual_mul_f32 v81, v81, v119 :: v_dual_mul_f32 v82, v82, v120
        v_dual_mul_f32 v83, v83, v121 :: v_dual_mul_f32 v84, v84, v122
        v_dual_mul_f32 v85, v85, v123 :: v_dual_mul_f32 v86, v86, v124
        v_dual_mul_f32 v87, v87, v125 :: v_dual_mul_f32 v88, v88, v126
        v_dual_add_f32 v127, v127, v81 :: v_dual_add_f32 v128, v128, v82
        v_dual_add_f32 v129, v129, v83 :: v_dual_add_f32 v130, v130, v84
        v_dual_add_f32 v131, v131, v85 :: v_dual_add_f32 v132, v132, v86
        v_dual_add_f32 v133, v133, v87 :: v_dual_add_f32 v134, v134, v88
        s_add_u32 s50, s50, 1
        s_mov_b32 s54, 0
        s_branch .Ldnm_check
.Ldnm_walked:
        // y[pair][row] for the lane's tokens and its eight rows 16 g + 8 h + r
        s_lshl_b32 s43, s43, 4
        v_add_nc_u32 v117, s32, v3
        // a token past the slot's rows writes nothing
        v_cmp_gt_u32 s53, s27, v117
        v_add_nc_u32 v117, s26, v117
        v_mul_lo_u32 v117, v117, s16
        s_wait_alu 0xfffe
        v_lshl_add_u32 v118, v2, 3, s43
        v_cmp_u_f32 vcc_lo, v135, v135
        v_cndmask_b32_e64 v135, v135, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 0, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v135, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v136, v136
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v136, v136, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 1, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v136, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v137, v137
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v137, v137, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 2, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v137, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v138, v138
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v138, v138, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 3, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v138, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v139, v139
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 4, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v139, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v140, v140
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v140, v140, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 5, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v140, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v141, v141
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v141, v141, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 6, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v141, s[12:13]
        s_mov_b32 exec_lo, s105
        v_cmp_u_f32 vcc_lo, v142, v142
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v142, v142, 0x7fc00000, vcc_lo
        v_add_nc_u32 v113, 7, v118
        v_cmp_gt_u32 vcc_lo, s16, v113
        s_and_b32 vcc_lo, vcc_lo, s53
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s105, vcc_lo
        v_add_nc_u32 v113, v117, v113
        v_lshlrev_b32 v113, 2, v113
        global_store_dword v113, v142, s[12:13]
        s_mov_b32 exec_lo, s105
.Ldnm_end:
        s_endpgm
