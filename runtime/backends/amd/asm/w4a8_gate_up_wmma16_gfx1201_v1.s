// =============================================================================
// File: w4a8_gate_up_wmma16_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 expert gate-and-up product on the matrix unit (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations in the operand layout, each block's integer exact on v_wmma_i32_16x16x16_iu8 from an accumulator of 1.5 * 2^23, f32(f32(I) * f32(d * s)) dual-issued and added in eight canonical pieces in ascending block order, folded by the balanced tree as they end, a = f32(silu(g) * u) and Q8B32(a) into the operand layout; a row's bits are the vector program's; denormals kept, nothing fused.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_gate_up_wmma16_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] slots, s[6:7] (unused), s[8:9] x codes and s[10:11] x scales in the operand layout,
        // s[12:13] a codes, s[14:15] a scales (operand layout), s16 H, s17 I, s18 I/32, s19 its magic,
        // s2 I/32 passes, s3 its magic
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx2 s[2:3], s[0:1], 0x40
        s_wait_kmcnt 0x0
        s_mov_b32 s20, ttmp9
        s_mul_hi_u32 s21, s20, s3
        s_mul_i32 s22, s21, s2
        s_sub_u32 s22, s20, s22
        s_cmp_ge_u32 s22, s2
        s_cbranch_scc0 .Lgum_split
        s_add_u32 s21, s21, 1
        s_sub_u32 s22, s22, s2
.Lgum_split:
        s_mul_hi_u32 s44, s22, s19
        s_mul_i32 s45, s44, s18
        s_sub_u32 s45, s22, s45
        s_cmp_ge_u32 s45, s18
        s_cbranch_scc0 .Lgum_split2
        s_add_u32 s44, s44, 1
        s_sub_u32 s45, s45, s18
.Lgum_split2:
        s_lshl_b32 s23, s21, 4
        s_load_dwordx4 s[24:27], s[4:5], s23
        s_wait_kmcnt 0x0
        s_lshl_b32 s32, s44, 4
        s_cmp_ge_u32 s32, s27
        s_cbranch_scc1 .Lgum_end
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
        s_lshr_b32 s28, s16, 5
        // the wave's row tile: gate groups 2 ab + w (w < 2), up groups I/16 + 2 ab + w - 2
        s_lshl_b32 s43, s45, 1
        s_and_b32 s105, s52, 1
        s_add_u32 s43, s43, s105
        s_cmp_ge_u32 s52, 2
        s_cbranch_scc0 .Lgum_gate
        s_lshr_b32 s105, s17, 4
        s_add_u32 s43, s43, s105
.Lgum_gate:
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
.Lgum_check:
        s_cmp_ge_u32 s31, 8
        s_cbranch_scc1 .Lgum_walked
        s_add_u32 s51, s31, 1
        s_mul_i32 s51, s51, s28
        s_lshr_b32 s51, s51, 3
        s_cmp_eq_u32 s51, s50
        s_cbranch_scc0 .Lgum_next
        s_cmp_eq_u32 s31, 0
        s_cbranch_scc1 .Lgum_fold0
        s_cmp_eq_u32 s31, 1
        s_cbranch_scc1 .Lgum_fold1
        s_cmp_eq_u32 s31, 2
        s_cbranch_scc1 .Lgum_fold2
        s_cmp_eq_u32 s31, 3
        s_cbranch_scc1 .Lgum_fold3
        s_cmp_eq_u32 s31, 4
        s_cbranch_scc1 .Lgum_fold4
        s_cmp_eq_u32 s31, 5
        s_cbranch_scc1 .Lgum_fold5
        s_cmp_eq_u32 s31, 6
        s_cbranch_scc1 .Lgum_fold6
        s_cmp_eq_u32 s31, 7
        s_cbranch_scc1 .Lgum_fold7
.Lgum_fold0:
        v_dual_mov_b32 v135, v127 :: v_dual_mov_b32 v136, v128
        v_dual_mov_b32 v137, v129 :: v_dual_mov_b32 v138, v130
        v_dual_mov_b32 v139, v131 :: v_dual_mov_b32 v140, v132
        v_dual_mov_b32 v141, v133 :: v_dual_mov_b32 v142, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Lgum_check
.Lgum_fold1:
        v_dual_add_f32 v135, v135, v127 :: v_dual_add_f32 v136, v136, v128
        v_dual_add_f32 v137, v137, v129 :: v_dual_add_f32 v138, v138, v130
        v_dual_add_f32 v139, v139, v131 :: v_dual_add_f32 v140, v140, v132
        v_dual_add_f32 v141, v141, v133 :: v_dual_add_f32 v142, v142, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Lgum_check
.Lgum_fold2:
        v_dual_mov_b32 v143, v127 :: v_dual_mov_b32 v144, v128
        v_dual_mov_b32 v145, v129 :: v_dual_mov_b32 v146, v130
        v_dual_mov_b32 v147, v131 :: v_dual_mov_b32 v148, v132
        v_dual_mov_b32 v149, v133 :: v_dual_mov_b32 v150, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Lgum_check
.Lgum_fold3:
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
        s_branch .Lgum_check
.Lgum_fold4:
        v_dual_mov_b32 v143, v127 :: v_dual_mov_b32 v144, v128
        v_dual_mov_b32 v145, v129 :: v_dual_mov_b32 v146, v130
        v_dual_mov_b32 v147, v131 :: v_dual_mov_b32 v148, v132
        v_dual_mov_b32 v149, v133 :: v_dual_mov_b32 v150, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Lgum_check
.Lgum_fold5:
        v_dual_add_f32 v143, v143, v127 :: v_dual_add_f32 v144, v144, v128
        v_dual_add_f32 v145, v145, v129 :: v_dual_add_f32 v146, v146, v130
        v_dual_add_f32 v147, v147, v131 :: v_dual_add_f32 v148, v148, v132
        v_dual_add_f32 v149, v149, v133 :: v_dual_add_f32 v150, v150, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Lgum_check
.Lgum_fold6:
        v_dual_mov_b32 v135, v127 :: v_dual_mov_b32 v136, v128
        v_dual_mov_b32 v137, v129 :: v_dual_mov_b32 v138, v130
        v_dual_mov_b32 v139, v131 :: v_dual_mov_b32 v140, v132
        v_dual_mov_b32 v141, v133 :: v_dual_mov_b32 v142, v134
        v_dual_mov_b32 v127, 0 :: v_dual_mov_b32 v128, 0
        v_dual_mov_b32 v129, 0 :: v_dual_mov_b32 v130, 0
        v_dual_mov_b32 v131, 0 :: v_dual_mov_b32 v132, 0
        v_dual_mov_b32 v133, 0 :: v_dual_mov_b32 v134, 0
        s_add_u32 s31, s31, 1
        s_branch .Lgum_check
.Lgum_fold7:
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
        s_branch .Lgum_check
        // the next block, from the bank its operands were loaded into
.Lgum_next:
        s_cmp_ge_u32 s50, s28
        s_cbranch_scc1 .Lgum_walked
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s54, 0
        s_cbranch_scc0 .Lgum_block1
.Lgum_block0:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Lgum_ahead0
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
        s_branch .Lgum_ready0
.Lgum_ahead0:
        s_wait_loadcnt 0x0
.Lgum_ready0:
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
        s_branch .Lgum_check
.Lgum_block1:
        s_add_u32 s23, s50, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s28
        s_cbranch_scc1 .Lgum_ahead1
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
        s_branch .Lgum_ready1
.Lgum_ahead1:
        s_wait_loadcnt 0x0
.Lgum_ready1:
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
        s_branch .Lgum_check
.Lgum_walked:
        // every wave has read its stash back before the stashes become the exchange
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the lane's element (tile q, register r): token 16 q + row, j = 16 (w % 2) + 8 h + r
        v_lshlrev_b32 v117, 5, v3
        s_and_b32 s23, s52, 1
        s_wait_alu 0xfffe
        s_lshl_b32 s23, s23, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v117, s23, v117
        v_lshl_add_u32 v117, v2, 3, v117
        v_lshlrev_b32 v117, 2, v117
        // the up waves hand their outputs to the gate waves
        s_cmp_lt_u32 s52, 2
        s_cbranch_scc1 .Lgum_handed
        ds_store_b32 v117, v135 offset:0
        ds_store_b32 v117, v136 offset:4
        ds_store_b32 v117, v137 offset:8
        ds_store_b32 v117, v138 offset:12
        ds_store_b32 v117, v139 offset:16
        ds_store_b32 v117, v140 offset:20
        ds_store_b32 v117, v141 offset:24
        ds_store_b32 v117, v142 offset:28
.Lgum_handed:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_cmp_lt_u32 s52, 2
        s_cbranch_scc0 .Lgum_gated
        // a = f32(silu(g) * u), a NaN canonical, into [token][j]
        s_mov_b32 s100, 0x3f31725d
        s_mov_b32 s101, 0x3e75edb4
        s_mov_b32 s102, 0x3d648e33
        s_mov_b32 s103, 0x3c13bcbc
        s_mov_b32 s104, 0x3af4ba64
        ds_load_b32 v127, v117 offset:0
        ds_load_b32 v128, v117 offset:4
        ds_load_b32 v129, v117 offset:8
        ds_load_b32 v130, v117 offset:12
        ds_load_b32 v131, v117 offset:16
        ds_load_b32 v132, v117 offset:20
        ds_load_b32 v133, v117 offset:24
        ds_load_b32 v134, v117 offset:28
        s_wait_dscnt 0x0
        v_mul_f32 v143, 0xbfb8aa3b, v135
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v135
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v135, v148, v135
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v135, v149, v148, v135
        v_cmp_u_f32 vcc_lo, v135, v135
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v135, v135, 0x7fc00000, vcc_lo
        v_mul_f32 v135, v135, v127
        v_cmp_u_f32 vcc_lo, v135, v135
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v135, v135, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v135 offset:2048
        v_mul_f32 v143, 0xbfb8aa3b, v136
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v136
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v136, v148, v136
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v136, v149, v148, v136
        v_cmp_u_f32 vcc_lo, v136, v136
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v136, v136, 0x7fc00000, vcc_lo
        v_mul_f32 v136, v136, v128
        v_cmp_u_f32 vcc_lo, v136, v136
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v136, v136, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v136 offset:2052
        v_mul_f32 v143, 0xbfb8aa3b, v137
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v137
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v137, v148, v137
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v137, v149, v148, v137
        v_cmp_u_f32 vcc_lo, v137, v137
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v137, v137, 0x7fc00000, vcc_lo
        v_mul_f32 v137, v137, v129
        v_cmp_u_f32 vcc_lo, v137, v137
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v137, v137, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v137 offset:2056
        v_mul_f32 v143, 0xbfb8aa3b, v138
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v138
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v138, v148, v138
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v138, v149, v148, v138
        v_cmp_u_f32 vcc_lo, v138, v138
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v138, v138, 0x7fc00000, vcc_lo
        v_mul_f32 v138, v138, v130
        v_cmp_u_f32 vcc_lo, v138, v138
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v138, v138, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v138 offset:2060
        v_mul_f32 v143, 0xbfb8aa3b, v139
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v139
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v139, v148, v139
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v139, v149, v148, v139
        v_cmp_u_f32 vcc_lo, v139, v139
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        v_mul_f32 v139, v139, v131
        v_cmp_u_f32 vcc_lo, v139, v139
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v139 offset:2064
        v_mul_f32 v143, 0xbfb8aa3b, v140
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v140
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v140, v148, v140
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v140, v149, v148, v140
        v_cmp_u_f32 vcc_lo, v140, v140
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v140, v140, 0x7fc00000, vcc_lo
        v_mul_f32 v140, v140, v132
        v_cmp_u_f32 vcc_lo, v140, v140
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v140, v140, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v140 offset:2068
        v_mul_f32 v143, 0xbfb8aa3b, v141
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v141
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v141, v148, v141
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v141, v149, v148, v141
        v_cmp_u_f32 vcc_lo, v141, v141
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v141, v141, 0x7fc00000, vcc_lo
        v_mul_f32 v141, v141, v133
        v_cmp_u_f32 vcc_lo, v141, v141
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v141, v141, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v141 offset:2072
        v_mul_f32 v143, 0xbfb8aa3b, v142
        v_floor_f32 v144, v143
        v_sub_f32 v145, v143, v144
        v_fma_f32 v146, s104, v145, s103
        v_fma_f32 v146, v146, v145, s102
        v_fma_f32 v146, v146, v145, s101
        v_fma_f32 v146, v146, v145, s100
        v_fma_f32 v146, v146, v145, 1.0
        v_cvt_i32_f32 v144, v144
        v_ldexp_f32 v147, v146, v144
        v_cmp_le_f32 vcc_lo, 0x43000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0x7f800000, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0xc2000000, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v147, v147, 0, vcc_lo
        v_add_f32 v148, 1.0, v147
        v_div_scale_f32 v149, null, v148, v148, v142
        v_rcp_f32 v150, v149
        v_xor_b32 v149, 0x80000000, v149
        v_fma_f32 v151, v149, v150, 1.0
        v_fmac_f32 v150, v151, v150
        v_div_scale_f32 v151, vcc_lo, v142, v148, v142
        v_mul_f32 v152, v151, v150
        v_fma_f32 v153, v149, v152, v151
        v_fmac_f32 v152, v153, v150
        v_fmac_f32 v151, v149, v152
        s_wait_alu 0xfffd
        v_div_fmas_f32 v149, v151, v150, v152
        v_div_fixup_f32 v142, v149, v148, v142
        v_cmp_u_f32 vcc_lo, v142, v142
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v142, v142, 0x7fc00000, vcc_lo
        v_mul_f32 v142, v142, v134
        v_cmp_u_f32 vcc_lo, v142, v142
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v142, v142, 0x7fc00000, vcc_lo
        ds_store_b32 v117, v142 offset:2076
.Lgum_gated:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // lane n of wave w quantizes the pass's token 32 w + n's 32 values of a
        s_cmp_lt_u32 s52, 1
        s_cbranch_scc0 .Lgum_end
        s_lshl_b32 s23, s52, 5
        s_wait_alu 0xfffe
        v_add_nc_u32 v117, s23, v1
        s_sub_u32 s23, s27, s32
        s_wait_alu 0xfffe
        s_min_u32 s23, s23, 16
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s23, v117
        s_and_saveexec_b32 s105, vcc_lo
        v_lshlrev_b32 v118, 7, v117
        ds_load_b128 v[127:130], v118 offset:2048
        ds_load_b128 v[131:134], v118 offset:2064
        ds_load_b128 v[135:138], v118 offset:2080
        ds_load_b128 v[139:142], v118 offset:2096
        ds_load_b128 v[143:146], v118 offset:2112
        ds_load_b128 v[147:150], v118 offset:2128
        ds_load_b128 v[151:154], v118 offset:2144
        ds_load_b128 v[155:158], v118 offset:2160
        s_wait_dscnt 0x0
        // m: the largest magnitude pattern; every NaN pattern is above +inf's
        v_mov_b32 v159, 0
        v_and_b32 v160, 0x7fffffff, v127
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v128
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v129
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v130
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v131
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v132
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v133
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v134
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v135
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v136
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v137
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v138
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v139
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v140
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v141
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v142
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v143
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v144
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v145
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v146
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v147
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v148
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v149
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v150
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v151
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v152
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v153
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v154
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v155
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v156
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v157
        v_max_u32 v159, v159, v160
        v_and_b32 v160, 0x7fffffff, v158
        v_max_u32 v159, v159, v160
        v_mov_b32 v162, 0x42fe0000
        v_div_scale_f32 v164, null, v162, v162, v159
        v_rcp_f32 v165, v164
        v_xor_b32 v164, 0x80000000, v164
        v_fma_f32 v166, v164, v165, 1.0
        v_fmac_f32 v165, v166, v165
        v_div_scale_f32 v166, vcc_lo, v159, v162, v159
        v_mul_f32 v167, v166, v165
        v_fma_f32 v168, v164, v167, v166
        v_fmac_f32 v167, v168, v165
        v_fmac_f32 v166, v164, v167
        s_wait_alu 0xfffd
        v_div_fmas_f32 v164, v166, v165, v167
        v_div_fixup_f32 v163, v164, v162, v159
        v_div_scale_f32 v164, null, v159, v159, v162
        v_rcp_f32 v165, v164
        v_xor_b32 v164, 0x80000000, v164
        v_fma_f32 v166, v164, v165, 1.0
        v_fmac_f32 v165, v166, v165
        v_div_scale_f32 v166, vcc_lo, v162, v159, v162
        v_mul_f32 v167, v166, v165
        v_fma_f32 v168, v164, v167, v166
        v_fmac_f32 v167, v168, v165
        v_fmac_f32 v166, v164, v167
        s_wait_alu 0xfffd
        v_div_fmas_f32 v164, v166, v165, v167
        v_div_fixup_f32 v169, v164, v159, v162
        s_mov_b32 s60, 0xc2fe0000
        v_mul_f32 v127, v127, v169
        v_rndne_f32 v127, v127
        v_med3_num_f32 v127, v127, s60, 0x42fe0000
        v_cvt_i32_f32 v127, v127
        v_mul_f32 v128, v128, v169
        v_rndne_f32 v128, v128
        v_med3_num_f32 v128, v128, s60, 0x42fe0000
        v_cvt_i32_f32 v128, v128
        v_mul_f32 v129, v129, v169
        v_rndne_f32 v129, v129
        v_med3_num_f32 v129, v129, s60, 0x42fe0000
        v_cvt_i32_f32 v129, v129
        v_mul_f32 v130, v130, v169
        v_rndne_f32 v130, v130
        v_med3_num_f32 v130, v130, s60, 0x42fe0000
        v_cvt_i32_f32 v130, v130
        v_mul_f32 v131, v131, v169
        v_rndne_f32 v131, v131
        v_med3_num_f32 v131, v131, s60, 0x42fe0000
        v_cvt_i32_f32 v131, v131
        v_mul_f32 v132, v132, v169
        v_rndne_f32 v132, v132
        v_med3_num_f32 v132, v132, s60, 0x42fe0000
        v_cvt_i32_f32 v132, v132
        v_mul_f32 v133, v133, v169
        v_rndne_f32 v133, v133
        v_med3_num_f32 v133, v133, s60, 0x42fe0000
        v_cvt_i32_f32 v133, v133
        v_mul_f32 v134, v134, v169
        v_rndne_f32 v134, v134
        v_med3_num_f32 v134, v134, s60, 0x42fe0000
        v_cvt_i32_f32 v134, v134
        v_mul_f32 v135, v135, v169
        v_rndne_f32 v135, v135
        v_med3_num_f32 v135, v135, s60, 0x42fe0000
        v_cvt_i32_f32 v135, v135
        v_mul_f32 v136, v136, v169
        v_rndne_f32 v136, v136
        v_med3_num_f32 v136, v136, s60, 0x42fe0000
        v_cvt_i32_f32 v136, v136
        v_mul_f32 v137, v137, v169
        v_rndne_f32 v137, v137
        v_med3_num_f32 v137, v137, s60, 0x42fe0000
        v_cvt_i32_f32 v137, v137
        v_mul_f32 v138, v138, v169
        v_rndne_f32 v138, v138
        v_med3_num_f32 v138, v138, s60, 0x42fe0000
        v_cvt_i32_f32 v138, v138
        v_mul_f32 v139, v139, v169
        v_rndne_f32 v139, v139
        v_med3_num_f32 v139, v139, s60, 0x42fe0000
        v_cvt_i32_f32 v139, v139
        v_mul_f32 v140, v140, v169
        v_rndne_f32 v140, v140
        v_med3_num_f32 v140, v140, s60, 0x42fe0000
        v_cvt_i32_f32 v140, v140
        v_mul_f32 v141, v141, v169
        v_rndne_f32 v141, v141
        v_med3_num_f32 v141, v141, s60, 0x42fe0000
        v_cvt_i32_f32 v141, v141
        v_mul_f32 v142, v142, v169
        v_rndne_f32 v142, v142
        v_med3_num_f32 v142, v142, s60, 0x42fe0000
        v_cvt_i32_f32 v142, v142
        v_mul_f32 v143, v143, v169
        v_rndne_f32 v143, v143
        v_med3_num_f32 v143, v143, s60, 0x42fe0000
        v_cvt_i32_f32 v143, v143
        v_mul_f32 v144, v144, v169
        v_rndne_f32 v144, v144
        v_med3_num_f32 v144, v144, s60, 0x42fe0000
        v_cvt_i32_f32 v144, v144
        v_mul_f32 v145, v145, v169
        v_rndne_f32 v145, v145
        v_med3_num_f32 v145, v145, s60, 0x42fe0000
        v_cvt_i32_f32 v145, v145
        v_mul_f32 v146, v146, v169
        v_rndne_f32 v146, v146
        v_med3_num_f32 v146, v146, s60, 0x42fe0000
        v_cvt_i32_f32 v146, v146
        v_mul_f32 v147, v147, v169
        v_rndne_f32 v147, v147
        v_med3_num_f32 v147, v147, s60, 0x42fe0000
        v_cvt_i32_f32 v147, v147
        v_mul_f32 v148, v148, v169
        v_rndne_f32 v148, v148
        v_med3_num_f32 v148, v148, s60, 0x42fe0000
        v_cvt_i32_f32 v148, v148
        v_mul_f32 v149, v149, v169
        v_rndne_f32 v149, v149
        v_med3_num_f32 v149, v149, s60, 0x42fe0000
        v_cvt_i32_f32 v149, v149
        v_mul_f32 v150, v150, v169
        v_rndne_f32 v150, v150
        v_med3_num_f32 v150, v150, s60, 0x42fe0000
        v_cvt_i32_f32 v150, v150
        v_mul_f32 v151, v151, v169
        v_rndne_f32 v151, v151
        v_med3_num_f32 v151, v151, s60, 0x42fe0000
        v_cvt_i32_f32 v151, v151
        v_mul_f32 v152, v152, v169
        v_rndne_f32 v152, v152
        v_med3_num_f32 v152, v152, s60, 0x42fe0000
        v_cvt_i32_f32 v152, v152
        v_mul_f32 v153, v153, v169
        v_rndne_f32 v153, v153
        v_med3_num_f32 v153, v153, s60, 0x42fe0000
        v_cvt_i32_f32 v153, v153
        v_mul_f32 v154, v154, v169
        v_rndne_f32 v154, v154
        v_med3_num_f32 v154, v154, s60, 0x42fe0000
        v_cvt_i32_f32 v154, v154
        v_mul_f32 v155, v155, v169
        v_rndne_f32 v155, v155
        v_med3_num_f32 v155, v155, s60, 0x42fe0000
        v_cvt_i32_f32 v155, v155
        v_mul_f32 v156, v156, v169
        v_rndne_f32 v156, v156
        v_med3_num_f32 v156, v156, s60, 0x42fe0000
        v_cvt_i32_f32 v156, v156
        v_mul_f32 v157, v157, v169
        v_rndne_f32 v157, v157
        v_med3_num_f32 v157, v157, s60, 0x42fe0000
        v_cvt_i32_f32 v157, v157
        v_mul_f32 v158, v158, v169
        v_rndne_f32 v158, v158
        v_med3_num_f32 v158, v158, s60, 0x42fe0000
        v_cvt_i32_f32 v158, v158
        v_perm_b32 v170, v128, v127, 0x0c0c0400
        v_perm_b32 v171, v130, v129, 0x04000c0c
        v_or_b32 v172, v170, v171
        v_perm_b32 v170, v132, v131, 0x0c0c0400
        v_perm_b32 v171, v134, v133, 0x04000c0c
        v_or_b32 v173, v170, v171
        v_perm_b32 v170, v136, v135, 0x0c0c0400
        v_perm_b32 v171, v138, v137, 0x04000c0c
        v_or_b32 v174, v170, v171
        v_perm_b32 v170, v140, v139, 0x0c0c0400
        v_perm_b32 v171, v142, v141, 0x04000c0c
        v_or_b32 v175, v170, v171
        v_perm_b32 v170, v144, v143, 0x0c0c0400
        v_perm_b32 v171, v146, v145, 0x04000c0c
        v_or_b32 v176, v170, v171
        v_perm_b32 v170, v148, v147, 0x0c0c0400
        v_perm_b32 v171, v150, v149, 0x04000c0c
        v_or_b32 v177, v170, v171
        v_perm_b32 v170, v152, v151, 0x0c0c0400
        v_perm_b32 v171, v154, v153, 0x04000c0c
        v_or_b32 v178, v170, v171
        v_perm_b32 v170, v156, v155, 0x0c0c0400
        v_perm_b32 v171, v158, v157, 0x04000c0c
        v_or_b32 v179, v170, v171
        // a NaN or infinite block, and a block below 2^-100
        v_cmp_le_u32 vcc_lo, 0x7f800000, v159
        s_mov_b32 s61, vcc_lo
        v_cmp_gt_u32 vcc_lo, 0x0d800000, v159
        s_mov_b32 s62, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s63, s61, s62
        v_cndmask_b32_e64 v172, v172, 0, s63
        v_cndmask_b32_e64 v173, v173, 0, s63
        v_cndmask_b32_e64 v174, v174, 0, s63
        v_cndmask_b32_e64 v175, v175, 0, s63
        v_cndmask_b32_e64 v176, v176, 0, s63
        v_cndmask_b32_e64 v177, v177, 0, s63
        v_cndmask_b32_e64 v178, v178, 0, s63
        v_cndmask_b32_e64 v179, v179, 0, s63
        v_cndmask_b32_e64 v163, v163, 0, s62
        v_cndmask_b32_e64 v163, v163, 0x7fc00000, s61
        // into the operand layout of tile S_TILE, block ab: token n = 16 tt + row of the tile
        s_lshl_b32 s43, s57, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v117, s43, v117
        v_and_b32 v118, 15, v117
        v_lshrrev_b32 v117, 4, v117
        s_mul_i32 s23, s56, s18
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, s45
        // scale: ((tile AB + ab) 16 + row) 4 + tt, a word each
        s_wait_alu 0xfffe
        s_lshl_b32 s43, s23, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v119, s43, v118
        v_lshl_add_u32 v119, v119, 2, v117
        v_lshlrev_b32 v119, 2, v119
        global_store_dword v119, v163, s[14:15]
        // codes: ((tile AB + ab) 32 + 16 h + row) 64 + 16 tt + 8 s, eight bytes each (h, s)
        s_lshl_b32 s43, s23, 5
        s_wait_alu 0xfffe
        v_add_nc_u32 v119, s43, v118
        v_lshlrev_b32 v119, 6, v119
        v_lshl_add_u32 v119, v117, 4, v119
        global_store_dwordx2 v119, v[172:173], s[12:13] offset:0
        global_store_dwordx2 v119, v[174:175], s[12:13] offset:1024
        global_store_dwordx2 v119, v[176:177], s[12:13] offset:8
        global_store_dwordx2 v119, v[178:179], s[12:13] offset:1032
.Lgum_end:
        s_endpgm
