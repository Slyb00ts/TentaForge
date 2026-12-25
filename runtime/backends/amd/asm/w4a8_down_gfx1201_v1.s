// =============================================================================
// File: w4a8_down_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 expert down product (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations, each block's integer exact on v_dot4_i32_iu8, f32(f32(I) * f32(d * s)) added in eight canonical pieces in ascending block order, one wave a piece, and the balanced tree of the pieces; denormals kept, nothing fused, a NaN canonical.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_down_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] slots, s[6:7] the plane's offset in a unit, s[8:9] a codes,
        // s[10:11] a scales, s[12:13] y, s16 R, s17 K, s18 ceil(R/32), s19 its magic
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the slot and the block of rows this workgroup answers
        s_mov_b32 s20, ttmp9
        s_mul_hi_u32 s21, s20, s19
        s_mul_i32 s22, s21, s18
        s_sub_u32 s22, s20, s22
        s_cmp_ge_u32 s22, s18
        s_cbranch_scc0 .Ldn_split
        s_add_u32 s21, s21, 1
        s_sub_u32 s22, s22, s18
.Ldn_split:
        s_lshl_b32 s23, s21, 4
        s_load_dwordx4 s[24:27], s[4:5], s23
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s27, 0
        s_cbranch_scc1 .Ldn_end
        s_add_u32 s24, s24, s6
        s_addc_u32 s25, s25, s7
        // B blocks; this wave's piece floor(k B / 8) .. floor((k + 1) B / 8)
        s_lshr_b32 s28, s17, 5
        v_lshrrev_b32 v34, 5, v0
        v_readfirstlane_b32 s31, v34
        v_and_b32 v1, 31, v0
        s_mul_i32 s29, s31, s28
        s_lshr_b32 s29, s29, 3
        s_add_u32 s30, s31, 1
        s_mul_i32 s30, s30, s28
        s_lshr_b32 s30, s30, 3
        // the weight tables and the selector mask of the decode
        s_mov_b32 s38, 0x03020100
        s_mov_b32 s39, 0x0c080604
        s_mov_b32 s40, 0xfdfeff00
        s_mov_b32 s41, 0xf4f8fafc
        s_mov_b32 s42, 0x04040404
        // a lane's row: group 2 sub + lane / 16, row lane % 16 of it; a group is B tiles
        s_mul_i32 s23, s28, 272
        v_lshrrev_b32 v34, 4, v1
        s_lshl_b32 s43, s22, 1
        v_add_nc_u32 v34, s43, v34
        v_mul_lo_u32 v2, v34, s23
        v_and_b32 v35, 15, v1
        v_add_nc_u32 v4, v2, v35
        v_add_nc_u32 v4, 256, v4
        v_lshl_add_u32 v2, v35, 2, v2
        // a lane past the plane's R rows reads nothing and writes nothing
        s_lshl_b32 s43, s22, 5
        s_wait_alu 0xfffe
        v_add_nc_u32 v36, s43, v1
        v_cmp_gt_u32 vcc_lo, s16, v36
        s_and_saveexec_b32 s105, vcc_lo
        // this wave's piece sums go to [row][piece][group row] of the group segment
        s_mul_i32 s23, s31, 32
        s_wait_alu 0xfffe
        v_add_nc_u32 v76, s23, v1
        v_lshlrev_b32 v76, 2, v76
        s_mov_b32 s32, 0
.Ldn_pass:
        s_sub_u32 s33, s27, s32
        s_min_u32 s33, s33, 16
        // the pass's rows' activation indices, a row past the pass reading the first
        s_add_u32 s44, s26, s32
        s_add_u32 s45, s44, 1
        s_add_u32 s46, s44, 2
        s_add_u32 s47, s44, 3
        s_add_u32 s48, s44, 4
        s_add_u32 s49, s44, 5
        s_add_u32 s50, s44, 6
        s_add_u32 s51, s44, 7
        s_add_u32 s52, s44, 8
        s_add_u32 s53, s44, 9
        s_add_u32 s54, s44, 10
        s_add_u32 s55, s44, 11
        s_add_u32 s56, s44, 12
        s_add_u32 s57, s44, 13
        s_add_u32 s58, s44, 14
        s_add_u32 s59, s44, 15
        s_cmp_lt_u32 1, s33
        s_cselect_b32 s45, s45, s44
        s_cmp_lt_u32 2, s33
        s_cselect_b32 s46, s46, s44
        s_cmp_lt_u32 3, s33
        s_cselect_b32 s47, s47, s44
        s_cmp_lt_u32 4, s33
        s_cselect_b32 s48, s48, s44
        s_cmp_lt_u32 5, s33
        s_cselect_b32 s49, s49, s44
        s_cmp_lt_u32 6, s33
        s_cselect_b32 s50, s50, s44
        s_cmp_lt_u32 7, s33
        s_cselect_b32 s51, s51, s44
        s_cmp_lt_u32 8, s33
        s_cselect_b32 s52, s52, s44
        s_cmp_lt_u32 9, s33
        s_cselect_b32 s53, s53, s44
        s_cmp_lt_u32 10, s33
        s_cselect_b32 s54, s54, s44
        s_cmp_lt_u32 11, s33
        s_cselect_b32 s55, s55, s44
        s_cmp_lt_u32 12, s33
        s_cselect_b32 s56, s56, s44
        s_cmp_lt_u32 13, s33
        s_cselect_b32 s57, s57, s44
        s_cmp_lt_u32 14, s33
        s_cselect_b32 s58, s58, s44
        s_cmp_lt_u32 15, s33
        s_cselect_b32 s59, s59, s44
        s_mul_i32 s44, s44, s17
        s_mul_i32 s45, s45, s17
        s_mul_i32 s46, s46, s17
        s_mul_i32 s47, s47, s17
        s_mul_i32 s48, s48, s17
        s_mul_i32 s49, s49, s17
        s_mul_i32 s50, s50, s17
        s_mul_i32 s51, s51, s17
        s_mul_i32 s52, s52, s17
        s_mul_i32 s53, s53, s17
        s_mul_i32 s54, s54, s17
        s_mul_i32 s55, s55, s17
        s_mul_i32 s56, s56, s17
        s_mul_i32 s57, s57, s17
        s_mul_i32 s58, s58, s17
        s_mul_i32 s59, s59, s17
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        // the piece's blocks in ascending order, every sum from +0.0; the weights of the next
        // 2 blocks are in flight while a block is summed
        s_cmp_ge_u32 s29, s30
        s_cbranch_scc1 .Ldn_piece_done
        s_mov_b32 s36, s29
        s_mov_b32 s2, s29
        s_mul_i32 s23, s29, 272
        s_wait_alu 0xfffe
        s_add_u32 s34, s24, s23
        s_addc_u32 s35, s25, 0
        s_lshl_b32 s37, s29, 5
        s_cmp_ge_u32 s2, s30
        s_cbranch_scc1 .Ldn_issuedp0
        global_load_dword v80, v2, s[34:35] offset:0
        global_load_dword v81, v2, s[34:35] offset:64
        global_load_dword v82, v2, s[34:35] offset:128
        global_load_dword v83, v2, s[34:35] offset:192
        global_load_u8 v84, v4, s[34:35]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s2, s2, 1
.Ldn_issuedp0:
        s_cmp_ge_u32 s2, s30
        s_cbranch_scc1 .Ldn_issuedp1
        global_load_dword v85, v2, s[34:35] offset:0
        global_load_dword v86, v2, s[34:35] offset:64
        global_load_dword v87, v2, s[34:35] offset:128
        global_load_dword v88, v2, s[34:35] offset:192
        global_load_u8 v89, v4, s[34:35]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s2, s2, 1
.Ldn_issuedp1:
.Ldn_block0:
        s_cmp_ge_u32 s36, s30
        s_cbranch_scc1 .Ldn_piece_done
        s_cmp_ge_u32 s2, s30
        s_cbranch_scc1 .Ldn_issuedb0
        global_load_dword v90, v2, s[34:35] offset:0
        global_load_dword v91, v2, s[34:35] offset:64
        global_load_dword v92, v2, s[34:35] offset:128
        global_load_dword v93, v2, s[34:35] offset:192
        global_load_u8 v94, v4, s[34:35]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s2, s2, 1
.Ldn_issuedb0:
        // the first four rows' activations, while the weights arrive
        s_add_u32 s96, s44, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 1, s33
        s_cbranch_scc1 .Ldn_loaded0_0
        s_add_u32 s97, s45, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 2, s33
        s_cbranch_scc1 .Ldn_loaded0_0
        s_add_u32 s98, s46, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 3, s33
        s_cbranch_scc1 .Ldn_loaded0_0
        s_add_u32 s99, s47, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded0_0:
        // this block's weights: the blocks issued after it may still be in flight
        s_sub_u32 s23, s2, s36
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s23, 3
        s_cbranch_scc1 .Ldn_wait0_2
        s_cmp_eq_u32 s23, 2
        s_cbranch_scc1 .Ldn_wait0_1
        s_wait_loadcnt 0x0
        s_branch .Ldn_waited0
.Ldn_wait0_2:
        s_wait_loadcnt 0xa
        s_branch .Ldn_waited0
.Ldn_wait0_1:
        s_wait_loadcnt 0x5
        s_branch .Ldn_waited0
.Ldn_waited0:
        // s = 2^(e - 128), exact (e = 0 and 1 subnormal)
        v_add_nc_u32 v84, 0xffffff80, v84
        v_ldexp_f32 v16, 1.0, v84
        // each code dword into eight signed weights
        v_and_b32 v34, 0x07070707, v80
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v80
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v18, v36, v35, v37
        v_lshrrev_b32 v37, 4, v80
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v80
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v19, v36, v35, v37
        v_and_b32 v34, 0x07070707, v81
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v81
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v20, v36, v35, v37
        v_lshrrev_b32 v37, 4, v81
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v81
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v21, v36, v35, v37
        v_and_b32 v34, 0x07070707, v82
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v82
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v22, v36, v35, v37
        v_lshrrev_b32 v37, 4, v82
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v82
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v23, v36, v35, v37
        v_and_b32 v34, 0x07070707, v83
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v83
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v24, v36, v35, v37
        v_lshrrev_b32 v37, 4, v83
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v83
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v25, v36, v35, v37
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v44, v44, v40
        s_cmp_ge_u32 1, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v45, v45, v40
        s_cmp_ge_u32 2, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v46, v46, v40
        s_cmp_ge_u32 3, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v47, v47, v40
        s_cmp_ge_u32 4, s33
        s_cbranch_scc1 .Ldn_rows_done0
        s_add_u32 s96, s48, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 5, s33
        s_cbranch_scc1 .Ldn_loaded0_1
        s_add_u32 s97, s49, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 6, s33
        s_cbranch_scc1 .Ldn_loaded0_1
        s_add_u32 s98, s50, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 7, s33
        s_cbranch_scc1 .Ldn_loaded0_1
        s_add_u32 s99, s51, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded0_1:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v48, v48, v40
        s_cmp_ge_u32 5, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v49, v49, v40
        s_cmp_ge_u32 6, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v50, v50, v40
        s_cmp_ge_u32 7, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v51, v51, v40
        s_cmp_ge_u32 8, s33
        s_cbranch_scc1 .Ldn_rows_done0
        s_add_u32 s96, s52, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 9, s33
        s_cbranch_scc1 .Ldn_loaded0_2
        s_add_u32 s97, s53, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 10, s33
        s_cbranch_scc1 .Ldn_loaded0_2
        s_add_u32 s98, s54, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 11, s33
        s_cbranch_scc1 .Ldn_loaded0_2
        s_add_u32 s99, s55, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded0_2:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v52, v52, v40
        s_cmp_ge_u32 9, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v53, v53, v40
        s_cmp_ge_u32 10, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v54, v54, v40
        s_cmp_ge_u32 11, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v55, v55, v40
        s_cmp_ge_u32 12, s33
        s_cbranch_scc1 .Ldn_rows_done0
        s_add_u32 s96, s56, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 13, s33
        s_cbranch_scc1 .Ldn_loaded0_3
        s_add_u32 s97, s57, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 14, s33
        s_cbranch_scc1 .Ldn_loaded0_3
        s_add_u32 s98, s58, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 15, s33
        s_cbranch_scc1 .Ldn_loaded0_3
        s_add_u32 s99, s59, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded0_3:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v56, v56, v40
        s_cmp_ge_u32 13, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v57, v57, v40
        s_cmp_ge_u32 14, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v58, v58, v40
        s_cmp_ge_u32 15, s33
        s_cbranch_scc1 .Ldn_rows_done0
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v59, v59, v40
.Ldn_rows_done0:
        s_add_u32 s37, s37, 32
        s_add_u32 s36, s36, 1
        s_branch .Ldn_block1
.Ldn_block1:
        s_cmp_ge_u32 s36, s30
        s_cbranch_scc1 .Ldn_piece_done
        s_cmp_ge_u32 s2, s30
        s_cbranch_scc1 .Ldn_issuedb1
        global_load_dword v80, v2, s[34:35] offset:0
        global_load_dword v81, v2, s[34:35] offset:64
        global_load_dword v82, v2, s[34:35] offset:128
        global_load_dword v83, v2, s[34:35] offset:192
        global_load_u8 v84, v4, s[34:35]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s2, s2, 1
.Ldn_issuedb1:
        // the first four rows' activations, while the weights arrive
        s_add_u32 s96, s44, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 1, s33
        s_cbranch_scc1 .Ldn_loaded1_0
        s_add_u32 s97, s45, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 2, s33
        s_cbranch_scc1 .Ldn_loaded1_0
        s_add_u32 s98, s46, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 3, s33
        s_cbranch_scc1 .Ldn_loaded1_0
        s_add_u32 s99, s47, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded1_0:
        // this block's weights: the blocks issued after it may still be in flight
        s_sub_u32 s23, s2, s36
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s23, 3
        s_cbranch_scc1 .Ldn_wait1_2
        s_cmp_eq_u32 s23, 2
        s_cbranch_scc1 .Ldn_wait1_1
        s_wait_loadcnt 0x0
        s_branch .Ldn_waited1
.Ldn_wait1_2:
        s_wait_loadcnt 0xa
        s_branch .Ldn_waited1
.Ldn_wait1_1:
        s_wait_loadcnt 0x5
        s_branch .Ldn_waited1
.Ldn_waited1:
        // s = 2^(e - 128), exact (e = 0 and 1 subnormal)
        v_add_nc_u32 v89, 0xffffff80, v89
        v_ldexp_f32 v16, 1.0, v89
        // each code dword into eight signed weights
        v_and_b32 v34, 0x07070707, v85
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v85
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v18, v36, v35, v37
        v_lshrrev_b32 v37, 4, v85
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v85
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v19, v36, v35, v37
        v_and_b32 v34, 0x07070707, v86
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v86
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v20, v36, v35, v37
        v_lshrrev_b32 v37, 4, v86
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v86
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v21, v36, v35, v37
        v_and_b32 v34, 0x07070707, v87
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v87
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v22, v36, v35, v37
        v_lshrrev_b32 v37, 4, v87
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v87
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v23, v36, v35, v37
        v_and_b32 v34, 0x07070707, v88
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v88
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v24, v36, v35, v37
        v_lshrrev_b32 v37, 4, v88
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v88
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v25, v36, v35, v37
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v44, v44, v40
        s_cmp_ge_u32 1, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v45, v45, v40
        s_cmp_ge_u32 2, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v46, v46, v40
        s_cmp_ge_u32 3, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v47, v47, v40
        s_cmp_ge_u32 4, s33
        s_cbranch_scc1 .Ldn_rows_done1
        s_add_u32 s96, s48, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 5, s33
        s_cbranch_scc1 .Ldn_loaded1_1
        s_add_u32 s97, s49, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 6, s33
        s_cbranch_scc1 .Ldn_loaded1_1
        s_add_u32 s98, s50, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 7, s33
        s_cbranch_scc1 .Ldn_loaded1_1
        s_add_u32 s99, s51, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded1_1:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v48, v48, v40
        s_cmp_ge_u32 5, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v49, v49, v40
        s_cmp_ge_u32 6, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v50, v50, v40
        s_cmp_ge_u32 7, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v51, v51, v40
        s_cmp_ge_u32 8, s33
        s_cbranch_scc1 .Ldn_rows_done1
        s_add_u32 s96, s52, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 9, s33
        s_cbranch_scc1 .Ldn_loaded1_2
        s_add_u32 s97, s53, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 10, s33
        s_cbranch_scc1 .Ldn_loaded1_2
        s_add_u32 s98, s54, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 11, s33
        s_cbranch_scc1 .Ldn_loaded1_2
        s_add_u32 s99, s55, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded1_2:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v52, v52, v40
        s_cmp_ge_u32 9, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v53, v53, v40
        s_cmp_ge_u32 10, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v54, v54, v40
        s_cmp_ge_u32 11, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v55, v55, v40
        s_cmp_ge_u32 12, s33
        s_cbranch_scc1 .Ldn_rows_done1
        s_add_u32 s96, s56, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 13, s33
        s_cbranch_scc1 .Ldn_loaded1_3
        s_add_u32 s97, s57, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 14, s33
        s_cbranch_scc1 .Ldn_loaded1_3
        s_add_u32 s98, s58, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 15, s33
        s_cbranch_scc1 .Ldn_loaded1_3
        s_add_u32 s99, s59, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded1_3:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v56, v56, v40
        s_cmp_ge_u32 13, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v57, v57, v40
        s_cmp_ge_u32 14, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v58, v58, v40
        s_cmp_ge_u32 15, s33
        s_cbranch_scc1 .Ldn_rows_done1
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v59, v59, v40
.Ldn_rows_done1:
        s_add_u32 s37, s37, 32
        s_add_u32 s36, s36, 1
        s_branch .Ldn_block2
.Ldn_block2:
        s_cmp_ge_u32 s36, s30
        s_cbranch_scc1 .Ldn_piece_done
        s_cmp_ge_u32 s2, s30
        s_cbranch_scc1 .Ldn_issuedb2
        global_load_dword v85, v2, s[34:35] offset:0
        global_load_dword v86, v2, s[34:35] offset:64
        global_load_dword v87, v2, s[34:35] offset:128
        global_load_dword v88, v2, s[34:35] offset:192
        global_load_u8 v89, v4, s[34:35]
        s_add_u32 s34, s34, 272
        s_addc_u32 s35, s35, 0
        s_add_u32 s2, s2, 1
.Ldn_issuedb2:
        // the first four rows' activations, while the weights arrive
        s_add_u32 s96, s44, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 1, s33
        s_cbranch_scc1 .Ldn_loaded2_0
        s_add_u32 s97, s45, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 2, s33
        s_cbranch_scc1 .Ldn_loaded2_0
        s_add_u32 s98, s46, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 3, s33
        s_cbranch_scc1 .Ldn_loaded2_0
        s_add_u32 s99, s47, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded2_0:
        // this block's weights: the blocks issued after it may still be in flight
        s_sub_u32 s23, s2, s36
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s23, 3
        s_cbranch_scc1 .Ldn_wait2_2
        s_cmp_eq_u32 s23, 2
        s_cbranch_scc1 .Ldn_wait2_1
        s_wait_loadcnt 0x0
        s_branch .Ldn_waited2
.Ldn_wait2_2:
        s_wait_loadcnt 0xa
        s_branch .Ldn_waited2
.Ldn_wait2_1:
        s_wait_loadcnt 0x5
        s_branch .Ldn_waited2
.Ldn_waited2:
        // s = 2^(e - 128), exact (e = 0 and 1 subnormal)
        v_add_nc_u32 v94, 0xffffff80, v94
        v_ldexp_f32 v16, 1.0, v94
        // each code dword into eight signed weights
        v_and_b32 v34, 0x07070707, v90
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v90
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v18, v36, v35, v37
        v_lshrrev_b32 v37, 4, v90
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v90
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v19, v36, v35, v37
        v_and_b32 v34, 0x07070707, v91
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v91
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v20, v36, v35, v37
        v_lshrrev_b32 v37, 4, v91
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v91
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v21, v36, v35, v37
        v_and_b32 v34, 0x07070707, v92
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v92
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v22, v36, v35, v37
        v_lshrrev_b32 v37, 4, v92
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v92
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v23, v36, v35, v37
        v_and_b32 v34, 0x07070707, v93
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 1, v93
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v24, v36, v35, v37
        v_lshrrev_b32 v37, 4, v93
        v_and_b32 v34, 0x07070707, v37
        v_perm_b32 v35, s39, s38, v34
        v_perm_b32 v36, s41, s40, v34
        v_lshrrev_b32 v37, 5, v93
        v_and_or_b32 v37, v37, s42, 0x03020100
        v_perm_b32 v25, v36, v35, v37
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v44, v44, v40
        s_cmp_ge_u32 1, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v45, v45, v40
        s_cmp_ge_u32 2, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v46, v46, v40
        s_cmp_ge_u32 3, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v47, v47, v40
        s_cmp_ge_u32 4, s33
        s_cbranch_scc1 .Ldn_rows_done2
        s_add_u32 s96, s48, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 5, s33
        s_cbranch_scc1 .Ldn_loaded2_1
        s_add_u32 s97, s49, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 6, s33
        s_cbranch_scc1 .Ldn_loaded2_1
        s_add_u32 s98, s50, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 7, s33
        s_cbranch_scc1 .Ldn_loaded2_1
        s_add_u32 s99, s51, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded2_1:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v48, v48, v40
        s_cmp_ge_u32 5, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v49, v49, v40
        s_cmp_ge_u32 6, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v50, v50, v40
        s_cmp_ge_u32 7, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v51, v51, v40
        s_cmp_ge_u32 8, s33
        s_cbranch_scc1 .Ldn_rows_done2
        s_add_u32 s96, s52, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 9, s33
        s_cbranch_scc1 .Ldn_loaded2_2
        s_add_u32 s97, s53, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 10, s33
        s_cbranch_scc1 .Ldn_loaded2_2
        s_add_u32 s98, s54, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 11, s33
        s_cbranch_scc1 .Ldn_loaded2_2
        s_add_u32 s99, s55, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded2_2:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v52, v52, v40
        s_cmp_ge_u32 9, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v53, v53, v40
        s_cmp_ge_u32 10, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v54, v54, v40
        s_cmp_ge_u32 11, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v55, v55, v40
        s_cmp_ge_u32 12, s33
        s_cbranch_scc1 .Ldn_rows_done2
        s_add_u32 s96, s56, s37
        s_load_dwordx8 s[60:67], s[8:9], s96
        s_lshr_b32 s100, s96, 3
        s_load_dword s92, s[10:11], s100
        s_cmp_ge_u32 13, s33
        s_cbranch_scc1 .Ldn_loaded2_3
        s_add_u32 s97, s57, s37
        s_load_dwordx8 s[68:75], s[8:9], s97
        s_lshr_b32 s101, s97, 3
        s_load_dword s93, s[10:11], s101
        s_cmp_ge_u32 14, s33
        s_cbranch_scc1 .Ldn_loaded2_3
        s_add_u32 s98, s58, s37
        s_load_dwordx8 s[76:83], s[8:9], s98
        s_lshr_b32 s102, s98, 3
        s_load_dword s94, s[10:11], s102
        s_cmp_ge_u32 15, s33
        s_cbranch_scc1 .Ldn_loaded2_3
        s_add_u32 s99, s59, s37
        s_load_dwordx8 s[84:91], s[8:9], s99
        s_lshr_b32 s103, s99, 3
        s_load_dword s95, s[10:11], s103
.Ldn_loaded2_3:
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v40, v18, s60, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s61, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s62, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s63, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s64, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s65, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s66, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s67, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s92, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v56, v56, v40
        s_cmp_ge_u32 13, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s68, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s69, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s70, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s71, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s72, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s73, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s74, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s75, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s93, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v57, v57, v40
        s_cmp_ge_u32 14, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s76, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s77, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s78, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s79, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s80, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s81, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s82, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s83, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s94, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v58, v58, v40
        s_cmp_ge_u32 15, s33
        s_cbranch_scc1 .Ldn_rows_done2
        v_dot4_i32_iu8 v40, v18, s84, 0 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v19, s85, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v20, s86, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v21, s87, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v22, s88, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v23, s89, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v24, s90, v40 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v40, v25, s91, v40 neg_lo:[1,1,0]
        v_cvt_f32_i32 v40, v40
        v_mul_f32 v42, s95, v16
        v_mul_f32 v40, v40, v42
        v_add_f32 v59, v59, v40
.Ldn_rows_done2:
        s_add_u32 s37, s37, 32
        s_add_u32 s36, s36, 1
        s_branch .Ldn_block0
.Ldn_piece_done:
        // the pass's rows only: the group segment is cut for the most rows a slot holds
        ds_store_b32 v76, v44 offset:0
        ds_store_b32 v76, v45 offset:1024
        ds_store_b32 v76, v46 offset:2048
        ds_store_b32 v76, v47 offset:3072
        s_cmp_ge_u32 4, s33
        s_cbranch_scc1 .Ldn_stored
        ds_store_b32 v76, v48 offset:4096
        ds_store_b32 v76, v49 offset:5120
        ds_store_b32 v76, v50 offset:6144
        ds_store_b32 v76, v51 offset:7168
        s_cmp_ge_u32 8, s33
        s_cbranch_scc1 .Ldn_stored
        ds_store_b32 v76, v52 offset:8192
        ds_store_b32 v76, v53 offset:9216
        ds_store_b32 v76, v54 offset:10240
        ds_store_b32 v76, v55 offset:11264
        s_cmp_ge_u32 12, s33
        s_cbranch_scc1 .Ldn_stored
        ds_store_b32 v76, v56 offset:12288
        ds_store_b32 v76, v57 offset:13312
        ds_store_b32 v76, v58 offset:14336
        ds_store_b32 v76, v59 offset:15360
.Ldn_stored:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // wave k finishes rows k and k + 8 of the pass
        v_lshlrev_b32 v77, 2, v1
        s_add_u32 s104, s31, 0
        s_cmp_ge_u32 s104, s33
        s_cbranch_scc1 .Ldn_half0_done
        s_mul_i32 s23, s104, 1024
        s_wait_alu 0xfffe
        v_add_nc_u32 v78, s23, v77
        ds_load_b32 v6, v78 offset:0
        ds_load_b32 v7, v78 offset:128
        ds_load_b32 v8, v78 offset:256
        ds_load_b32 v9, v78 offset:384
        ds_load_b32 v10, v78 offset:512
        ds_load_b32 v11, v78 offset:640
        ds_load_b32 v12, v78 offset:768
        ds_load_b32 v13, v78 offset:896
        s_wait_dscnt 0x0
        v_add_f32 v22, v6, v7
        v_add_f32 v23, v8, v9
        v_add_f32 v22, v22, v23
        v_add_f32 v23, v10, v11
        v_add_f32 v30, v12, v13
        v_add_f32 v23, v23, v30
        v_add_f32 v30, v22, v23
        // the pair this row is
        s_add_u32 s23, s26, s32
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, s104
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v30, v30, 0x7fc00000, vcc_lo
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s16
        s_lshl_b32 s43, s22, 5
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, s43
        s_wait_alu 0xfffe
        v_add_nc_u32 v32, s23, v1
        v_lshlrev_b32 v32, 2, v32
        global_store_dword v32, v30, s[12:13]
.Ldn_half0_done:
        s_add_u32 s104, s31, 8
        s_cmp_ge_u32 s104, s33
        s_cbranch_scc1 .Ldn_half1_done
        s_mul_i32 s23, s104, 1024
        s_wait_alu 0xfffe
        v_add_nc_u32 v78, s23, v77
        ds_load_b32 v6, v78 offset:0
        ds_load_b32 v7, v78 offset:128
        ds_load_b32 v8, v78 offset:256
        ds_load_b32 v9, v78 offset:384
        ds_load_b32 v10, v78 offset:512
        ds_load_b32 v11, v78 offset:640
        ds_load_b32 v12, v78 offset:768
        ds_load_b32 v13, v78 offset:896
        s_wait_dscnt 0x0
        v_add_f32 v22, v6, v7
        v_add_f32 v23, v8, v9
        v_add_f32 v22, v22, v23
        v_add_f32 v23, v10, v11
        v_add_f32 v30, v12, v13
        v_add_f32 v23, v23, v30
        v_add_f32 v30, v22, v23
        // the pair this row is
        s_add_u32 s23, s26, s32
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, s104
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v30, v30, 0x7fc00000, vcc_lo
        s_wait_alu 0xfffe
        s_mul_i32 s23, s23, s16
        s_lshl_b32 s43, s22, 5
        s_wait_alu 0xfffe
        s_add_u32 s23, s23, s43
        s_wait_alu 0xfffe
        v_add_nc_u32 v32, s23, v1
        v_lshlrev_b32 v32, 2, v32
        global_store_dword v32, v30, s[12:13]
.Ldn_half1_done:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_add_u32 s32, s32, 16
        s_cmp_lt_u32 s32, s27
        s_cbranch_scc1 .Ldn_pass
.Ldn_end:
        s_endpgm
