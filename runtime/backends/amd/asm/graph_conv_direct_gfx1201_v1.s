// =============================================================================
// File: graph_conv_direct_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11 for any admitted group, kernel, stride, padding and dilation, NCHW f32: lanes are output pixels, sixteen output channels of a group a work-item, input channels, kernel rows and kernel columns ascending at their dilated positions with scalar weights and the padding read as +0, then the bias and the F1 Relu select or the SiLU epilogue (the chain's Sigmoid and Mul); single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_direct_gfx1201_v1.s
// =============================================================================

        .text
        // the block: pointers, shapes, divisors, flags and dilations (see graph_conv.rs)
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x80
        // profile version 6: the dilations of the kernel rows and columns
        s_load_dwordx2 s[100:101], s[0:1], 0x88
        s_wait_kmcnt 0x0
        // the workgroup's block, tile, batch and group
        s_lshl_b32 s38, ttmp9, 1
        s_mul_hi_u32 s38, s38, s29
        s_lshr_b32 s38, s38, s30
        s_mul_i32 s39, s38, s28
        s_sub_u32 s39, ttmp9, s39
        s_lshl_b32 s40, s38, 1
        s_mul_hi_u32 s40, s40, s32
        s_lshr_b32 s40, s40, s33
        s_mul_i32 s41, s40, s31
        s_sub_u32 s41, s38, s41
        s_lshl_b32 s42, s40, 1
        s_mul_hi_u32 s42, s42, s35
        s_lshr_b32 s42, s42, s36
        s_mul_i32 s43, s42, s34
        s_sub_u32 s43, s40, s43
        // the tile's first output channel in its group and overall, and how many are real
        s_mul_i32 s44, s41, 16
        s_mul_i32 s45, s43, s16
        s_add_u32 s45, s45, s44
        s_sub_u32 s46, s16, s44
        s_min_u32 s46, s46, 16
        // x moves to the group's first input plane of this batch
        s_mul_i32 s47, s13, s14
        s_mul_i32 s48, s42, s12
        s_mul_i32 s49, s43, s15
        s_add_u32 s48, s48, s49
        s_mul_i32 s48, s48, s47
        s_lshl_b32 s48, s48, 2
        s_add_u32 s6, s6, s48
        s_addc_u32 s7, s7, 0
        s_lshl_b32 s99, s47, 2
        // w moves to the tile's first filter: a filter is C/g * kh * kw weights
        s_mul_i32 s49, s18, s19
        s_mul_i32 s50, s15, s49
        s_lshl_b32 s51, s50, 2
        s_mul_i32 s48, s45, s51
        s_add_u32 s8, s8, s48
        s_addc_u32 s9, s9, 0
        // dst moves to the tile's first output plane; a plane further is s55 bytes
        s_mul_i32 s53, s24, s25
        s_mul_i32 s48, s42, s17
        s_add_u32 s48, s48, s45
        s_mul_i32 s48, s48, s53
        s_lshl_b32 s48, s48, 2
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s55, s53, 2
        // bias moves to the tile's first channel
        s_lshl_b32 s48, s45, 2
        s_add_u32 s10, s10, s48
        s_addc_u32 s11, s11, 0
        // a channel past the last real one reads the last real one's filter, never past w
        s_sub_u32 s57, s46, 1
        s_min_u32 s58, 0, s57
        s_mul_i32 s60, s58, s51
        s_min_u32 s58, 1, s57
        s_mul_i32 s61, s58, s51
        s_min_u32 s58, 2, s57
        s_mul_i32 s62, s58, s51
        s_min_u32 s58, 3, s57
        s_mul_i32 s63, s58, s51
        s_min_u32 s58, 4, s57
        s_mul_i32 s64, s58, s51
        s_min_u32 s58, 5, s57
        s_mul_i32 s65, s58, s51
        s_min_u32 s58, 6, s57
        s_mul_i32 s66, s58, s51
        s_min_u32 s58, 7, s57
        s_mul_i32 s67, s58, s51
        s_min_u32 s58, 8, s57
        s_mul_i32 s68, s58, s51
        s_min_u32 s58, 9, s57
        s_mul_i32 s69, s58, s51
        s_min_u32 s58, 10, s57
        s_mul_i32 s70, s58, s51
        s_min_u32 s58, 11, s57
        s_mul_i32 s71, s58, s51
        s_min_u32 s58, 12, s57
        s_mul_i32 s72, s58, s51
        s_min_u32 s58, 13, s57
        s_mul_i32 s73, s58, s51
        s_min_u32 s58, 14, s57
        s_mul_i32 s74, s58, s51
        s_min_u32 s58, 15, s57
        s_mul_i32 s75, s58, s51
        // the pixel this lane writes, and its bound
        s_lshl_b32 s59, s39, 8
        v_add_nc_u32 v1, s59, v0
        v_cmp_gt_u32 vcc_lo, s53, v1
        s_and_saveexec_b32 s98, vcc_lo
        s_cbranch_execz .Ldone
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        // oh = pixel / Wo, ow = pixel - oh * Wo; the window starts at o * stride - pad
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s26
        v_lshrrev_b32 v2, s27, v2
        v_mul_lo_u32 v3, v2, s25
        v_sub_nc_u32 v3, v1, v3
        v_mul_lo_u32 v4, v2, s20
        v_subrev_nc_u32 v4, s22, v4
        v_mul_lo_u32 v5, v3, s21
        v_subrev_nc_u32 v5, s23, v5
        // input channels, kernel rows, kernel columns ascending: w walks one filter
        s_mov_b32 s92, 0
.Lchannel:
        s_mov_b32 s93, 0
.Lrow:
        s_mul_i32 s102, s93, s100
        s_wait_alu 0xfffe
        v_add_nc_u32 v22, s102, v4
        v_cmp_gt_u32_e64 s95, s13, v22
        v_mul_lo_u32 v23, v22, s14
        s_mov_b32 s94, 0
.Lcolumn:
        s_mul_i32 s103, s94, s101
        s_wait_alu 0xfffe
        v_add_nc_u32 v24, s103, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltapped
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltapped:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_load_dword s77, s[8:9], s61
        s_load_dword s78, s[8:9], s62
        s_load_dword s79, s[8:9], s63
        s_load_dword s80, s[8:9], s64
        s_load_dword s81, s[8:9], s65
        s_load_dword s82, s[8:9], s66
        s_load_dword s83, s[8:9], s67
        s_load_dword s84, s[8:9], s68
        s_load_dword s85, s[8:9], s69
        s_load_dword s86, s[8:9], s70
        s_load_dword s87, s[8:9], s71
        s_load_dword s88, s[8:9], s72
        s_load_dword s89, s[8:9], s73
        s_load_dword s90, s[8:9], s74
        s_load_dword s91, s[8:9], s75
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        v_mul_f32 v28, s77, v26
        v_add_f32 v7, v7, v28
        v_mul_f32 v28, s78, v26
        v_add_f32 v8, v8, v28
        v_mul_f32 v28, s79, v26
        v_add_f32 v9, v9, v28
        v_mul_f32 v28, s80, v26
        v_add_f32 v10, v10, v28
        v_mul_f32 v28, s81, v26
        v_add_f32 v11, v11, v28
        v_mul_f32 v28, s82, v26
        v_add_f32 v12, v12, v28
        v_mul_f32 v28, s83, v26
        v_add_f32 v13, v13, v28
        v_mul_f32 v28, s84, v26
        v_add_f32 v14, v14, v28
        v_mul_f32 v28, s85, v26
        v_add_f32 v15, v15, v28
        v_mul_f32 v28, s86, v26
        v_add_f32 v16, v16, v28
        v_mul_f32 v28, s87, v26
        v_add_f32 v17, v17, v28
        v_mul_f32 v28, s88, v26
        v_add_f32 v18, v18, v28
        v_mul_f32 v28, s89, v26
        v_add_f32 v19, v19, v28
        v_mul_f32 v28, s90, v26
        v_add_f32 v20, v20, v28
        v_mul_f32 v28, s91, v26
        v_add_f32 v21, v21, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s19
        s_cbranch_scc1 .Lcolumn
        s_add_u32 s93, s93, 1
        s_cmp_lt_u32 s93, s18
        s_cbranch_scc1 .Lrow
        s_add_u32 s6, s6, s99
        s_addc_u32 s7, s7, 0
        s_add_u32 s92, s92, 1
        s_cmp_lt_u32 s92, s15
        s_cbranch_scc1 .Lchannel
        // the bias, after the whole sum, as the reference adds it
        s_bitcmp1_b32 s37, 1
        s_cbranch_scc0 .Lunbiased
        s_min_u32 s58, 0, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s60, s58, 2
        s_min_u32 s58, 1, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s61, s58, 2
        s_min_u32 s58, 2, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s62, s58, 2
        s_min_u32 s58, 3, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s63, s58, 2
        s_min_u32 s58, 4, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s64, s58, 2
        s_min_u32 s58, 5, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s65, s58, 2
        s_min_u32 s58, 6, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s66, s58, 2
        s_min_u32 s58, 7, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s67, s58, 2
        s_min_u32 s58, 8, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s68, s58, 2
        s_min_u32 s58, 9, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s69, s58, 2
        s_min_u32 s58, 10, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s70, s58, 2
        s_min_u32 s58, 11, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s71, s58, 2
        s_min_u32 s58, 12, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s72, s58, 2
        s_min_u32 s58, 13, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s73, s58, 2
        s_min_u32 s58, 14, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s74, s58, 2
        s_min_u32 s58, 15, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s75, s58, 2
        s_load_dword s76, s[10:11], s60
        s_load_dword s77, s[10:11], s61
        s_load_dword s78, s[10:11], s62
        s_load_dword s79, s[10:11], s63
        s_load_dword s80, s[10:11], s64
        s_load_dword s81, s[10:11], s65
        s_load_dword s82, s[10:11], s66
        s_load_dword s83, s[10:11], s67
        s_load_dword s84, s[10:11], s68
        s_load_dword s85, s[10:11], s69
        s_load_dword s86, s[10:11], s70
        s_load_dword s87, s[10:11], s71
        s_load_dword s88, s[10:11], s72
        s_load_dword s89, s[10:11], s73
        s_load_dword s90, s[10:11], s74
        s_load_dword s91, s[10:11], s75
        s_wait_kmcnt 0x0
        v_add_f32 v6, s76, v6
        v_add_f32 v7, s77, v7
        v_add_f32 v8, s78, v8
        v_add_f32 v9, s79, v9
        v_add_f32 v10, s80, v10
        v_add_f32 v11, s81, v11
        v_add_f32 v12, s82, v12
        v_add_f32 v13, s83, v13
        v_add_f32 v14, s84, v14
        v_add_f32 v15, s85, v15
        v_add_f32 v16, s86, v16
        v_add_f32 v17, s87, v17
        v_add_f32 v18, s88, v18
        v_add_f32 v19, s89, v19
        v_add_f32 v20, s90, v20
        v_add_f32 v21, s91, v21
.Lunbiased:
        // fusion F1: the Relu select on every channel
        s_bitcmp1_b32 s37, 0
        s_cbranch_scc0 .Lunrectified
        v_cmp_nge_f32 vcc_lo, 0, v6
        v_cndmask_b32 v6, 0, v6, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v8, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, v10, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 0, v11, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, 0, v12, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v13, 0, v13, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 0, v14, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 0, v15, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, 0, v16, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, 0, v17, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 0, v19, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, 0, v20, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, 0, v21, vcc_lo
.Lunrectified:
        // the tail: the chain's operations on every output, their operands the tile's scalars
        s_bitcmp1_b32 s37, 6
        s_cbranch_scc0 .Lafter_done
        s_load_dwordx4 s[60:63], s[0:1], 0x90
        s_load_dwordx2 s[66:67], s[0:1], 0xa0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
.Lafter_operation:
        s_and_b32 s63, s60, 15
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s63, 5
        s_cbranch_scc1 .Lafter_unary
        s_load_dwordx2 s[64:65], s[66:67], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s66, s66, 8
        s_addc_u32 s67, s67, 0
        s_and_b32 s68, s60, 16
        s_lshr_b32 s68, s68, 2
        s_min_u32 s69, 0, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s76, s[64:65], s69
        s_min_u32 s69, 1, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s77, s[64:65], s69
        s_min_u32 s69, 2, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s78, s[64:65], s69
        s_min_u32 s69, 3, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s79, s[64:65], s69
        s_min_u32 s69, 4, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s80, s[64:65], s69
        s_min_u32 s69, 5, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s81, s[64:65], s69
        s_min_u32 s69, 6, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s82, s[64:65], s69
        s_min_u32 s69, 7, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s83, s[64:65], s69
        s_min_u32 s69, 8, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s84, s[64:65], s69
        s_min_u32 s69, 9, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s85, s[64:65], s69
        s_min_u32 s69, 10, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s86, s[64:65], s69
        s_min_u32 s69, 11, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s87, s[64:65], s69
        s_min_u32 s69, 12, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s88, s[64:65], s69
        s_min_u32 s69, 13, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s89, s[64:65], s69
        s_min_u32 s69, 14, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s90, s[64:65], s69
        s_min_u32 s69, 15, s57
        s_add_u32 s69, s69, s45
        s_mul_i32 s69, s69, s68
        s_load_dword s91, s[64:65], s69
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s63, 2
        s_cbranch_scc1 .Lafter_mul
        s_cmp_eq_u32 s63, 3
        s_cbranch_scc1 .Lafter_add_right
        s_cmp_eq_u32 s63, 4
        s_cbranch_scc1 .Lafter_mul_right
        v_mov_b32 v22, s76
        v_add_f32 v6, v6, v22
        v_mov_b32 v22, s77
        v_add_f32 v7, v7, v22
        v_mov_b32 v22, s78
        v_add_f32 v8, v8, v22
        v_mov_b32 v22, s79
        v_add_f32 v9, v9, v22
        v_mov_b32 v22, s80
        v_add_f32 v10, v10, v22
        v_mov_b32 v22, s81
        v_add_f32 v11, v11, v22
        v_mov_b32 v22, s82
        v_add_f32 v12, v12, v22
        v_mov_b32 v22, s83
        v_add_f32 v13, v13, v22
        v_mov_b32 v22, s84
        v_add_f32 v14, v14, v22
        v_mov_b32 v22, s85
        v_add_f32 v15, v15, v22
        v_mov_b32 v22, s86
        v_add_f32 v16, v16, v22
        v_mov_b32 v22, s87
        v_add_f32 v17, v17, v22
        v_mov_b32 v22, s88
        v_add_f32 v18, v18, v22
        v_mov_b32 v22, s89
        v_add_f32 v19, v19, v22
        v_mov_b32 v22, s90
        v_add_f32 v20, v20, v22
        v_mov_b32 v22, s91
        v_add_f32 v21, v21, v22
        s_branch .Lafter_next
.Lafter_mul:
        v_mov_b32 v22, s76
        v_mul_f32 v6, v6, v22
        v_mov_b32 v22, s77
        v_mul_f32 v7, v7, v22
        v_mov_b32 v22, s78
        v_mul_f32 v8, v8, v22
        v_mov_b32 v22, s79
        v_mul_f32 v9, v9, v22
        v_mov_b32 v22, s80
        v_mul_f32 v10, v10, v22
        v_mov_b32 v22, s81
        v_mul_f32 v11, v11, v22
        v_mov_b32 v22, s82
        v_mul_f32 v12, v12, v22
        v_mov_b32 v22, s83
        v_mul_f32 v13, v13, v22
        v_mov_b32 v22, s84
        v_mul_f32 v14, v14, v22
        v_mov_b32 v22, s85
        v_mul_f32 v15, v15, v22
        v_mov_b32 v22, s86
        v_mul_f32 v16, v16, v22
        v_mov_b32 v22, s87
        v_mul_f32 v17, v17, v22
        v_mov_b32 v22, s88
        v_mul_f32 v18, v18, v22
        v_mov_b32 v22, s89
        v_mul_f32 v19, v19, v22
        v_mov_b32 v22, s90
        v_mul_f32 v20, v20, v22
        v_mov_b32 v22, s91
        v_mul_f32 v21, v21, v22
        s_branch .Lafter_next
.Lafter_add_right:
        v_add_f32 v6, s76, v6
        v_add_f32 v7, s77, v7
        v_add_f32 v8, s78, v8
        v_add_f32 v9, s79, v9
        v_add_f32 v10, s80, v10
        v_add_f32 v11, s81, v11
        v_add_f32 v12, s82, v12
        v_add_f32 v13, s83, v13
        v_add_f32 v14, s84, v14
        v_add_f32 v15, s85, v15
        v_add_f32 v16, s86, v16
        v_add_f32 v17, s87, v17
        v_add_f32 v18, s88, v18
        v_add_f32 v19, s89, v19
        v_add_f32 v20, s90, v20
        v_add_f32 v21, s91, v21
        s_branch .Lafter_next
.Lafter_mul_right:
        v_mul_f32 v6, s76, v6
        v_mul_f32 v7, s77, v7
        v_mul_f32 v8, s78, v8
        v_mul_f32 v9, s79, v9
        v_mul_f32 v10, s80, v10
        v_mul_f32 v11, s81, v11
        v_mul_f32 v12, s82, v12
        v_mul_f32 v13, s83, v13
        v_mul_f32 v14, s84, v14
        v_mul_f32 v15, s85, v15
        v_mul_f32 v16, s86, v16
        v_mul_f32 v17, s87, v17
        v_mul_f32 v18, s88, v18
        v_mul_f32 v19, s89, v19
        v_mul_f32 v20, s90, v20
        v_mul_f32 v21, s91, v21
        s_branch .Lafter_next
.Lafter_unary:
        s_cmp_eq_u32 s63, 6
        s_cbranch_scc1 .Lafter_hardsigmoid
        s_cmp_eq_u32 s63, 9
        s_cbranch_scc1 .Lafter_sigmoid
        s_cmp_eq_u32 s63, 7
        s_cbranch_scc1 .Lafter_hardswish
        s_cmp_eq_u32 s63, 8
        s_cbranch_scc1 .Lafter_hardswish_swapped
        v_cmp_nge_f32 vcc_lo, 0, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, 0, v6, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v8, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, v10, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 0, v11, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, 0, v12, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v13, 0, v13, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 0, v14, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 0, v15, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, 0, v16, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, 0, v17, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 0, v19, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, 0, v20, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, 0, v21, vcc_lo
        s_branch .Lafter_next
.Lafter_hardsigmoid:
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v6, s61, v6
        v_add_f32 v6, s62, v6
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, 1.0, v6, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, 0, v6, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v7, s61, v7
        v_add_f32 v7, s62, v7
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 1.0, v7, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v8, s61, v8
        v_add_f32 v8, s62, v8
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 1.0, v8, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, 0, v8, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v9, s61, v9
        v_add_f32 v9, s62, v9
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 1.0, v9, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, 0, v9, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v10, s61, v10
        v_add_f32 v10, s62, v10
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 1.0, v10, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, 0, v10, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v11, s61, v11
        v_add_f32 v11, s62, v11
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 1.0, v11, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 0, v11, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v12, s61, v12
        v_add_f32 v12, s62, v12
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, 1.0, v12, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, 0, v12, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v13, s61, v13
        v_add_f32 v13, s62, v13
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v13, 1.0, v13, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v13, 0, v13, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v14, s61, v14
        v_add_f32 v14, s62, v14
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 1.0, v14, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, 0, v14, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v15, s61, v15
        v_add_f32 v15, s62, v15
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 1.0, v15, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 0, v15, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v16, s61, v16
        v_add_f32 v16, s62, v16
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, 1.0, v16, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, 0, v16, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v17, s61, v17
        v_add_f32 v17, s62, v17
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, 1.0, v17, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, 0, v17, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v18, s61, v18
        v_add_f32 v18, s62, v18
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, 1.0, v18, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, 0, v18, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v19, s61, v19
        v_add_f32 v19, s62, v19
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 1.0, v19, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 0, v19, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v20, s61, v20
        v_add_f32 v20, s62, v20
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, 1.0, v20, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, 0, v20, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v21, s61, v21
        v_add_f32 v21, s62, v21
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, 1.0, v21, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, 0, v21, vcc_lo
        s_branch .Lafter_next
.Lafter_sigmoid:
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v6
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v6, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v6, v6, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v7
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v7, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v8
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v8, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v9
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v9, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v10
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v10, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v10, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v11
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v11, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, v11, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v12
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v12, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v12, v12, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v13
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v13, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v13, v13, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v14
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v14, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v14, v14, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v15
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v15, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, v15, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v16
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v16, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v16, v16, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v17
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v17, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v17, v17, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v18
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v18, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, v18, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v19
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v19, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v19, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v20
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v20, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v22, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v21
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v21, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v21, v21, v22, vcc_lo
        s_branch .Lafter_next
.Lafter_hardswish:
        v_mov_b32 v23, v6
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v6, v6, v23
        v_mov_b32 v23, v7
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v7, v7, v23
        v_mov_b32 v23, v8
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v8, v8, v23
        v_mov_b32 v23, v9
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v9, v9, v23
        v_mov_b32 v23, v10
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v10, v10, v23
        v_mov_b32 v23, v11
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v11, v11, v23
        v_mov_b32 v23, v12
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v12, v12, v23
        v_mov_b32 v23, v13
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v13, v13, v23
        v_mov_b32 v23, v14
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v14, v14, v23
        v_mov_b32 v23, v15
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v15, v15, v23
        v_mov_b32 v23, v16
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v16, v16, v23
        v_mov_b32 v23, v17
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v17, v17, v23
        v_mov_b32 v23, v18
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v18, v18, v23
        v_mov_b32 v23, v19
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v19, v19, v23
        v_mov_b32 v23, v20
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v20, v20, v23
        v_mov_b32 v23, v21
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v21, v21, v23
        s_branch .Lafter_next
.Lafter_hardswish_swapped:
        v_mov_b32 v23, v6
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v6, v23, v6
        v_mov_b32 v23, v7
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v7, v23, v7
        v_mov_b32 v23, v8
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v8, v23, v8
        v_mov_b32 v23, v9
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v9, v23, v9
        v_mov_b32 v23, v10
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v10, v23, v10
        v_mov_b32 v23, v11
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v11, v23, v11
        v_mov_b32 v23, v12
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v12, v23, v12
        v_mov_b32 v23, v13
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v13, v23, v13
        v_mov_b32 v23, v14
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v14, v23, v14
        v_mov_b32 v23, v15
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v15, v23, v15
        v_mov_b32 v23, v16
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v16, v23, v16
        v_mov_b32 v23, v17
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v17, v23, v17
        v_mov_b32 v23, v18
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v18, v23, v18
        v_mov_b32 v23, v19
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v19, v23, v19
        v_mov_b32 v23, v20
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v20, v23, v20
        v_mov_b32 v23, v21
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s61, v23
        v_add_f32 v23, s62, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_mul_f32 v21, v23, v21
.Lafter_next:
        s_lshr_b32 s60, s60, 5
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s60, 0
        s_cbranch_scc1 .Lafter_operation
.Lafter_done:
        // the SiLU epilogue: x * sigmoid(x), the chain's Sigmoid and Mul on the same value
        s_bitcmp1_b32 s37, 4
        s_cbranch_scc0 .Lstore
        s_bitcmp1_b32 s37, 5
        s_cselect_b32 s48, -1, 0
        v_mov_b32 v31, v6
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v6, v31, s48
        v_cndmask_b32 v23, v31, v6, s48
        v_mul_f32 v6, v22, v23
        v_mov_b32 v31, v7
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v7, v31, s48
        v_cndmask_b32 v23, v31, v7, s48
        v_mul_f32 v7, v22, v23
        v_mov_b32 v31, v8
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v8, v31, s48
        v_cndmask_b32 v23, v31, v8, s48
        v_mul_f32 v8, v22, v23
        v_mov_b32 v31, v9
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v9, v31, s48
        v_cndmask_b32 v23, v31, v9, s48
        v_mul_f32 v9, v22, v23
        v_mov_b32 v31, v10
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v10, v31, s48
        v_cndmask_b32 v23, v31, v10, s48
        v_mul_f32 v10, v22, v23
        v_mov_b32 v31, v11
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v11, v31, s48
        v_cndmask_b32 v23, v31, v11, s48
        v_mul_f32 v11, v22, v23
        v_mov_b32 v31, v12
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v12, v31, s48
        v_cndmask_b32 v23, v31, v12, s48
        v_mul_f32 v12, v22, v23
        v_mov_b32 v31, v13
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v13, v31, s48
        v_cndmask_b32 v23, v31, v13, s48
        v_mul_f32 v13, v22, v23
        v_mov_b32 v31, v14
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v14, v31, s48
        v_cndmask_b32 v23, v31, v14, s48
        v_mul_f32 v14, v22, v23
        v_mov_b32 v31, v15
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v15, v31, s48
        v_cndmask_b32 v23, v31, v15, s48
        v_mul_f32 v15, v22, v23
        v_mov_b32 v31, v16
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v16, v31, s48
        v_cndmask_b32 v23, v31, v16, s48
        v_mul_f32 v16, v22, v23
        v_mov_b32 v31, v17
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v17, v31, s48
        v_cndmask_b32 v23, v31, v17, s48
        v_mul_f32 v17, v22, v23
        v_mov_b32 v31, v18
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v18, v31, s48
        v_cndmask_b32 v23, v31, v18, s48
        v_mul_f32 v18, v22, v23
        v_mov_b32 v31, v19
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v19, v31, s48
        v_cndmask_b32 v23, v31, v19, s48
        v_mul_f32 v19, v22, v23
        v_mov_b32 v31, v20
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v20, v31, s48
        v_cndmask_b32 v23, v31, v20, s48
        v_mul_f32 v20, v22, v23
        v_mov_b32 v31, v21
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v22, 0x80000000, v31
        v_mov_b32 v23, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        v_mov_b32 v23, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v22, v22, v23, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v23, 0xfffff000, v22
        v_sub_f32 v24, v22, v23
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v25, 0x3fb8a000, v23
        v_mul_f32 v26, 0x39a3b296, v24
        v_fmac_f32 v26, 0x3fb8a000, v24
        v_fmac_f32 v26, 0x39a3b296, v23
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v27, v25
        v_sub_f32 v25, v25, v27
        v_add_f32 v25, v25, v26
        v_exp_f32 v28, v25
        s_nop 1
        v_cvt_i32_f32 v27, v27
        v_ldexp_f32 v28, v28, v27
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v29, 1.0, v28
        v_rcp_f32 v30, v29
        s_nop 1
        v_fma_f32 v22, -v29, v30, 1.0
        v_fma_f32 v31, v22, v30, v30
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v22, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v22, vcc_lo
        v_cndmask_b32 v22, v21, v31, s48
        v_cndmask_b32 v23, v31, v21, s48
        v_mul_f32 v21, v22, v23
.Lstore:
        v_lshlrev_b32 v27, 2, v1
        s_cmp_le_u32 s46, 0
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v6, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 1
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v7, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 2
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v8, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 3
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v9, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 4
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v10, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 5
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v11, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 6
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v12, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 7
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v13, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 8
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v14, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 9
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v15, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 10
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v16, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 11
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v17, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 12
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v18, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 13
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v19, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 14
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v20, s[4:5]
        v_add_nc_u32 v27, s55, v27
        s_cmp_le_u32 s46, 15
        s_cbranch_scc1 .Ldone
        global_store_dword v27, v21, s[4:5]
.Ldone:
        s_endpgm
