// =============================================================================
// File: graph_conv_depthwise3_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11, 3x3 depthwise (group = C = M), NCHW f32: one channel a workgroup row, lanes over output pixels, nine scalar weights, every kernel position accumulated with the padding read as +0, then the bias and the F1 Relu select or the SiLU epilogue (the chain's Sigmoid and Mul); single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_depthwise3_gfx1201_v1.s
// =============================================================================

        .text
        // the block: pointers, shapes, divisors, flags and dilations (see graph_conv.rs)
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x80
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
        s_mul_i32 s44, s41, 1
        s_mul_i32 s45, s43, s16
        s_add_u32 s45, s45, s44
        s_sub_u32 s46, s16, s44
        s_min_u32 s46, s46, 1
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
        // the pixel this lane writes, and its bound
        s_lshl_b32 s59, s39, 8
        v_add_nc_u32 v1, s59, v0
        v_cmp_gt_u32 vcc_lo, s53, v1
        s_and_saveexec_b32 s98, vcc_lo
        s_cbranch_execz .Ldone
        v_mov_b32 v6, 0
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
        // one channel: its nine weights, row-major, are the filter
        v_add_nc_u32 v22, 0, v4
        v_cmp_gt_u32_e64 s95, s13, v22
        v_mul_lo_u32 v23, v22, s14
        v_add_nc_u32 v24, 0, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap00
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap00:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v24, 1, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap01
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap01:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v24, 2, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap02
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap02:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v22, 1, v4
        v_cmp_gt_u32_e64 s95, s13, v22
        v_mul_lo_u32 v23, v22, s14
        v_add_nc_u32 v24, 0, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap10
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap10:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v24, 1, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap11
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap11:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v24, 2, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap12
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap12:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v22, 2, v4
        v_cmp_gt_u32_e64 s95, s13, v22
        v_mul_lo_u32 v23, v22, s14
        v_add_nc_u32 v24, 0, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap20
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap20:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v24, 1, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap21
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap21:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        v_add_nc_u32 v24, 2, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltap22
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltap22:
        s_mov_b32 exec_lo, s96
        s_load_dword s76, s[8:9], s60
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v28, s76, v26
        v_add_f32 v6, v6, v28
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        // the bias, after the whole sum, as the reference adds it
        s_bitcmp1_b32 s37, 1
        s_cbranch_scc0 .Lunbiased
        s_min_u32 s58, 0, s57
        s_wait_alu 0xfffe
        s_lshl_b32 s60, s58, 2
        s_load_dword s76, s[10:11], s60
        s_wait_kmcnt 0x0
        v_add_f32 v6, s76, v6
.Lunbiased:
        // fusion F1: the Relu select on every channel
        s_bitcmp1_b32 s37, 0
        s_cbranch_scc0 .Lunrectified
        v_cmp_nge_f32 vcc_lo, 0, v6
        v_cndmask_b32 v6, 0, v6, vcc_lo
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
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s63, 2
        s_cbranch_scc1 .Lafter_mul
        s_cmp_eq_u32 s63, 3
        s_cbranch_scc1 .Lafter_add_right
        s_cmp_eq_u32 s63, 4
        s_cbranch_scc1 .Lafter_mul_right
        v_mov_b32 v22, s76
        v_add_f32 v6, v6, v22
        s_branch .Lafter_next
.Lafter_mul:
        v_mov_b32 v22, s76
        v_mul_f32 v6, v6, v22
        s_branch .Lafter_next
.Lafter_add_right:
        v_add_f32 v6, s76, v6
        s_branch .Lafter_next
.Lafter_mul_right:
        v_mul_f32 v6, s76, v6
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
.Lstore:
        v_lshlrev_b32 v27, 2, v1
        global_store_dword v27, v6, s[4:5]
.Ldone:
        s_endpgm
