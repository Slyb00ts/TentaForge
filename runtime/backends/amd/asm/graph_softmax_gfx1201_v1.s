// =============================================================================
// File: graph_softmax_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Softmax-11 over the last axis, f32: one wave a row, the row maximum by compare-and-select, e = f32(tenta-exp v1 (f64(x - m))) in IEEE binary64 operations with no fused multiply-add, the e summed from +0 in ascending order one lane after another, then y = e / s correctly rounded, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_softmax_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s8 rows, s9 n
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // s12 = this wave's row: the workgroup's first row, then the wave
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s12, v1
        s_lshl_b32 s13, ttmp9, 3
        s_add_u32 s12, s12, s13
        s_cmp_ge_u32 s12, s8
        s_cbranch_scc1 .Ldone
        // v1 = the lane; s[16:17] the row's source, s[18:19] its destination
        v_and_b32 v1, 31, v0
        s_mul_i32 s14, s12, s9
        s_lshl_b32 s14, s14, 2
        s_add_u32 s16, s6, s14
        s_addc_u32 s17, s7, 0
        s_add_u32 s18, s4, s14
        s_addc_u32 s19, s5, 0
        // tenta-exp v1's constants and coefficients, as binary64 SGPR pairs
        s_mov_b32 s40, 0x652b82fe
        s_mov_b32 s41, 0x3ff71547
        s_mov_b32 s42, 0xfee00000
        s_mov_b32 s43, 0x3fe62e42
        s_mov_b32 s44, 0x35793c76
        s_mov_b32 s45, 0x3dea39ef
        s_mov_b32 s46, 0xfefa39ef
        s_mov_b32 s47, 0x40862e42
        s_mov_b32 s48, 0xd52d3052
        s_mov_b32 s49, 0xc0874910
        s_mov_b32 s50, 0x00000000
        s_mov_b32 s51, 0x3ff00000
        s_mov_b32 s52, 0x00000000
        s_mov_b32 s53, 0x3ff00000
        s_mov_b32 s54, 0x00000000
        s_mov_b32 s55, 0x3fe00000
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fc55555
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fa55555
        s_mov_b32 s60, 0x11111111
        s_mov_b32 s61, 0x3f811111
        s_mov_b32 s62, 0x16c16c17
        s_mov_b32 s63, 0x3f56c16c
        s_mov_b32 s64, 0x1a01a01a
        s_mov_b32 s65, 0x3f2a01a0
        s_mov_b32 s66, 0x1a01a01a
        s_mov_b32 s67, 0x3efa01a0
        s_mov_b32 s68, 0xa556c734
        s_mov_b32 s69, 0x3ec71de3
        s_mov_b32 s70, 0xb7789f5c
        s_mov_b32 s71, 0x3e927e4f
        s_mov_b32 s72, 0x67f544e4
        s_mov_b32 s73, 0x3e5ae645
        s_mov_b32 s74, 0xeff8d898
        s_mov_b32 s75, 0x3e21eed8
        s_mov_b32 s76, 0x13a86d09
        s_mov_b32 s77, 0x3de61246
        // pass 1: each lane's maximum from -inf
        v_mov_b32 v3, 0xff800000
        s_mov_b32 s20, 0
.Lmaximum:
        v_add_nc_u32 v4, s20, v1
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_and_saveexec_b32 s21, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[16:17]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_gt_f32 vcc_lo, v5, v3
        v_cndmask_b32 v3, v3, v5, vcc_lo
        s_mov_b32 exec_lo, s21
        s_add_u32 s20, s20, 32
        s_cmp_lt_u32 s20, s9
        s_cbranch_scc1 .Lmaximum
        // the lanes folded in order: s22 = m
        v_readlane_b32 s22, v3, 0
        s_mov_b32 s24, 1
.Lfold:
        v_readlane_b32 s25, v3, s24
        v_cmp_gt_f32_e64 s26, s25, s22
        s_cmp_lg_u32 s26, 0
        s_cselect_b32 s22, s25, s22
        s_add_u32 s24, s24, 1
        s_cmp_lt_u32 s24, 32
        s_cbranch_scc1 .Lfold
        // m = x0 where x0 is NaN (a NaN is never greater, so only the first is kept)
        v_mov_b32 v4, 0
        global_load_dword v5, v4, s[16:17]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_readfirstlane_b32 s23, v5
        v_cmp_u_f32_e64 s26, s23, s23
        s_cmp_lg_u32 s26, 0
        s_cselect_b32 s22, s23, s22
        // pass 2: s = the sum of the e from +0, one lane after another
        v_mov_b32 v10, 0
        s_mov_b32 s20, 0
.Lsum:
        v_add_nc_u32 v4, s20, v1
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_and_saveexec_b32 s21, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[16:17]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // d = x - m, rounded to f32; e = f32(tenta_exp(f64(d)))
        v_subrev_f32 v5, s22, v5
        v_cvt_f64_f32 v[6:7], v5
        // tenta-exp: the special cases' masks (NaN, above the overflow, below the underflow bound)
        v_cmp_u_f64_e64 s34, v[6:7], v[6:7]
        v_cmp_lt_f64_e64 s35, s[46:47], v[6:7]
        v_cmp_gt_f64_e64 s36, s[48:49], v[6:7]
        // k = floor(x * INV_LN2 + 0.5)
        v_mul_f64 v[8:9], s[40:41], v[6:7]
        v_add_f64 v[8:9], 0.5, v[8:9]
        v_floor_f64 v[8:9], v[8:9]
        v_cvt_i32_f64 v11, v[8:9]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mul_f64 v[12:13], s[42:43], v[8:9]
        v_add_f64 v[12:13], v[6:7], -v[12:13]
        v_mul_f64 v[14:15], s[44:45], v[8:9]
        v_add_f64 v[12:13], v[12:13], -v[14:15]
        // Horner from c13 down: p = c13, then p = p * r + c for c12 ... c0
        v_mov_b32 v14, s76
        v_mov_b32 v15, s77
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[74:75], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[72:73], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[70:71], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[68:69], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[66:67], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[64:65], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[62:63], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[60:61], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[58:59], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[56:57], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[54:55], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[52:53], v[14:15]
        v_mul_f64 v[14:15], v[14:15], v[12:13]
        v_add_f64 v[14:15], s[50:51], v[14:15]
        // the scaling: v16 = a, v17 = b, then p = (p * 2^a) * 2^b
        v_mov_b32 v16, v11
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0x3ff
        v_add_nc_u32 v22, 0xfffffc01, v11
        v_cmp_lt_i32 vcc_lo, 0x3ff, v11
        v_cndmask_b32 v16, v16, v18, vcc_lo
        v_cndmask_b32 v17, v17, v22, vcc_lo
        v_mov_b32 v18, 0xfffffc18
        v_add_nc_u32 v22, 0x3e8, v11
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v11
        v_cndmask_b32 v16, v16, v22, vcc_lo
        v_cndmask_b32 v17, v17, v18, vcc_lo
        // 2^a and 2^b from their exponent bits
        v_add_nc_u32 v16, 0x3ff, v16
        v_lshlrev_b32 v19, 20, v16
        v_mov_b32 v18, 0
        v_add_nc_u32 v17, 0x3ff, v17
        v_lshlrev_b32 v21, 20, v17
        v_mov_b32 v20, 0
        v_mul_f64 v[14:15], v[14:15], v[18:19]
        v_mul_f64 v[14:15], v[14:15], v[20:21]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v14, v14, 0, s36
        v_cndmask_b32_e64 v15, v15, 0, s36
        v_cndmask_b32_e64 v14, v14, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v15, v15, v22, s35
        v_cndmask_b32_e64 v14, v14, v6, s34
        v_cndmask_b32_e64 v15, v15, v7, s34
        v_cvt_f32_f64 v5, v[14:15]
        // e kept in the destination, so the quotient pass reads it instead of computing it again
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        // the chunk's e added in ascending order: s26 = its length
        s_sub_u32 s26, s9, s20
        s_min_u32 s26, s26, 32
        s_mov_b32 s24, 0
.Lsum_lane:
        v_readlane_b32 s25, v5, s24
        v_add_f32 v10, s25, v10
        s_add_u32 s24, s24, 1
        s_cmp_lt_u32 s24, s26
        s_cbranch_scc1 .Lsum_lane
        s_add_u32 s20, s20, 32
        s_cmp_lt_u32 s20, s9
        s_cbranch_scc1 .Lsum
        // pass 3: y = e / s, e read back from the destination (each lane its own elements)
        s_wait_storecnt 0x0
        s_mov_b32 s20, 0
.Lquotient:
        v_add_nc_u32 v4, s20, v1
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_and_saveexec_b32 s21, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[18:19]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_div_scale_f32 v12, null, v10, v10, v5
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v5, v10, v5
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v5, v12, v10, v5
        global_store_dword v4, v5, s[18:19]
        s_mov_b32 exec_lo, s21
        s_add_u32 s20, s20, 32
        s_cmp_lt_u32 s20, s9
        s_cbranch_scc1 .Lquotient
.Ldone:
        s_endpgm
