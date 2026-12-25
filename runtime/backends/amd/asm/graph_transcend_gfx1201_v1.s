// =============================================================================
// File: graph_transcend_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph transcendental pass: Erf-13 (tenta-erf v2, binary32), Tanh-13, Sin-7, Cos-7, Exp-13 and Softplus-1 (tenta-tanh, tenta-sin, tenta-cos, tenta-exp and tenta-softplus v1 in IEEE binary64, rounded once to binary32), every step one rounded operation in the definition's order and none fused, one f32 element a thread, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_transcend_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s8 count, s9 operation (0 Erf, 1 Tanh, 2 Sin, 3 Cos, 4 Exp, 5 Softplus)
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s12, ttmp9, 8
        v_add_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_cmp_eq_u32 s9, 0
        s_cbranch_scc1 .Lerf
        // the binary64 operators: x widened exactly
        v_cvt_f64_f32 v[4:5], v3
        s_cmp_eq_u32 s9, 1
        s_cbranch_scc1 .Ltanh
        s_cmp_eq_u32 s9, 2
        s_cbranch_scc1 .Lsin
        s_cmp_eq_u32 s9, 3
        s_cbranch_scc1 .Lcos
        s_cmp_eq_u32 s9, 4
        s_cbranch_scc1 .Lexp
        // softplus: y = tenta_exp(x)
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s40, 0xfefa39ef
        s_mov_b32 s41, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[40:41], v[8:9]
        s_mov_b32 s42, 0xd52d3052
        s_mov_b32 s43, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[42:43], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s44, 0x652b82fe
        s_mov_b32 s45, 0x3ff71547
        v_mul_f64 v[12:13], s[44:45], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s46, 0xfee00000
        s_mov_b32 s47, 0x3fe62e42
        v_mul_f64 v[16:17], s[46:47], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s48, 0x35793c76
        s_mov_b32 s49, 0x3dea39ef
        v_mul_f64 v[18:19], s[48:49], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0xeff8d898
        s_mov_b32 s51, 0x3e21eed8
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x67f544e4
        s_mov_b32 s53, 0x3e5ae645
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0xb7789f5c
        s_mov_b32 s55, 0x3e927e4f
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0xa556c734
        s_mov_b32 s57, 0x3ec71de3
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x1a01a01a
        s_mov_b32 s59, 0x3efa01a0
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x1a01a01a
        s_mov_b32 s61, 0x3f2a01a0
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x16c16c17
        s_mov_b32 s63, 0x3f56c16c
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x11111111
        s_mov_b32 s65, 0x3f811111
        v_add_f64 v[10:11], s[64:65], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s66, 0x55555555
        s_mov_b32 s67, 0x3fa55555
        v_add_f64 v[10:11], s[66:67], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fc55555
        v_add_f64 v[10:11], s[68:69], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3fe00000
        v_add_f64 v[10:11], s[70:71], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[42:43], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40430000
        s_wait_alu 0xfffe
        v_cmp_le_f64_e64 s31, s[44:45], v[4:5]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0xc0440000
        s_wait_alu 0xfffe
        v_cmp_ge_f64_e64 s32, s[46:47], v[4:5]
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x3fb00000
        s_wait_alu 0xfffe
        v_cmp_gt_f64_e64 s33, s[48:49], v[10:11]
        // y < 0.0625: y * P(y)
        v_mov_b32 v28, 0x00000000
        v_mov_b32 v29, 0xbfb00000
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s50, 0x11111111
        s_mov_b32 s51, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[50:51], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s52, 0x92492492
        s_mov_b32 s53, 0xbfb24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[52:53], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s54, 0x13b13b14
        s_mov_b32 s55, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[54:55], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0xbfb55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[56:57], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s58, 0x745d1746
        s_mov_b32 s59, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[58:59], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s60, 0x9999999a
        s_mov_b32 s61, 0xbfb99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[60:61], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[62:63], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0xbfc00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[64:65], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s66, 0x92492492
        s_mov_b32 s67, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[66:67], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0xbfc55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[68:69], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s70, 0x9999999a
        s_mov_b32 s71, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[70:71], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0xbfd00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[40:41], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[42:43], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[44:45], v[28:29]
        v_mul_f64 v[28:29], v[28:29], v[10:11]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[28:29], s[46:47], v[28:29]
        v_mul_f64 v[28:29], v[10:11], v[28:29]
        // otherwise ln(u), u = 1 + y = m * 2^e with m in [sqrt(2)/2, sqrt(2))
        v_add_f64 v[30:31], 1.0, v[10:11]
        v_bfe_u32 v36, v31, 20, 11
        v_add_nc_u32 v36, 0xfffffc01, v36
        v_mov_b32 v32, v30
        v_and_b32 v33, 0x000fffff, v31
        v_or_b32 v33, 0x3ff00000, v33
        s_mov_b32 s48, 0x667f3bcd
        s_mov_b32 s49, 0x3ff6a09e
        s_wait_alu 0xfffe
        v_cmp_lt_f64_e32 vcc_lo, s[48:49], v[32:33]
        v_mul_f64 v[34:35], 0.5, v[32:33]
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v34, vcc_lo
        v_cndmask_b32 v33, v33, v35, vcc_lo
        v_add_nc_u32 v37, 1, v36
        v_cndmask_b32 v36, v36, v37, vcc_lo
        // s = (m - 1) / (m + 1); ln m = (2 s) * P(s * s)
        v_add_f64 v[38:39], -1.0, v[32:33]
        v_add_f64 v[40:41], 1.0, v[32:33]
        v_div_scale_f64 v[50:51], null, v[40:41], v[40:41], v[38:39]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[38:39], v[40:41], v[38:39]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[42:43], v[60:61], v[40:41], v[38:39]
        v_mul_f64 v[44:45], v[42:43], v[42:43]
        v_mov_b32 v46, 0x590b2164
        v_mov_b32 v47, 0x3fa642c8
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s50, 0x18618618
        s_mov_b32 s51, 0x3fa86186
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[50:51], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s52, 0xbca1af28
        s_mov_b32 s53, 0x3faaf286
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[52:53], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s54, 0x1e1e1e1e
        s_mov_b32 s55, 0x3fae1e1e
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[54:55], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fb11111
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[56:57], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s58, 0x13b13b14
        s_mov_b32 s59, 0x3fb3b13b
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[58:59], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s60, 0x745d1746
        s_mov_b32 s61, 0x3fb745d1
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[60:61], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s62, 0x1c71c71c
        s_mov_b32 s63, 0x3fbc71c7
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[62:63], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s64, 0x92492492
        s_mov_b32 s65, 0x3fc24924
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[64:65], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s66, 0x9999999a
        s_mov_b32 s67, 0x3fc99999
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[66:67], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s68, 0x55555555
        s_mov_b32 s69, 0x3fd55555
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[68:69], v[46:47]
        v_mul_f64 v[46:47], v[46:47], v[44:45]
        s_mov_b32 s70, 0x00000000
        s_mov_b32 s71, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[46:47], s[70:71], v[46:47]
        v_mul_f64 v[42:43], 2.0, v[42:43]
        v_mul_f64 v[30:31], v[42:43], v[46:47]
        // ln u = e * LN2_HI + (e * LN2_LO + ln m)
        v_cvt_f64_i32 v[48:49], v36
        s_mov_b32 s40, 0x35793c76
        s_mov_b32 s41, 0x3dea39ef
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[40:41], v[48:49]
        v_add_f64 v[30:31], v[44:45], v[30:31]
        s_mov_b32 s42, 0xfee00000
        s_mov_b32 s43, 0x3fe62e42
        s_wait_alu 0xfffe
        v_mul_f64 v[44:45], s[42:43], v[48:49]
        v_add_f64 v[6:7], v[44:45], v[30:31]
        // the series below 0.0625, e^x from -40 down, x from 38 up, NaN itself
        v_cndmask_b32_e64 v6, v6, v28, s33
        v_cndmask_b32_e64 v7, v7, v29, s33
        v_cndmask_b32_e64 v6, v6, v10, s32
        v_cndmask_b32_e64 v7, v7, v11, s32
        v_cndmask_b32_e64 v6, v6, v4, s31
        v_cndmask_b32_e64 v7, v7, v5, s31
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Lround
.Ltanh:
        // tanh: the masks of NaN and x < 0; a = x < 0 ? -x : x
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        v_cmp_gt_f64_e64 s31, 0, v[4:5]
        v_mov_b32 v28, v4
        v_mov_b32 v29, v5
        v_xor_b32 v34, 0x80000000, v29
        v_cndmask_b32_e64 v29, v29, v34, s31
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0x40340000
        v_cmp_le_f64_e64 s32, s[44:45], v[28:29]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3fb00000
        v_cmp_gt_f64_e64 s33, s[46:47], v[28:29]
        // a < 0.0625: y = x * P(x * x)
        v_mul_f64 v[30:31], v[4:5], v[4:5]
        v_mov_b32 v32, 0x452b75e3
        v_mov_b32 v33, 0xbf57da36
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s48, 0x0e157de0
        s_mov_b32 s49, 0x3f6d6d3d
        v_add_f64 v[32:33], s[48:49], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s50, 0x55e6c23d
        s_mov_b32 s51, 0xbf8226e3
        v_add_f64 v[32:33], s[50:51], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s52, 0x882c10fa
        s_mov_b32 s53, 0x3f9664f4
        v_add_f64 v[32:33], s[52:53], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s54, 0x1ba1ba1c
        s_mov_b32 s55, 0xbfaba1ba
        v_add_f64 v[32:33], s[54:55], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3fc11111
        v_add_f64 v[32:33], s[56:57], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfd55555
        v_add_f64 v[32:33], s[58:59], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        v_add_f64 v[32:33], s[60:61], v[32:33]
        v_mul_f64 v[32:33], v[4:5], v[32:33]
        // otherwise: e = tenta_exp(2 * a), y = 1 - 2 / (e + 1), the sign of x
        v_mul_f64 v[8:9], 2.0, v[28:29]
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_add_f64 v[38:39], 1.0, v[10:11]
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x40000000
        v_div_scale_f64 v[50:51], null, v[38:39], v[38:39], v[36:37]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[36:37], v[38:39], v[36:37]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[40:41], v[60:61], v[38:39], v[36:37]
        v_add_f64 v[6:7], 1.0, -v[40:41]
        v_xor_b32 v34, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v34, s31
        // the series below 0.0625, +-1 from 20, NaN itself
        v_cndmask_b32_e64 v6, v6, v32, s33
        v_cndmask_b32_e64 v7, v7, v33, s33
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x3ff00000
        v_xor_b32 v34, 0x80000000, v37
        v_cndmask_b32_e64 v37, v37, v34, s31
        v_cndmask_b32_e64 v6, v6, v36, s32
        v_cndmask_b32_e64 v7, v7, v37, s32
        v_cndmask_b32_e64 v6, v6, v4, s30
        v_cndmask_b32_e64 v7, v7, v5, s30
        s_branch .Lround
.Lsin:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s66, 0x00000000
        s_mov_b32 s67, 0x42700000
        v_cmp_nlt_f64_e64 s30, v[28:29], s[66:67]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s68, 0x6dc9c883
        s_mov_b32 s69, 0x3fe45f30
        v_mul_f64 v[30:31], s[68:69], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s70, 0x54400000
        s_mov_b32 s71, 0x3ff921fb
        v_mul_f64 v[34:35], s[70:71], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s40, 0x1a600000
        s_mov_b32 s41, 0x3dd0b461
        v_mul_f64 v[34:35], s[40:41], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s42, 0x2e000000
        s_mov_b32 s43, 0x3ba3198a
        v_mul_f64 v[34:35], s[42:43], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s44, 0x7030ad4a
        s_mov_b32 s45, 0x3ce952c7
        v_add_f64 v[38:39], s[44:45], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s46, 0xe733b81f
        s_mov_b32 s47, 0xbd6ae7f3
        v_add_f64 v[38:39], s[46:47], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s48, 0x13a86d09
        s_mov_b32 s49, 0x3de61246
        v_add_f64 v[38:39], s[48:49], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s50, 0x67f544e4
        s_mov_b32 s51, 0xbe5ae645
        v_add_f64 v[38:39], s[50:51], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s52, 0xa556c734
        s_mov_b32 s53, 0x3ec71de3
        v_add_f64 v[38:39], s[52:53], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s54, 0x1a01a01a
        s_mov_b32 s55, 0xbf2a01a0
        v_add_f64 v[38:39], s[54:55], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s56, 0x11111111
        s_mov_b32 s57, 0x3f811111
        v_add_f64 v[38:39], s[56:57], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0xbfc55555
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s62, 0xe733b81f
        s_mov_b32 s63, 0x3d2ae7f3
        v_add_f64 v[40:41], s[62:63], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s64, 0xa8c07c9d
        s_mov_b32 s65, 0xbda93974
        v_add_f64 v[40:41], s[64:65], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s66, 0xeff8d898
        s_mov_b32 s67, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[66:67], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s68, 0xb7789f5c
        s_mov_b32 s69, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[68:69], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s70, 0x1a01a01a
        s_mov_b32 s71, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[70:71], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s40, 0x16c16c17
        s_mov_b32 s41, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[40:41], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s42, 0x55555555
        s_mov_b32 s43, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0x00000000
        s_mov_b32 s45, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0x00000000
        s_mov_b32 s47, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[46:47], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v38
        v_mov_b32 v7, v39
        v_cndmask_b32_e64 v6, v6, v40, s31
        v_cndmask_b32_e64 v7, v7, v41, s31
        // sin negates in quadrants 2 and 3
        v_and_b32 v43, 2, v42
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v43, s32
        // sin(+-0) = +-0
        v_cmp_eq_f64_e64 s33, 0, v[4:5]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v6, v6, v4, s33
        v_cndmask_b32_e64 v7, v7, v5, s33
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Lround
.Lcos:
        // the masks: outside the definition (NaN, an infinity, |x| >= 2^40)
        v_mov_b32 v28, v4
        v_and_b32 v29, 0x7fffffff, v5
        s_mov_b32 s48, 0x00000000
        s_mov_b32 s49, 0x42700000
        v_cmp_nlt_f64_e64 s30, v[28:29], s[48:49]
        // k = floor(x * 2/pi + 0.5); r = ((x - k * pio2_1) - k * pio2_2) - k * pio2_3
        s_mov_b32 s50, 0x6dc9c883
        s_mov_b32 s51, 0x3fe45f30
        v_mul_f64 v[30:31], s[50:51], v[4:5]
        v_add_f64 v[30:31], 0.5, v[30:31]
        v_floor_f64 v[30:31], v[30:31]
        s_mov_b32 s52, 0x54400000
        s_mov_b32 s53, 0x3ff921fb
        v_mul_f64 v[34:35], s[52:53], v[30:31]
        v_add_f64 v[32:33], v[4:5], -v[34:35]
        s_mov_b32 s54, 0x1a600000
        s_mov_b32 s55, 0x3dd0b461
        v_mul_f64 v[34:35], s[54:55], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        s_mov_b32 s56, 0x2e000000
        s_mov_b32 s57, 0x3ba3198a
        v_mul_f64 v[34:35], s[56:57], v[30:31]
        v_add_f64 v[32:33], v[32:33], -v[34:35]
        // the quadrant k mod 4 (exact: k - 4 * floor(k / 4)), as an integer
        v_mul_f64 v[34:35], 0.25, v[30:31]
        v_floor_f64 v[34:35], v[34:35]
        v_mul_f64 v[34:35], 4.0, v[34:35]
        v_add_f64 v[34:35], v[30:31], -v[34:35]
        v_cvt_i32_f64 v42, v[34:35]
        // sin(r) = r * S(r * r), cos(r) = C(r * r)
        v_mul_f64 v[36:37], v[32:33], v[32:33]
        v_mov_b32 v38, 0x46814157
        v_mov_b32 v39, 0xbc62f49b
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s58, 0x7030ad4a
        s_mov_b32 s59, 0x3ce952c7
        v_add_f64 v[38:39], s[58:59], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s60, 0xe733b81f
        s_mov_b32 s61, 0xbd6ae7f3
        v_add_f64 v[38:39], s[60:61], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s62, 0x13a86d09
        s_mov_b32 s63, 0x3de61246
        v_add_f64 v[38:39], s[62:63], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s64, 0x67f544e4
        s_mov_b32 s65, 0xbe5ae645
        v_add_f64 v[38:39], s[64:65], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s66, 0xa556c734
        s_mov_b32 s67, 0x3ec71de3
        v_add_f64 v[38:39], s[66:67], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s68, 0x1a01a01a
        s_mov_b32 s69, 0xbf2a01a0
        v_add_f64 v[38:39], s[68:69], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s70, 0x11111111
        s_mov_b32 s71, 0x3f811111
        v_add_f64 v[38:39], s[70:71], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s40, 0x55555555
        s_mov_b32 s41, 0xbfc55555
        v_add_f64 v[38:39], s[40:41], v[38:39]
        v_mul_f64 v[38:39], v[38:39], v[36:37]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3ff00000
        v_add_f64 v[38:39], s[42:43], v[38:39]
        v_mul_f64 v[38:39], v[32:33], v[38:39]
        v_mov_b32 v40, 0x63b97d97
        v_mov_b32 v41, 0xbca68278
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s44, 0xe733b81f
        s_mov_b32 s45, 0x3d2ae7f3
        v_add_f64 v[40:41], s[44:45], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s46, 0xa8c07c9d
        s_mov_b32 s47, 0xbda93974
        v_add_f64 v[40:41], s[46:47], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s48, 0xeff8d898
        s_mov_b32 s49, 0x3e21eed8
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[48:49], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s50, 0xb7789f5c
        s_mov_b32 s51, 0xbe927e4f
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[50:51], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s52, 0x1a01a01a
        s_mov_b32 s53, 0x3efa01a0
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[52:53], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s54, 0x16c16c17
        s_mov_b32 s55, 0xbf56c16c
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[54:55], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[56:57], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s58, 0x00000000
        s_mov_b32 s59, 0xbfe00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[58:59], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[36:37]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[40:41], s[60:61], v[40:41]
        // odd quadrants take the other polynomial
        v_and_b32 v43, 1, v42
        v_cmp_ne_u32_e64 s31, 0, v43
        v_mov_b32 v6, v40
        v_mov_b32 v7, v41
        v_cndmask_b32_e64 v6, v6, v38, s31
        v_cndmask_b32_e64 v7, v7, v39, s31
        // cos negates in quadrants 1 and 2: bit 0 xor bit 1
        v_lshrrev_b32 v43, 1, v42
        v_xor_b32 v43, v43, v42
        v_and_b32 v43, 1, v43
        v_cmp_ne_u32_e64 s32, 0, v43
        v_xor_b32 v43, 0x80000000, v7
        v_cndmask_b32_e64 v7, v7, v43, s32
        // outside the definition: NaN
        v_mov_b32 v34, 0x00000000
        v_mov_b32 v35, 0x7ff80000
        v_cndmask_b32_e64 v6, v6, v34, s30
        v_cndmask_b32_e64 v7, v7, v35, s30
        s_branch .Lround
.Lexp:
        v_mov_b32 v8, v4
        v_mov_b32 v9, v5
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s62, 0xfefa39ef
        s_mov_b32 s63, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[62:63], v[8:9]
        s_mov_b32 s64, 0xd52d3052
        s_mov_b32 s65, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[64:65], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s66, 0x652b82fe
        s_mov_b32 s67, 0x3ff71547
        v_mul_f64 v[12:13], s[66:67], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s68, 0xfee00000
        s_mov_b32 s69, 0x3fe62e42
        v_mul_f64 v[16:17], s[68:69], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s70, 0x35793c76
        s_mov_b32 s71, 0x3dea39ef
        v_mul_f64 v[18:19], s[70:71], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xeff8d898
        s_mov_b32 s41, 0x3e21eed8
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0x67f544e4
        s_mov_b32 s43, 0x3e5ae645
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0xb7789f5c
        s_mov_b32 s45, 0x3e927e4f
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0xa556c734
        s_mov_b32 s47, 0x3ec71de3
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x1a01a01a
        s_mov_b32 s49, 0x3efa01a0
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x1a01a01a
        s_mov_b32 s51, 0x3f2a01a0
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x16c16c17
        s_mov_b32 s53, 0x3f56c16c
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x11111111
        s_mov_b32 s55, 0x3f811111
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x55555555
        s_mov_b32 s57, 0x3fa55555
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x55555555
        s_mov_b32 s59, 0x3fc55555
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3fe00000
        v_add_f64 v[10:11], s[60:61], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s62, 0x00000000
        s_mov_b32 s63, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[62:63], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s64, 0x00000000
        s_mov_b32 s65, 0x3ff00000
        s_wait_alu 0xfffe
        v_add_f64 v[10:11], s[64:65], v[10:11]
        // the scaling: a and b, then p = (p * 2^a) * 2^b
        v_mov_b32 v20, v14
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0x3ff
        v_add_nc_u32 v23, 0xfffffc01, v14
        v_cmp_lt_i32 vcc_lo, 0x3ff, v14
        v_cndmask_b32 v20, v20, v22, vcc_lo
        v_cndmask_b32 v21, v21, v23, vcc_lo
        v_mov_b32 v22, 0xfffffc18
        v_add_nc_u32 v23, 0x3e8, v14
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v20, v20, v23, vcc_lo
        v_cndmask_b32 v21, v21, v22, vcc_lo
        v_add_nc_u32 v20, 0x3ff, v20
        v_lshlrev_b32 v25, 20, v20
        v_mov_b32 v24, 0
        v_add_nc_u32 v21, 0x3ff, v21
        v_lshlrev_b32 v27, 20, v21
        v_mov_b32 v26, 0
        v_mul_f64 v[10:11], v[10:11], v[24:25]
        v_mul_f64 v[10:11], v[10:11], v[26:27]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v10, v10, 0, s36
        v_cndmask_b32_e64 v11, v11, 0, s36
        v_cndmask_b32_e64 v10, v10, 0, s35
        v_mov_b32 v22, 0x7ff00000
        v_cndmask_b32_e64 v11, v11, v22, s35
        v_cndmask_b32_e64 v10, v10, v8, s34
        v_cndmask_b32_e64 v11, v11, v9, s34
        v_mov_b32 v6, v10
        v_mov_b32 v7, v11
.Lround:
        // rounded once to binary32
        v_cvt_f32_f64 v3, v[6:7]
        s_branch .Lend
.Lerf:
        // erf: a = |x|, the sign kept apart; a NaN answers itself
        v_cmp_u_f32_e64 s30, v3, v3
        v_and_b32 v28, 0x80000000, v3
        v_and_b32 v29, 0x7fffffff, v3
        // a < 1: z = a * a, t = z * 2 - 1, y = a * near(t)
        v_mul_f32 v30, v29, v29
        v_mul_f32 v30, 2.0, v30
        v_add_f32 v30, -1.0, v30
        v_mov_b32 v31, 0xaf6050a4
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x318e34b9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb3a14f68, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x35a4326c, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xb7931cc9, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x39641552, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbb15c816, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3ca2a1b4, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0xbe0fe8b1, v31
        v_mul_f32 v31, v31, v30
        v_add_f32 v31, 0x3f7728f6, v31
        v_mul_f32 v31, v29, v31
        // otherwise: t = a * scale - shift, y = min(far(t), 1)
        v_mul_f32 v30, 0x3f2f57ac, v29
        v_add_f32 v30, 0xbfd7abd6, v30
        v_mov_b32 v32, 0x3964b69f
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x37747a27, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbad4cbbe, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3acf644c, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b5a7ffc, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc13dc7b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bf0d391, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3bd4b623, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbce90c2b, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3d38c34d, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbd388367, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3cfaac72, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0xbc643668, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3b7e27e8, v32
        v_mul_f32 v32, v32, v30
        v_add_f32 v32, 0x3f7fdf03, v32
        v_mov_b32 v33, 1.0
        v_cmp_lt_f32 vcc_lo, 1.0, v32
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the path of a, then the saturation from 3.92 (+inf included)
        v_cmp_gt_f32 vcc_lo, 1.0, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v31, vcc_lo
        v_cmp_le_f32 vcc_lo, 0x407ae148, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v32, v32, v33, vcc_lo
        // the sign put back; a NaN answers itself
        v_or_b32 v32, v32, v28
        v_cndmask_b32_e64 v3, v32, v3, s30
.Lend:
        global_store_dword v2, v3, s[4:5]
.Ldone:
        s_endpgm
