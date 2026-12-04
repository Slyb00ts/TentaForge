// =============================================================================
// File: gemma4_soft_cap_gfx1201_v1.s
// Description: Project-owned gfx1201 final logit soft-cap of a sampled row (tenta-soft-cap v1, ABI 71): in place, one f32 element a thread, x finite becomes f32(c * tenta_tanh(x / c)) in IEEE binary64 (the correctly rounded quotient, the transcendental program's tanh, one product, one rounding), a NaN and both infinities kept, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_soft_cap_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] row, s6 count, s7 cap (binary32 bits, finite and above zero)
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s12, ttmp9, 8
        v_add_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s6, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[4:5]
        s_wait_loadcnt 0x0
        // c and x widened exactly; X = x / c, correctly rounded
        v_cvt_f64_f32 v[42:43], s7
        v_cvt_f64_f32 v[44:45], v3
        v_div_scale_f64 v[50:51], null, v[42:43], v[42:43], v[44:45]
        v_rcp_f64 v[52:53], v[50:51]
        s_nop 3
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_fma_f64 v[54:55], -v[50:51], v[52:53], 1.0
        v_fma_f64 v[52:53], v[52:53], v[54:55], v[52:53]
        v_div_scale_f64 v[56:57], vcc_lo, v[44:45], v[42:43], v[44:45]
        v_mul_f64 v[58:59], v[56:57], v[52:53]
        v_fma_f64 v[60:61], -v[50:51], v[58:59], v[56:57]
        v_div_fmas_f64 v[60:61], v[60:61], v[52:53], v[58:59]
        v_div_fixup_f64 v[4:5], v[60:61], v[42:43], v[44:45]
        // tanh: the masks of NaN and x < 0; a = x < 0 ? -x : x
        v_cmp_u_f64_e64 s30, v[4:5], v[4:5]
        v_cmp_gt_f64_e64 s31, 0, v[4:5]
        v_mov_b32 v28, v4
        v_mov_b32 v29, v5
        v_xor_b32 v34, 0x80000000, v29
        v_cndmask_b32_e64 v29, v29, v34, s31
        s_mov_b32 s40, 0x00000000
        s_mov_b32 s41, 0x40340000
        v_cmp_le_f64_e64 s32, s[40:41], v[28:29]
        s_mov_b32 s42, 0x00000000
        s_mov_b32 s43, 0x3fb00000
        v_cmp_gt_f64_e64 s33, s[42:43], v[28:29]
        // a < 0.0625: y = x * P(x * x)
        v_mul_f64 v[30:31], v[4:5], v[4:5]
        v_mov_b32 v32, 0x452b75e3
        v_mov_b32 v33, 0xbf57da36
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s44, 0x0e157de0
        s_mov_b32 s45, 0x3f6d6d3d
        v_add_f64 v[32:33], s[44:45], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s46, 0x55e6c23d
        s_mov_b32 s47, 0xbf8226e3
        v_add_f64 v[32:33], s[46:47], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s48, 0x882c10fa
        s_mov_b32 s49, 0x3f9664f4
        v_add_f64 v[32:33], s[48:49], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s50, 0x1ba1ba1c
        s_mov_b32 s51, 0xbfaba1ba
        v_add_f64 v[32:33], s[50:51], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s52, 0x11111111
        s_mov_b32 s53, 0x3fc11111
        v_add_f64 v[32:33], s[52:53], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s54, 0x55555555
        s_mov_b32 s55, 0xbfd55555
        v_add_f64 v[32:33], s[54:55], v[32:33]
        v_mul_f64 v[32:33], v[32:33], v[30:31]
        s_mov_b32 s56, 0x00000000
        s_mov_b32 s57, 0x3ff00000
        v_add_f64 v[32:33], s[56:57], v[32:33]
        v_mul_f64 v[32:33], v[4:5], v[32:33]
        // otherwise: e = tenta_exp(2 * a), y = 1 - 2 / (e + 1), the sign of x
        v_mul_f64 v[8:9], 2.0, v[28:29]
        // tenta-exp: the masks of NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s34, v[8:9], v[8:9]
        s_mov_b32 s58, 0xfefa39ef
        s_mov_b32 s59, 0x40862e42
        v_cmp_lt_f64_e64 s35, s[58:59], v[8:9]
        s_mov_b32 s60, 0xd52d3052
        s_mov_b32 s61, 0xc0874910
        v_cmp_gt_f64_e64 s36, s[60:61], v[8:9]
        // k = floor(x * INV_LN2 + 0.5)
        s_mov_b32 s62, 0x652b82fe
        s_mov_b32 s63, 0x3ff71547
        v_mul_f64 v[12:13], s[62:63], v[8:9]
        v_add_f64 v[12:13], 0.5, v[12:13]
        v_floor_f64 v[12:13], v[12:13]
        v_cvt_i32_f64 v14, v[12:13]
        // r = (x - k * LN2_HI) - k * LN2_LO
        s_mov_b32 s64, 0xfee00000
        s_mov_b32 s65, 0x3fe62e42
        v_mul_f64 v[16:17], s[64:65], v[12:13]
        v_add_f64 v[16:17], v[8:9], -v[16:17]
        s_mov_b32 s66, 0x35793c76
        s_mov_b32 s67, 0x3dea39ef
        v_mul_f64 v[18:19], s[66:67], v[12:13]
        v_add_f64 v[16:17], v[16:17], -v[18:19]
        // Horner from c13 down
        v_mov_b32 v10, 0x13a86d09
        v_mov_b32 v11, 0x3de61246
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s68, 0xeff8d898
        s_mov_b32 s69, 0x3e21eed8
        v_add_f64 v[10:11], s[68:69], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s70, 0x67f544e4
        s_mov_b32 s71, 0x3e5ae645
        v_add_f64 v[10:11], s[70:71], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s40, 0xb7789f5c
        s_mov_b32 s41, 0x3e927e4f
        v_add_f64 v[10:11], s[40:41], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s42, 0xa556c734
        s_mov_b32 s43, 0x3ec71de3
        v_add_f64 v[10:11], s[42:43], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s44, 0x1a01a01a
        s_mov_b32 s45, 0x3efa01a0
        v_add_f64 v[10:11], s[44:45], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s46, 0x1a01a01a
        s_mov_b32 s47, 0x3f2a01a0
        v_add_f64 v[10:11], s[46:47], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s48, 0x16c16c17
        s_mov_b32 s49, 0x3f56c16c
        v_add_f64 v[10:11], s[48:49], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s50, 0x11111111
        s_mov_b32 s51, 0x3f811111
        v_add_f64 v[10:11], s[50:51], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s52, 0x55555555
        s_mov_b32 s53, 0x3fa55555
        v_add_f64 v[10:11], s[52:53], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s54, 0x55555555
        s_mov_b32 s55, 0x3fc55555
        v_add_f64 v[10:11], s[54:55], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s56, 0x00000000
        s_mov_b32 s57, 0x3fe00000
        v_add_f64 v[10:11], s[56:57], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s58, 0x00000000
        s_mov_b32 s59, 0x3ff00000
        v_add_f64 v[10:11], s[58:59], v[10:11]
        v_mul_f64 v[10:11], v[10:11], v[16:17]
        s_mov_b32 s60, 0x00000000
        s_mov_b32 s61, 0x3ff00000
        v_add_f64 v[10:11], s[60:61], v[10:11]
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
        // y = c * tanh(x / c), rounded once to binary32
        v_mul_f64 v[6:7], v[42:43], v[6:7]
        v_cvt_f32_f64 v46, v[6:7]
        // a NaN and both infinities stored as they were
        v_and_b32 v47, 0x7fffffff, v3
        v_cmp_gt_u32 vcc_lo, 0x7f800000, v47
        v_cndmask_b32 v3, v3, v46, vcc_lo
        global_store_dword v2, v3, s[4:5]
.Ldone:
        s_endpgm
