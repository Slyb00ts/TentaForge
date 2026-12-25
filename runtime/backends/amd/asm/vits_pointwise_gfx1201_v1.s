// =============================================================================
// File: vits_pointwise_gfx1201_v1.s
// Description: Project-owned gfx1201 Piper VITS pointwise steps, f32, one element a thread: sums, ReLU, the leaky ReLU, a correctly rounded division, the flow's affine, a copy, the channel flip, the scaled embedding, and tanh, GELU, the WaveNet gate and the prior's expansion with the contract's binary64 exp, tanh and erf (tenta-numerics, never fused); single- and double-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj vits_pointwise_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] a, s[8:9] b, s[10:11] c, s12 n, s13 operation, s14..s19 p0..p5
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s20, ttmp9, 8
        v_add_u32 v1, s20, v0
        v_cmp_gt_u32 vcc_lo, s12, v1
        s_and_saveexec_b32 s21, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v2, 2, v1
        s_cmp_eq_u32 s13, 1
        s_cbranch_scc1 .Lsub
        s_cmp_eq_u32 s13, 2
        s_cbranch_scc1 .Lrelu
        s_cmp_eq_u32 s13, 3
        s_cbranch_scc1 .Lleaky
        s_cmp_eq_u32 s13, 4
        s_cbranch_scc1 .Ldivide
        s_cmp_eq_u32 s13, 5
        s_cbranch_scc1 .Laffine
        s_cmp_eq_u32 s13, 6
        s_cbranch_scc1 .Lcopy
        s_cmp_eq_u32 s13, 7
        s_cbranch_scc1 .Lflip
        s_cmp_eq_u32 s13, 8
        s_cbranch_scc1 .Lembed
        s_cmp_eq_u32 s13, 9
        s_cbranch_scc1 .Ltanh
        s_cmp_eq_u32 s13, 10
        s_cbranch_scc1 .Lgelu
        s_cmp_eq_u32 s13, 11
        s_cbranch_scc1 .Lgate
        s_cmp_eq_u32 s13, 12
        s_cbranch_scc1 .Lexpand
        // add: a + b
        global_load_dword v3, v2, s[6:7]
        global_load_dword v4, v2, s[8:9]
        s_wait_loadcnt 0x0
        v_add_f32 v3, v3, v4
        s_branch .Lstore
.Lsub:
        global_load_dword v3, v2, s[6:7]
        global_load_dword v4, v2, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32 v3, v3, v4
        s_branch .Lstore
.Lrelu:
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_max_num_f32 v3, 0, v3
        s_branch .Lstore
.Lleaky:
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v4, s14, v3
        v_cmp_le_f32 vcc_lo, 0, v3
        v_cndmask_b32 v3, v4, v3, vcc_lo
        s_branch .Lstore
.Ldivide:
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v5, s14
        v_div_scale_f32 v6, null, v5, v5, v4
        v_rcp_f32 v7, v6
        v_xor_b32 v6, 0x80000000, v6
        v_fma_f32 v8, v6, v7, 1.0
        v_fmac_f32 v7, v8, v7
        v_div_scale_f32 v8, vcc_lo, v4, v5, v4
        v_mul_f32 v9, v8, v7
        v_fma_f32 v10, v6, v9, v8
        v_fmac_f32 v9, v10, v7
        v_fmac_f32 v8, v6, v9
        v_div_fmas_f32 v6, v8, v7, v9
        v_div_fixup_f32 v3, v6, v5, v4
        s_branch .Lstore
.Laffine:
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_subrev_f32 v3, s14, v3
        v_mul_f32 v3, s15, v3
        s_branch .Lstore
.Lcopy:
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lstore
.Lflip:
        // ch = i / cols, t = i - ch * cols; the source row is rows - 1 - ch
        v_lshlrev_b32 v4, 1, v1
        v_mul_hi_u32 v4, v4, s16
        v_lshrrev_b32 v4, s17, v4
        v_mul_lo_u32 v5, v4, s15
        v_sub_nc_u32 v5, v1, v5
        s_sub_u32 s22, s14, 1
        v_sub_nc_u32 v4, s22, v4
        v_mul_lo_u32 v4, v4, s15
        v_add_nc_u32 v4, v4, v5
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v3, v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_branch .Lstore
.Lembed:
        // ch = i / T, t = i - ch * T; the value is table[ids[t] * H + ch] * scale
        v_lshlrev_b32 v4, 1, v1
        v_mul_hi_u32 v4, v4, s16
        v_lshrrev_b32 v4, s17, v4
        v_mul_lo_u32 v5, v4, s15
        v_sub_nc_u32 v5, v1, v5
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v6, v5, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_lo_u32 v6, v6, s14
        v_add_nc_u32 v6, v6, v4
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v3, v6, s[6:7]
        s_wait_loadcnt 0x0
        v_mul_f32 v3, s18, v3
        s_branch .Lstore
.Ltanh:
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f64_f32 v[32:33], v3
        // tenta-tanh: a = |x|
        v_mov_b32 v36, v32
        v_and_b32 v37, 0x7fffffff, v33
        // the series: x * P(x * x), Horner from c7
        v_mul_f64 v[38:39], v[32:33], v[32:33]
        v_mov_b32 v40, 0x452b75e3
        v_mov_b32 v41, 0xbf57da36
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x0e157de0
        v_mov_b32 v43, 0x3f6d6d3d
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x55e6c23d
        v_mov_b32 v43, 0xbf8226e3
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x882c10fa
        v_mov_b32 v43, 0x3f9664f4
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x1ba1ba1c
        v_mov_b32 v43, 0xbfaba1ba
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x11111111
        v_mov_b32 v43, 0x3fc11111
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x55555555
        v_mov_b32 v43, 0xbfd55555
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x00000000
        v_mov_b32 v43, 0x3ff00000
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[44:45], v[32:33], v[40:41]
        // the exponential form: e = tenta_exp(2a), y = 1 - 2 / (e + 1), x's sign
        v_add_f64 v[46:47], v[36:37], v[36:37]
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[46:47], v[46:47]
        v_mov_b32 v58, 0xfefa39ef
        v_mov_b32 v59, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[58:59], v[46:47]
        v_mov_b32 v58, 0xd52d3052
        v_mov_b32 v59, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[58:59], v[46:47]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v58, 0x652b82fe
        v_mov_b32 v59, 0x3ff71547
        v_mul_f64 v[60:61], v[58:59], v[46:47]
        v_add_f64 v[60:61], 0.5, v[60:61]
        v_floor_f64 v[60:61], v[60:61]
        v_cvt_i32_f64 v70, v[60:61]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v58, 0xfee00000
        v_mov_b32 v59, 0x3fe62e42
        v_mul_f64 v[62:63], v[58:59], v[60:61]
        v_add_f64 v[62:63], v[46:47], -v[62:63]
        v_mov_b32 v58, 0x35793c76
        v_mov_b32 v59, 0x3dea39ef
        v_mul_f64 v[64:65], v[58:59], v[60:61]
        v_add_f64 v[62:63], v[62:63], -v[64:65]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v48, 0x13a86d09
        v_mov_b32 v49, 0x3de61246
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0xeff8d898
        v_mov_b32 v59, 0x3e21eed8
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x67f544e4
        v_mov_b32 v59, 0x3e5ae645
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0xb7789f5c
        v_mov_b32 v59, 0x3e927e4f
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0xa556c734
        v_mov_b32 v59, 0x3ec71de3
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x1a01a01a
        v_mov_b32 v59, 0x3efa01a0
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x1a01a01a
        v_mov_b32 v59, 0x3f2a01a0
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x16c16c17
        v_mov_b32 v59, 0x3f56c16c
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x11111111
        v_mov_b32 v59, 0x3f811111
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x55555555
        v_mov_b32 v59, 0x3fa55555
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x55555555
        v_mov_b32 v59, 0x3fc55555
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3fe00000
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3ff00000
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3ff00000
        v_add_f64 v[48:49], v[58:59], v[48:49]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v64, v70
        v_mov_b32 v65, 0
        v_mov_b32 v71, 0x3ff
        v_add_nc_u32 v68, 0xfffffc01, v70
        v_cmp_lt_i32 vcc_lo, 0x3ff, v70
        v_cndmask_b32 v64, v64, v71, vcc_lo
        v_cndmask_b32 v65, v65, v68, vcc_lo
        v_mov_b32 v71, 0xfffffc18
        v_add_nc_u32 v68, 0x3e8, v70
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v64, v68, vcc_lo
        v_cndmask_b32 v65, v65, v71, vcc_lo
        v_add_nc_u32 v64, 0x3ff, v64
        v_lshlrev_b32 v67, 20, v64
        v_mov_b32 v66, 0
        v_add_nc_u32 v65, 0x3ff, v65
        v_lshlrev_b32 v69, 20, v65
        v_mov_b32 v68, 0
        v_mul_f64 v[48:49], v[48:49], v[66:67]
        v_mul_f64 v[48:49], v[48:49], v[68:69]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v48, v48, 0, s42
        v_cndmask_b32_e64 v49, v49, 0, s42
        v_cndmask_b32_e64 v48, v48, 0, s41
        v_mov_b32 v71, 0x7ff00000
        v_cndmask_b32_e64 v49, v49, v71, s41
        v_cndmask_b32_e64 v48, v48, v46, s40
        v_cndmask_b32_e64 v49, v49, v47, s40
        v_add_f64 v[50:51], 1.0, v[48:49]
        v_mov_b32 v52, 0x00000000
        v_mov_b32 v53, 0x40000000
        v_div_scale_f64 v[72:73], null, v[50:51], v[50:51], v[52:53]
        v_rcp_f64 v[74:75], v[72:73]
        s_nop 3
        v_fma_f64 v[76:77], -v[72:73], v[74:75], 1.0
        v_fma_f64 v[74:75], v[74:75], v[76:77], v[74:75]
        v_fma_f64 v[76:77], -v[72:73], v[74:75], 1.0
        v_fma_f64 v[74:75], v[74:75], v[76:77], v[74:75]
        v_div_scale_f64 v[78:79], vcc_lo, v[52:53], v[50:51], v[52:53]
        v_mul_f64 v[80:81], v[78:79], v[74:75]
        v_fma_f64 v[82:83], -v[72:73], v[80:81], v[78:79]
        v_fma_f64 v[80:81], v[82:83], v[74:75], v[80:81]
        v_fma_f64 v[82:83], -v[72:73], v[80:81], v[78:79]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[82:83], v[82:83], v[74:75], v[80:81]
        v_div_fixup_f64 v[54:55], v[82:83], v[50:51], v[52:53]
        v_add_f64 v[56:57], 1.0, -v[54:55]
        v_cmp_gt_f64_e64 s45, 0, v[32:33]
        v_xor_b32 v42, 0x80000000, v57
        v_cndmask_b32_e64 v57, v57, v42, s45
        // the series below 0.0625, +-1 from 20, NaN itself
        v_mov_b32 v42, 0x00000000
        v_mov_b32 v43, 0x3fb00000
        v_cmp_gt_f64_e64 s44, v[42:43], v[36:37]
        v_mov_b32 v42, 0x00000000
        v_mov_b32 v43, 0x40340000
        v_cmp_le_f64_e64 s43, v[42:43], v[36:37]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v34, v56, v44, s44
        v_cndmask_b32_e64 v35, v57, v45, s44
        v_mov_b32 v42, 0x3ff00000
        v_mov_b32 v43, 0xbff00000
        v_cndmask_b32_e64 v42, v42, v43, s45
        v_cndmask_b32_e64 v34, v34, 0, s43
        v_cndmask_b32_e64 v35, v35, v42, s43
        v_cmp_u_f64_e64 s43, v[32:33], v[32:33]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v34, v34, v32, s43
        v_cndmask_b32_e64 v35, v35, v33, s43
        v_cvt_f32_f64 v3, v[34:35]
        s_branch .Lstore
.Lgelu:
        global_load_dword v3, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v32, 0x3fb504f3
        v_div_scale_f32 v35, null, v32, v32, v3
        v_rcp_f32 v36, v35
        v_xor_b32 v35, 0x80000000, v35
        v_fma_f32 v37, v35, v36, 1.0
        v_fmac_f32 v36, v37, v36
        v_div_scale_f32 v37, vcc_lo, v3, v32, v3
        v_mul_f32 v38, v37, v36
        v_fma_f32 v39, v35, v38, v37
        v_fmac_f32 v38, v39, v36
        v_fmac_f32 v37, v35, v38
        v_div_fmas_f32 v35, v37, v36, v38
        v_div_fixup_f32 v33, v35, v32, v3
        // erf: z = |x|, t = 1 / (1 + 0.5 z)
        v_cvt_f64_f32 v[40:41], v33
        v_and_b32 v41, 0x7fffffff, v41
        v_mul_f64 v[42:43], 0.5, v[40:41]
        v_add_f64 v[44:45], 1.0, v[42:43]
        v_mov_b32 v46, 0x00000000
        v_mov_b32 v47, 0x3ff00000
        v_div_scale_f64 v[72:73], null, v[44:45], v[44:45], v[46:47]
        v_rcp_f64 v[74:75], v[72:73]
        s_nop 3
        v_fma_f64 v[76:77], -v[72:73], v[74:75], 1.0
        v_fma_f64 v[74:75], v[74:75], v[76:77], v[74:75]
        v_fma_f64 v[76:77], -v[72:73], v[74:75], 1.0
        v_fma_f64 v[74:75], v[74:75], v[76:77], v[74:75]
        v_div_scale_f64 v[78:79], vcc_lo, v[46:47], v[44:45], v[46:47]
        v_mul_f64 v[80:81], v[78:79], v[74:75]
        v_fma_f64 v[82:83], -v[72:73], v[80:81], v[78:79]
        v_fma_f64 v[80:81], v[82:83], v[74:75], v[80:81]
        v_fma_f64 v[82:83], -v[72:73], v[80:81], v[78:79]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[82:83], v[82:83], v[74:75], v[80:81]
        v_div_fixup_f64 v[48:49], v[82:83], v[44:45], v[46:47]
        // the inner polynomial, innermost first: acc = c + t * acc
        v_mov_b32 v50, 0xaf76a5a4
        v_mov_b32 v51, 0x3fc5df28
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0x3185defd
        v_mov_b32 v53, 0xbfea4f12
        v_add_f64 v[50:51], v[52:53], v[50:51]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0x0453a1be
        v_mov_b32 v53, 0x3ff7d0f6
        v_add_f64 v[50:51], v[52:53], v[50:51]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0xa6063980
        v_mov_b32 v53, 0xbff229cb
        v_add_f64 v[50:51], v[52:53], v[50:51]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0x76231ce6
        v_mov_b32 v53, 0x3fd1d8f9
        v_add_f64 v[50:51], v[52:53], v[50:51]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0x82aaeaa5
        v_mov_b32 v53, 0xbfc7d849
        v_add_f64 v[50:51], v[52:53], v[50:51]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0x17dec3f0
        v_mov_b32 v53, 0x3fb8c6d9
        v_add_f64 v[50:51], v[52:53], v[50:51]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0x677960ea
        v_mov_b32 v53, 0x3fd7f11f
        v_add_f64 v[50:51], v[52:53], v[50:51]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_mov_b32 v52, 0xd48d3588
        v_mov_b32 v53, 0x3ff00018
        v_add_f64 v[50:51], v[52:53], v[50:51]
        // poly = ((-z) * z - 1.26551223) + t * acc
        v_mul_f64 v[54:55], -v[40:41], v[40:41]
        v_mov_b32 v52, 0xc0889bc5
        v_mov_b32 v53, 0xbff43f89
        v_add_f64 v[54:55], v[54:55], v[52:53]
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_add_f64 v[56:57], v[54:55], v[50:51]
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[56:57], v[56:57]
        v_mov_b32 v58, 0xfefa39ef
        v_mov_b32 v59, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[58:59], v[56:57]
        v_mov_b32 v58, 0xd52d3052
        v_mov_b32 v59, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[58:59], v[56:57]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v58, 0x652b82fe
        v_mov_b32 v59, 0x3ff71547
        v_mul_f64 v[60:61], v[58:59], v[56:57]
        v_add_f64 v[60:61], 0.5, v[60:61]
        v_floor_f64 v[60:61], v[60:61]
        v_cvt_i32_f64 v70, v[60:61]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v58, 0xfee00000
        v_mov_b32 v59, 0x3fe62e42
        v_mul_f64 v[62:63], v[58:59], v[60:61]
        v_add_f64 v[62:63], v[56:57], -v[62:63]
        v_mov_b32 v58, 0x35793c76
        v_mov_b32 v59, 0x3dea39ef
        v_mul_f64 v[64:65], v[58:59], v[60:61]
        v_add_f64 v[62:63], v[62:63], -v[64:65]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v50, 0x13a86d09
        v_mov_b32 v51, 0x3de61246
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0xeff8d898
        v_mov_b32 v59, 0x3e21eed8
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x67f544e4
        v_mov_b32 v59, 0x3e5ae645
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0xb7789f5c
        v_mov_b32 v59, 0x3e927e4f
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0xa556c734
        v_mov_b32 v59, 0x3ec71de3
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x1a01a01a
        v_mov_b32 v59, 0x3efa01a0
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x1a01a01a
        v_mov_b32 v59, 0x3f2a01a0
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x16c16c17
        v_mov_b32 v59, 0x3f56c16c
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x11111111
        v_mov_b32 v59, 0x3f811111
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x55555555
        v_mov_b32 v59, 0x3fa55555
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x55555555
        v_mov_b32 v59, 0x3fc55555
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3fe00000
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3ff00000
        v_add_f64 v[50:51], v[58:59], v[50:51]
        v_mul_f64 v[50:51], v[50:51], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3ff00000
        v_add_f64 v[50:51], v[58:59], v[50:51]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v64, v70
        v_mov_b32 v65, 0
        v_mov_b32 v71, 0x3ff
        v_add_nc_u32 v68, 0xfffffc01, v70
        v_cmp_lt_i32 vcc_lo, 0x3ff, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v64, v71, vcc_lo
        v_cndmask_b32 v65, v65, v68, vcc_lo
        v_mov_b32 v71, 0xfffffc18
        v_add_nc_u32 v68, 0x3e8, v70
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v64, v68, vcc_lo
        v_cndmask_b32 v65, v65, v71, vcc_lo
        v_add_nc_u32 v64, 0x3ff, v64
        v_lshlrev_b32 v67, 20, v64
        v_mov_b32 v66, 0
        v_add_nc_u32 v65, 0x3ff, v65
        v_lshlrev_b32 v69, 20, v65
        v_mov_b32 v68, 0
        v_mul_f64 v[50:51], v[50:51], v[66:67]
        v_mul_f64 v[50:51], v[50:51], v[68:69]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v50, v50, 0, s42
        v_cndmask_b32_e64 v51, v51, 0, s42
        v_cndmask_b32_e64 v50, v50, 0, s41
        v_mov_b32 v71, 0x7ff00000
        v_cndmask_b32_e64 v51, v51, v71, s41
        v_cndmask_b32_e64 v50, v50, v56, s40
        v_cndmask_b32_e64 v51, v51, v57, s40
        // erfc = t * exp(poly); value = 1 - erfc, x's sign
        v_mul_f64 v[50:51], v[48:49], v[50:51]
        v_add_f64 v[42:43], 1.0, -v[50:51]
        v_xor_b32 v52, 0x80000000, v43
        v_cmp_le_f32_e64 s40, 0, v33
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v43, v52, v43, s40
        v_cvt_f32_f64 v33, v[42:43]
        v_add_f32 v33, 1.0, v33
        v_mul_f32 v34, 0.5, v3
        v_mul_f32 v3, v34, v33
        s_branch .Lstore
.Lgate:
        // tanh(a[i]) * sigmoid(a[i + n])
        s_lshl_b32 s22, s12, 2
        v_add_nc_u32 v4, s22, v2
        global_load_dword v3, v2, s[6:7]
        global_load_dword v5, v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f64_f32 v[32:33], v3
        // tenta-tanh: a = |x|
        v_mov_b32 v36, v32
        v_and_b32 v37, 0x7fffffff, v33
        // the series: x * P(x * x), Horner from c7
        v_mul_f64 v[38:39], v[32:33], v[32:33]
        v_mov_b32 v40, 0x452b75e3
        v_mov_b32 v41, 0xbf57da36
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x0e157de0
        v_mov_b32 v43, 0x3f6d6d3d
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x55e6c23d
        v_mov_b32 v43, 0xbf8226e3
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x882c10fa
        v_mov_b32 v43, 0x3f9664f4
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x1ba1ba1c
        v_mov_b32 v43, 0xbfaba1ba
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x11111111
        v_mov_b32 v43, 0x3fc11111
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x55555555
        v_mov_b32 v43, 0xbfd55555
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[40:41], v[40:41], v[38:39]
        v_mov_b32 v42, 0x00000000
        v_mov_b32 v43, 0x3ff00000
        v_add_f64 v[40:41], v[42:43], v[40:41]
        v_mul_f64 v[44:45], v[32:33], v[40:41]
        // the exponential form: e = tenta_exp(2a), y = 1 - 2 / (e + 1), x's sign
        v_add_f64 v[46:47], v[36:37], v[36:37]
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[46:47], v[46:47]
        v_mov_b32 v58, 0xfefa39ef
        v_mov_b32 v59, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[58:59], v[46:47]
        v_mov_b32 v58, 0xd52d3052
        v_mov_b32 v59, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[58:59], v[46:47]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v58, 0x652b82fe
        v_mov_b32 v59, 0x3ff71547
        v_mul_f64 v[60:61], v[58:59], v[46:47]
        v_add_f64 v[60:61], 0.5, v[60:61]
        v_floor_f64 v[60:61], v[60:61]
        v_cvt_i32_f64 v70, v[60:61]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v58, 0xfee00000
        v_mov_b32 v59, 0x3fe62e42
        v_mul_f64 v[62:63], v[58:59], v[60:61]
        v_add_f64 v[62:63], v[46:47], -v[62:63]
        v_mov_b32 v58, 0x35793c76
        v_mov_b32 v59, 0x3dea39ef
        v_mul_f64 v[64:65], v[58:59], v[60:61]
        v_add_f64 v[62:63], v[62:63], -v[64:65]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v48, 0x13a86d09
        v_mov_b32 v49, 0x3de61246
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0xeff8d898
        v_mov_b32 v59, 0x3e21eed8
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x67f544e4
        v_mov_b32 v59, 0x3e5ae645
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0xb7789f5c
        v_mov_b32 v59, 0x3e927e4f
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0xa556c734
        v_mov_b32 v59, 0x3ec71de3
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x1a01a01a
        v_mov_b32 v59, 0x3efa01a0
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x1a01a01a
        v_mov_b32 v59, 0x3f2a01a0
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x16c16c17
        v_mov_b32 v59, 0x3f56c16c
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x11111111
        v_mov_b32 v59, 0x3f811111
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x55555555
        v_mov_b32 v59, 0x3fa55555
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x55555555
        v_mov_b32 v59, 0x3fc55555
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3fe00000
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3ff00000
        v_add_f64 v[48:49], v[58:59], v[48:49]
        v_mul_f64 v[48:49], v[48:49], v[62:63]
        v_mov_b32 v58, 0x00000000
        v_mov_b32 v59, 0x3ff00000
        v_add_f64 v[48:49], v[58:59], v[48:49]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v64, v70
        v_mov_b32 v65, 0
        v_mov_b32 v71, 0x3ff
        v_add_nc_u32 v68, 0xfffffc01, v70
        v_cmp_lt_i32 vcc_lo, 0x3ff, v70
        v_cndmask_b32 v64, v64, v71, vcc_lo
        v_cndmask_b32 v65, v65, v68, vcc_lo
        v_mov_b32 v71, 0xfffffc18
        v_add_nc_u32 v68, 0x3e8, v70
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v70
        s_wait_alu 0xfffd
        v_cndmask_b32 v64, v64, v68, vcc_lo
        v_cndmask_b32 v65, v65, v71, vcc_lo
        v_add_nc_u32 v64, 0x3ff, v64
        v_lshlrev_b32 v67, 20, v64
        v_mov_b32 v66, 0
        v_add_nc_u32 v65, 0x3ff, v65
        v_lshlrev_b32 v69, 20, v65
        v_mov_b32 v68, 0
        v_mul_f64 v[48:49], v[48:49], v[66:67]
        v_mul_f64 v[48:49], v[48:49], v[68:69]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v48, v48, 0, s42
        v_cndmask_b32_e64 v49, v49, 0, s42
        v_cndmask_b32_e64 v48, v48, 0, s41
        v_mov_b32 v71, 0x7ff00000
        v_cndmask_b32_e64 v49, v49, v71, s41
        v_cndmask_b32_e64 v48, v48, v46, s40
        v_cndmask_b32_e64 v49, v49, v47, s40
        v_add_f64 v[50:51], 1.0, v[48:49]
        v_mov_b32 v52, 0x00000000
        v_mov_b32 v53, 0x40000000
        v_div_scale_f64 v[72:73], null, v[50:51], v[50:51], v[52:53]
        v_rcp_f64 v[74:75], v[72:73]
        s_nop 3
        v_fma_f64 v[76:77], -v[72:73], v[74:75], 1.0
        v_fma_f64 v[74:75], v[74:75], v[76:77], v[74:75]
        v_fma_f64 v[76:77], -v[72:73], v[74:75], 1.0
        v_fma_f64 v[74:75], v[74:75], v[76:77], v[74:75]
        v_div_scale_f64 v[78:79], vcc_lo, v[52:53], v[50:51], v[52:53]
        v_mul_f64 v[80:81], v[78:79], v[74:75]
        v_fma_f64 v[82:83], -v[72:73], v[80:81], v[78:79]
        v_fma_f64 v[80:81], v[82:83], v[74:75], v[80:81]
        v_fma_f64 v[82:83], -v[72:73], v[80:81], v[78:79]
        s_wait_alu 0xfffd
        v_div_fmas_f64 v[82:83], v[82:83], v[74:75], v[80:81]
        v_div_fixup_f64 v[54:55], v[82:83], v[50:51], v[52:53]
        v_add_f64 v[56:57], 1.0, -v[54:55]
        v_cmp_gt_f64_e64 s45, 0, v[32:33]
        v_xor_b32 v42, 0x80000000, v57
        v_cndmask_b32_e64 v57, v57, v42, s45
        // the series below 0.0625, +-1 from 20, NaN itself
        v_mov_b32 v42, 0x00000000
        v_mov_b32 v43, 0x3fb00000
        v_cmp_gt_f64_e64 s44, v[42:43], v[36:37]
        v_mov_b32 v42, 0x00000000
        v_mov_b32 v43, 0x40340000
        v_cmp_le_f64_e64 s43, v[42:43], v[36:37]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v34, v56, v44, s44
        v_cndmask_b32_e64 v35, v57, v45, s44
        v_mov_b32 v42, 0x3ff00000
        v_mov_b32 v43, 0xbff00000
        v_cndmask_b32_e64 v42, v42, v43, s45
        v_cndmask_b32_e64 v34, v34, 0, s43
        v_cndmask_b32_e64 v35, v35, v42, s43
        v_cmp_u_f64_e64 s43, v[32:33], v[32:33]
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v34, v34, v32, s43
        v_cndmask_b32_e64 v35, v35, v33, s43
        v_cvt_f32_f64 v3, v[34:35]
        v_xor_b32 v32, 0x80000000, v5
        v_cvt_f64_f32 v[40:41], v32
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[40:41], v[40:41]
        v_mov_b32 v44, 0xfefa39ef
        v_mov_b32 v45, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[44:45], v[40:41]
        v_mov_b32 v44, 0xd52d3052
        v_mov_b32 v45, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[44:45], v[40:41]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v44, 0x652b82fe
        v_mov_b32 v45, 0x3ff71547
        v_mul_f64 v[46:47], v[44:45], v[40:41]
        v_add_f64 v[46:47], 0.5, v[46:47]
        v_floor_f64 v[46:47], v[46:47]
        v_cvt_i32_f64 v56, v[46:47]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v44, 0xfee00000
        v_mov_b32 v45, 0x3fe62e42
        v_mul_f64 v[48:49], v[44:45], v[46:47]
        v_add_f64 v[48:49], v[40:41], -v[48:49]
        v_mov_b32 v44, 0x35793c76
        v_mov_b32 v45, 0x3dea39ef
        v_mul_f64 v[50:51], v[44:45], v[46:47]
        v_add_f64 v[48:49], v[48:49], -v[50:51]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v42, 0x13a86d09
        v_mov_b32 v43, 0x3de61246
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0xeff8d898
        v_mov_b32 v45, 0x3e21eed8
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x67f544e4
        v_mov_b32 v45, 0x3e5ae645
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0xb7789f5c
        v_mov_b32 v45, 0x3e927e4f
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0xa556c734
        v_mov_b32 v45, 0x3ec71de3
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x1a01a01a
        v_mov_b32 v45, 0x3efa01a0
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x1a01a01a
        v_mov_b32 v45, 0x3f2a01a0
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x16c16c17
        v_mov_b32 v45, 0x3f56c16c
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x11111111
        v_mov_b32 v45, 0x3f811111
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x55555555
        v_mov_b32 v45, 0x3fa55555
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x55555555
        v_mov_b32 v45, 0x3fc55555
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x00000000
        v_mov_b32 v45, 0x3fe00000
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x00000000
        v_mov_b32 v45, 0x3ff00000
        v_add_f64 v[42:43], v[44:45], v[42:43]
        v_mul_f64 v[42:43], v[42:43], v[48:49]
        v_mov_b32 v44, 0x00000000
        v_mov_b32 v45, 0x3ff00000
        v_add_f64 v[42:43], v[44:45], v[42:43]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v50, v56
        v_mov_b32 v51, 0
        v_mov_b32 v57, 0x3ff
        v_add_nc_u32 v54, 0xfffffc01, v56
        v_cmp_lt_i32 vcc_lo, 0x3ff, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v50, v57, vcc_lo
        v_cndmask_b32 v51, v51, v54, vcc_lo
        v_mov_b32 v57, 0xfffffc18
        v_add_nc_u32 v54, 0x3e8, v56
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v56
        s_wait_alu 0xfffd
        v_cndmask_b32 v50, v50, v54, vcc_lo
        v_cndmask_b32 v51, v51, v57, vcc_lo
        v_add_nc_u32 v50, 0x3ff, v50
        v_lshlrev_b32 v53, 20, v50
        v_mov_b32 v52, 0
        v_add_nc_u32 v51, 0x3ff, v51
        v_lshlrev_b32 v55, 20, v51
        v_mov_b32 v54, 0
        v_mul_f64 v[42:43], v[42:43], v[52:53]
        v_mul_f64 v[42:43], v[42:43], v[54:55]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v42, v42, 0, s42
        v_cndmask_b32_e64 v43, v43, 0, s42
        v_cndmask_b32_e64 v42, v42, 0, s41
        v_mov_b32 v57, 0x7ff00000
        v_cndmask_b32_e64 v43, v43, v57, s41
        v_cndmask_b32_e64 v42, v42, v40, s40
        v_cndmask_b32_e64 v43, v43, v41, s40
        v_cvt_f32_f64 v32, v[42:43]
        v_add_f32 v32, 1.0, v32
        v_mov_b32 v33, 1.0
        v_div_scale_f32 v34, null, v32, v32, v33
        v_rcp_f32 v35, v34
        v_xor_b32 v34, 0x80000000, v34
        v_fma_f32 v36, v34, v35, 1.0
        v_fmac_f32 v35, v36, v35
        v_div_scale_f32 v36, vcc_lo, v33, v32, v33
        v_mul_f32 v37, v36, v35
        v_fma_f32 v38, v34, v37, v36
        v_fmac_f32 v37, v38, v35
        v_fmac_f32 v36, v34, v37
        s_wait_alu 0xfffd
        v_div_fmas_f32 v34, v36, v35, v37
        v_div_fixup_f32 v5, v34, v32, v33
        v_mul_f32 v3, v3, v5
        s_branch .Lstore
.Lexpand:
        // ch = i / F, f = i - ch * F; tok = index[f]
        v_lshlrev_b32 v4, 1, v1
        v_mul_hi_u32 v4, v4, s15
        v_lshrrev_b32 v4, s16, v4
        v_mul_lo_u32 v5, v4, s14
        v_sub_nc_u32 v5, v1, v5
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v2, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // mean at ch * T + tok, log scale at (C + ch) * T + tok
        v_mul_lo_u32 v8, v4, s17
        v_add_nc_u32 v8, v8, v6
        v_lshlrev_b32 v8, 2, v8
        v_add_nc_u32 v9, s18, v4
        v_mul_lo_u32 v9, v9, s17
        v_add_nc_u32 v9, v9, v6
        v_lshlrev_b32 v9, 2, v9
        global_load_dword v3, v8, s[6:7]
        global_load_dword v10, v9, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f64_f32 v[32:33], v10
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s40, v[32:33], v[32:33]
        v_mov_b32 v36, 0xfefa39ef
        v_mov_b32 v37, 0x40862e42
        v_cmp_lt_f64_e64 s41, v[36:37], v[32:33]
        v_mov_b32 v36, 0xd52d3052
        v_mov_b32 v37, 0xc0874910
        v_cmp_gt_f64_e64 s42, v[36:37], v[32:33]
        // k = floor(x * INV_LN2 + 0.5)
        v_mov_b32 v36, 0x652b82fe
        v_mov_b32 v37, 0x3ff71547
        v_mul_f64 v[38:39], v[36:37], v[32:33]
        v_add_f64 v[38:39], 0.5, v[38:39]
        v_floor_f64 v[38:39], v[38:39]
        v_cvt_i32_f64 v48, v[38:39]
        // r = (x - k * LN2_HI) - k * LN2_LO
        v_mov_b32 v36, 0xfee00000
        v_mov_b32 v37, 0x3fe62e42
        v_mul_f64 v[40:41], v[36:37], v[38:39]
        v_add_f64 v[40:41], v[32:33], -v[40:41]
        v_mov_b32 v36, 0x35793c76
        v_mov_b32 v37, 0x3dea39ef
        v_mul_f64 v[42:43], v[36:37], v[38:39]
        v_add_f64 v[40:41], v[40:41], -v[42:43]
        // Horner from c13 down: p = c13, then p = p * r + c
        v_mov_b32 v34, 0x13a86d09
        v_mov_b32 v35, 0x3de61246
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0xeff8d898
        v_mov_b32 v37, 0x3e21eed8
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x67f544e4
        v_mov_b32 v37, 0x3e5ae645
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0xb7789f5c
        v_mov_b32 v37, 0x3e927e4f
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0xa556c734
        v_mov_b32 v37, 0x3ec71de3
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x1a01a01a
        v_mov_b32 v37, 0x3efa01a0
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x1a01a01a
        v_mov_b32 v37, 0x3f2a01a0
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x16c16c17
        v_mov_b32 v37, 0x3f56c16c
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x11111111
        v_mov_b32 v37, 0x3f811111
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x55555555
        v_mov_b32 v37, 0x3fa55555
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x55555555
        v_mov_b32 v37, 0x3fc55555
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x3fe00000
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x3ff00000
        v_add_f64 v[34:35], v[36:37], v[34:35]
        v_mul_f64 v[34:35], v[34:35], v[40:41]
        v_mov_b32 v36, 0x00000000
        v_mov_b32 v37, 0x3ff00000
        v_add_f64 v[34:35], v[36:37], v[34:35]
        // the scaling: (p * 2^a) * 2^b, (a, b) the reference's three branches
        v_mov_b32 v42, v48
        v_mov_b32 v43, 0
        v_mov_b32 v49, 0x3ff
        v_add_nc_u32 v46, 0xfffffc01, v48
        v_cmp_lt_i32 vcc_lo, 0x3ff, v48
        v_cndmask_b32 v42, v42, v49, vcc_lo
        v_cndmask_b32 v43, v43, v46, vcc_lo
        v_mov_b32 v49, 0xfffffc18
        v_add_nc_u32 v46, 0x3e8, v48
        v_cmp_gt_i32 vcc_lo, 0xfffffc03, v48
        s_wait_alu 0xfffd
        v_cndmask_b32 v42, v42, v46, vcc_lo
        v_cndmask_b32 v43, v43, v49, vcc_lo
        v_add_nc_u32 v42, 0x3ff, v42
        v_lshlrev_b32 v45, 20, v42
        v_mov_b32 v44, 0
        v_add_nc_u32 v43, 0x3ff, v43
        v_lshlrev_b32 v47, 20, v43
        v_mov_b32 v46, 0
        v_mul_f64 v[34:35], v[34:35], v[44:45]
        v_mul_f64 v[34:35], v[34:35], v[46:47]
        // below the underflow bound +0, above the overflow bound +inf, NaN itself
        v_cndmask_b32_e64 v34, v34, 0, s42
        v_cndmask_b32_e64 v35, v35, 0, s42
        v_cndmask_b32_e64 v34, v34, 0, s41
        v_mov_b32 v49, 0x7ff00000
        v_cndmask_b32_e64 v35, v35, v49, s41
        v_cndmask_b32_e64 v34, v34, v32, s40
        v_cndmask_b32_e64 v35, v35, v33, s40
        v_cvt_f32_f64 v10, v[34:35]
        // mean + (draw * scale) * noise_scale
        v_mul_f32 v7, v7, v10
        v_mul_f32 v7, s19, v7
        v_add_f32 v3, v3, v7
.Lstore:
        global_store_dword v2, v3, s[4:5]
.Ldone:
        s_endpgm
