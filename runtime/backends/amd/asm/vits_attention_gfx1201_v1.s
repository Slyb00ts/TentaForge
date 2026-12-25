// =============================================================================
// File: vits_attention_gfx1201_v1.s
// Description: Project-owned gfx1201 Piper VITS windowed relative-position attention, f32: one wave a query and head, the scaled query in local memory, each key's dot product and its relative term summed from +0 in channel order, the maximum, e = f32(tenta-exp(f64(s - max))), the e summed from +0 in key order one lane after another, the quotients correctly rounded, then each channel's sum over the keys in order of p * (v + rv); single- and double-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj vits_attention_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] q, s[6:7] k, s[8:9] v, s[10:11] emb_k, s[12:13] emb_v, s[14:15] dst
        // s16 T, s17 kc, s18 W, s19 scale, s20/s21 T's divisor
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // s24 = head, s25 = i
        s_lshl_b32 s24, ttmp9, 1
        s_mul_hi_u32 s24, s24, s20
        s_lshr_b32 s24, s24, s21
        s_mul_i32 s25, s24, s16
        s_sub_u32 s25, ttmp9, s25
        // s26 = T in bytes; s27 = the head's first row (head * kc); q, k, v, dst move to it
        s_lshl_b32 s26, s16, 2
        s_mul_i32 s27, s24, s17
        s_mul_i32 s28, s27, s26
        s_add_u32 s4, s4, s28
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s28
        s_addc_u32 s7, s7, 0
        s_add_u32 s8, s8, s28
        s_addc_u32 s9, s9, 0
        s_add_u32 s14, s14, s28
        s_addc_u32 s15, s15, 0
        // s29 = kc * 4, a relative row in bytes
        s_lshl_b32 s29, s17, 2
        // the scaled query into local memory: q[c][i] * scale at 4c
        s_lshl_b32 s30, s25, 2
        v_mov_b32 v1, v0
.Lquery:
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lqueried
        v_mul_lo_u32 v2, v1, s26
        v_add_nc_u32 v2, s30, v2
        global_load_dword v3, v2, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v3, s19, v3
        v_lshlrev_b32 v2, 2, v1
        ds_store_b32 v2, v3
        v_add_nc_u32 v1, 32, v1
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        s_branch .Lquery
.Lqueried:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // the scores: key j = lane + 32 n; v10 = the running maximum from -inf
        v_mov_b32 v10, 0xff800000
        v_mov_b32 v1, v0
        s_sub_u32 s32, s25, s18
.Lscore:
        v_cmp_gt_u32 vcc_lo, s16, v1
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lscored
        // s = sum over c of q'[c] * k[c][j]
        v_mov_b32 v3, 0
        v_lshlrev_b32 v2, 2, v1
        v_mov_b32 v9, 0
        s_mov_b32 s33, 0
.Lkey:
        global_load_dword v11, v2, s[6:7]
        v_add_nc_u32 v2, s26, v2
        global_load_dword v12, v2, s[6:7]
        v_add_nc_u32 v2, s26, v2
        global_load_dword v13, v2, s[6:7]
        v_add_nc_u32 v2, s26, v2
        global_load_dword v14, v2, s[6:7]
        v_add_nc_u32 v2, s26, v2
        ds_load_b128 v[15:18], v9
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v4, v15, v11
        v_add_f32 v3, v3, v4
        v_mul_f32 v4, v16, v12
        v_add_f32 v3, v3, v4
        v_mul_f32 v4, v17, v13
        v_add_f32 v3, v3, v4
        v_mul_f32 v4, v18, v14
        v_add_f32 v3, v3, v4
        v_add_nc_u32 v9, 16, v9
        s_wait_alu 0xfffe
        s_add_u32 s33, s33, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s17
        s_cbranch_scc1 .Lkey
        // where |j - i| <= W: s = s + sum over c of q'[c] * emb_k[j - i + W][c]
        v_subrev_nc_u32 v5, s32, v1
        s_lshl_b32 s34, s18, 1
        s_wait_alu 0xfffe
        v_cmp_ge_u32 vcc_lo, s34, v5
        s_and_saveexec_b32 s35, vcc_lo
        s_cbranch_execz .Lunrelated
        v_mul_lo_u32 v2, v5, s29
        v_mov_b32 v6, 0
        v_mov_b32 v9, 0
        s_mov_b32 s33, 0
.Lrelative:
        global_load_dword v11, v2, s[10:11] offset:0
        global_load_dword v12, v2, s[10:11] offset:4
        global_load_dword v13, v2, s[10:11] offset:8
        global_load_dword v14, v2, s[10:11] offset:12
        ds_load_b128 v[15:18], v9
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_mul_f32 v4, v15, v11
        v_add_f32 v6, v6, v4
        v_mul_f32 v4, v16, v12
        v_add_f32 v6, v6, v4
        v_mul_f32 v4, v17, v13
        v_add_f32 v6, v6, v4
        v_mul_f32 v4, v18, v14
        v_add_f32 v6, v6, v4
        v_add_nc_u32 v2, 16, v2
        v_add_nc_u32 v9, 16, v9
        s_wait_alu 0xfffe
        s_add_u32 s33, s33, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s17
        s_cbranch_scc1 .Lrelative
        v_add_f32 v3, v3, v6
.Lunrelated:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s35
        // the score into local memory; the lane's maximum
        v_lshlrev_b32 v2, 2, v1
        ds_store_b32 v2, v3 offset:512
        v_max_num_f32 v10, v10, v3
        v_add_nc_u32 v1, 32, v1
        s_mov_b32 exec_lo, s31
        s_branch .Lscore
.Lscored:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // the lanes' maxima folded: s36 = max (order-free; a NaN is ignored as f32::max does)
        v_readlane_b32 s36, v10, 0
        s_mov_b32 s33, 1
.Lfold:
        s_wait_alu 0xfffe
        v_readlane_b32 s37, v10, s33
        s_wait_alu 0xf1ff
        v_max_num_f32_e64 v11, s36, s37
        v_readfirstlane_b32 s36, v11
        s_add_u32 s33, s33, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, 32
        s_cbranch_scc1 .Lfold
        // e = exp(s - max) into local memory; sum from +0 one key after another (v20)
        v_mov_b32 v20, 0
        s_mov_b32 s38, 0
.Lexp:
        v_add_nc_u32 v1, s38, v0
        v_cmp_gt_u32 vcc_lo, s16, v1
        s_and_saveexec_b32 s31, vcc_lo
        v_lshlrev_b32 v2, 2, v1
        ds_load_b32 v3, v2 offset:512
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_wait_alu 0xf1ff
        v_subrev_f32 v3, s36, v3
        v_cvt_f64_f32 v[40:41], v3
        // tenta-exp: NaN, above the overflow and below the underflow bound
        v_cmp_u_f64_e64 s44, v[40:41], v[40:41]
        v_mov_b32 v44, 0xfefa39ef
        v_mov_b32 v45, 0x40862e42
        v_cmp_lt_f64_e64 s45, v[44:45], v[40:41]
        v_mov_b32 v44, 0xd52d3052
        v_mov_b32 v45, 0xc0874910
        v_cmp_gt_f64_e64 s46, v[44:45], v[40:41]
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
        v_cndmask_b32_e64 v42, v42, 0, s46
        v_cndmask_b32_e64 v43, v43, 0, s46
        v_cndmask_b32_e64 v42, v42, 0, s45
        v_mov_b32 v57, 0x7ff00000
        v_cndmask_b32_e64 v43, v43, v57, s45
        v_cndmask_b32_e64 v42, v42, v40, s44
        v_cndmask_b32_e64 v43, v43, v41, s44
        v_cvt_f32_f64 v3, v[42:43]
        ds_store_b32 v2, v3 offset:512
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        // this chunk's e added in key order: s39 = its length
        s_sub_u32 s39, s16, s38
        s_wait_alu 0xfffe
        s_min_u32 s39, s39, 32
        s_mov_b32 s33, 0
.Lsum:
        s_wait_alu 0xfffe
        v_readlane_b32 s37, v3, s33
        s_wait_alu 0xf1ff
        v_add_f32 v20, s37, v20
        s_add_u32 s33, s33, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s39
        s_cbranch_scc1 .Lsum
        s_add_u32 s38, s38, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s38, s16
        s_cbranch_scc1 .Lexp
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // p = e / sum, correctly rounded
        v_mov_b32 v1, v0
.Lquotient:
        v_cmp_gt_u32 vcc_lo, s16, v1
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lquotients
        v_lshlrev_b32 v2, 2, v1
        ds_load_b32 v4, v2 offset:512
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_div_scale_f32 v11, null, v20, v20, v4
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v4, v20, v4
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v3, v11, v20, v4
        ds_store_b32 v2, v3 offset:512
        v_add_nc_u32 v1, 32, v1
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        s_branch .Lquotient
.Lquotients:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // the output: channel c = lane + 32 u, sum over j of p[j] * (v[c][j] + rv[c])
        v_mov_b32 v1, v0
.Lchannel:
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s31, vcc_lo
        s_cbranch_execz .Lchannels
        v_mov_b32 v3, 0
        v_mul_lo_u32 v2, v1, s26
        v_lshlrev_b32 v7, 2, v1
        v_mov_b32 v9, 0
        s_mov_b32 s33, 0
.Lvalue:
        global_load_dword v4, v2, s[8:9]
        ds_load_b32 v5, v9 offset:512
        v_mov_b32 v6, 0
        // rv where |j - i| <= W: emb_v[j - i + W][c]
        s_wait_alu 0xfffe
        s_sub_u32 s34, s33, s32
        s_lshl_b32 s35, s18, 1
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s34, s35
        s_cbranch_scc1 .Lnorelative
        s_mul_i32 s34, s34, s29
        s_wait_alu 0xfffe
        v_add_nc_u32 v8, s34, v7
        global_load_dword v6, v8, s[12:13]
.Lnorelative:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v4, v4, v6
        v_mul_f32 v4, v5, v4
        v_add_f32 v3, v3, v4
        v_add_nc_u32 v2, 4, v2
        v_add_nc_u32 v9, 4, v9
        s_add_u32 s33, s33, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s33, s16
        s_cbranch_scc1 .Lvalue
        v_mul_lo_u32 v2, v1, s26
        v_add_nc_u32 v2, s30, v2
        global_store_dword v2, v3, s[14:15]
        v_add_nc_u32 v1, 32, v1
        s_mov_b32 exec_lo, s31
        s_branch .Lchannel
.Lchannels:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s31
        s_endpgm
