// =============================================================================
// File: whisper_gemm_w1x1s8_gfx1201_v1.s
// Description: gfx1201 Whisper half-precision product C = W x X^T on v_wmma_f32_16x16x16_f16, strided and batched, one wave a workgroup, with a bias, GELU, residual and half or transposed-half epilogue.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_gemm_w1x1s8_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] W, s[6:7] X, s[8:9] C, s[10:11] bias, s[12:13] residual
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        // s16 N, s17 M, s18 K, s19 ldw, s20 ldx, s21 ldc, s22 flags, s23 tiles along N
        s_load_dwordx8 s[16:23], s[0:1], 0x28
        // s24 tiles a batch, s25 .. s27 the batch strides of W, X and C
        s_load_dwordx4 s[24:27], s[0:1], 0x48
        s_wait_kmcnt 0x0
        s_mov_b32 s28, ttmp9
        v_mov_b32 v5, s28
        v_cvt_f32_u32 v3, s24
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v4, v5
        v_mul_f32 v3, v4, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v4, s24, v3
        v_sub_u32 v4, v5, v4
        v_cmp_ge_u32 vcc_lo, v4, s24
        v_mov_b32 v5, s24
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_sub_u32 v4, v4, v5
        v_mov_b32 v5, 1
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_add_u32 v3, v3, v5
        v_readfirstlane_b32 s29, v3
        v_mov_b32 v7, v4
        v_cvt_f32_u32 v5, s23
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s23, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s23
        v_mov_b32 v7, s23
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s30, v5
        v_readfirstlane_b32 s31, v6
        // s32 the first n, s33 the first m
        s_mul_i32 s32, s31, 16
        s_mul_i32 s33, s30, 16
        // the batch's operands
        s_mul_i32 s35, s29, s25
        s_lshl_b32 s35, s35, 1
        s_add_u32 s4, s4, s35
        s_addc_u32 s5, s5, 0
        s_mul_i32 s35, s29, s26
        s_lshl_b32 s35, s35, 1
        s_add_u32 s6, s6, s35
        s_addc_u32 s7, s7, 0
        s_mul_i32 s35, s29, s27
        s_and_b32 s36, s22, 6
        s_cmp_eq_u32 s36, 0
        s_cselect_b32 s36, 2, 1
        s_lshl_b32 s37, s35, s36
        s_add_u32 s8, s8, s37
        s_addc_u32 s9, s9, 0
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_base
        s_lshl_b32 s37, s35, 2
        s_add_u32 s12, s12, s37
        s_addc_u32 s13, s13, 0
.Lno_residual_base:
        // v1 the lane's row in a tile, v2 its half of a k step, v7 that half's bytes
        v_and_b32 v1, 15, v0
        v_lshrrev_b32 v2, 4, v0
        v_lshlrev_b32 v7, 4, v2
        s_add_i32 s35, s16, -1
        s_add_i32 s36, s17, -1
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 0, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v144, v3, v7
        v_add_u32 v3, s33, v1
        v_add_u32 v3, 0, v3
        v_min_u32 v3, s36, v3
        v_mul_lo_u32 v3, v3, s20
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v145, v3, v7
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        // s34 the stages of k; one stage is always in flight ahead of the products
        s_lshr_b32 s34, s18, 7
        global_load_dwordx4 v[16:19], v144, s[4:5] offset:0
        global_load_dwordx4 v[48:51], v145, s[6:7] offset:0
        global_load_dwordx4 v[20:23], v144, s[4:5] offset:32
        global_load_dwordx4 v[52:55], v145, s[6:7] offset:32
        global_load_dwordx4 v[24:27], v144, s[4:5] offset:64
        global_load_dwordx4 v[56:59], v145, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v144, s[4:5] offset:96
        global_load_dwordx4 v[60:63], v145, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v144, s[4:5] offset:128
        global_load_dwordx4 v[64:67], v145, s[6:7] offset:128
        global_load_dwordx4 v[36:39], v144, s[4:5] offset:160
        global_load_dwordx4 v[68:71], v145, s[6:7] offset:160
        global_load_dwordx4 v[40:43], v144, s[4:5] offset:192
        global_load_dwordx4 v[72:75], v145, s[6:7] offset:192
        global_load_dwordx4 v[44:47], v144, s[4:5] offset:224
        global_load_dwordx4 v[76:79], v145, s[6:7] offset:224
        s_add_u32 s4, s4, 256
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 256
        s_addc_u32 s7, s7, 0
.Lstep_a:
        s_wait_alu 0xfffe
        s_sub_u32 s34, s34, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s34, 0
        s_cbranch_scc1 .Llast_a
        global_load_dwordx4 v[80:83], v144, s[4:5] offset:0
        global_load_dwordx4 v[112:115], v145, s[6:7] offset:0
        global_load_dwordx4 v[84:87], v144, s[4:5] offset:32
        global_load_dwordx4 v[116:119], v145, s[6:7] offset:32
        global_load_dwordx4 v[88:91], v144, s[4:5] offset:64
        global_load_dwordx4 v[120:123], v145, s[6:7] offset:64
        global_load_dwordx4 v[92:95], v144, s[4:5] offset:96
        global_load_dwordx4 v[124:127], v145, s[6:7] offset:96
        global_load_dwordx4 v[96:99], v144, s[4:5] offset:128
        global_load_dwordx4 v[128:131], v145, s[6:7] offset:128
        global_load_dwordx4 v[100:103], v144, s[4:5] offset:160
        global_load_dwordx4 v[132:135], v145, s[6:7] offset:160
        global_load_dwordx4 v[104:107], v144, s[4:5] offset:192
        global_load_dwordx4 v[136:139], v145, s[6:7] offset:192
        global_load_dwordx4 v[108:111], v144, s[4:5] offset:224
        global_load_dwordx4 v[140:143], v145, s[6:7] offset:224
        s_add_u32 s4, s4, 256
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 256
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x10
        v_wmma_f32_16x16x16_f16 v[8:15], v[16:19], v[48:51], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[20:23], v[52:55], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[24:27], v[56:59], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[28:31], v[60:63], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[64:67], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[36:39], v[68:71], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[72:75], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[44:47], v[76:79], v[8:15]
        s_sub_u32 s34, s34, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s34, 0
        s_cbranch_scc1 .Llast_b
        global_load_dwordx4 v[16:19], v144, s[4:5] offset:0
        global_load_dwordx4 v[48:51], v145, s[6:7] offset:0
        global_load_dwordx4 v[20:23], v144, s[4:5] offset:32
        global_load_dwordx4 v[52:55], v145, s[6:7] offset:32
        global_load_dwordx4 v[24:27], v144, s[4:5] offset:64
        global_load_dwordx4 v[56:59], v145, s[6:7] offset:64
        global_load_dwordx4 v[28:31], v144, s[4:5] offset:96
        global_load_dwordx4 v[60:63], v145, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v144, s[4:5] offset:128
        global_load_dwordx4 v[64:67], v145, s[6:7] offset:128
        global_load_dwordx4 v[36:39], v144, s[4:5] offset:160
        global_load_dwordx4 v[68:71], v145, s[6:7] offset:160
        global_load_dwordx4 v[40:43], v144, s[4:5] offset:192
        global_load_dwordx4 v[72:75], v145, s[6:7] offset:192
        global_load_dwordx4 v[44:47], v144, s[4:5] offset:224
        global_load_dwordx4 v[76:79], v145, s[6:7] offset:224
        s_add_u32 s4, s4, 256
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 256
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x10
        v_wmma_f32_16x16x16_f16 v[8:15], v[80:83], v[112:115], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[84:87], v[116:119], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[88:91], v[120:123], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[92:95], v[124:127], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[96:99], v[128:131], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[100:103], v[132:135], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[104:107], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[108:111], v[140:143], v[8:15]
        s_branch .Lstep_a
.Llast_a:
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[16:19], v[48:51], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[20:23], v[52:55], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[24:27], v[56:59], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[28:31], v[60:63], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[32:35], v[64:67], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[36:39], v[68:71], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[72:75], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[44:47], v[76:79], v[8:15]
        s_branch .Lepilogue
.Llast_b:
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[80:83], v[112:115], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[84:87], v[116:119], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[88:91], v[120:123], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[92:95], v[124:127], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[96:99], v[128:131], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[100:103], v[132:135], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[104:107], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[8:15], v[108:111], v[140:143], v[8:15]
.Lepilogue:
        // s38 the ldc in bytes of a half row, for the transposed store
        s_lshl_b32 s38, s21, 1
        // tile 0 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v146, 3, v2
        v_add_u32 v146, s32, v146
        v_add_u32 v146, 0, v146
        v_add_u32 v147, s33, v1
        v_add_u32 v147, 0, v147
        v_cmp_gt_u32 vcc_lo, s16, v146
        v_cmp_gt_u32 s40, s17, v147
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_0_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_0_0
        v_lshlrev_b32 v148, 2, v146
        global_load_dwordx4 v[150:153], v148, s[10:11]
        global_load_dwordx4 v[154:157], v148, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v8, v150
        v_add_f32 v9, v9, v151
        v_add_f32 v10, v10, v152
        v_add_f32 v11, v11, v153
        v_add_f32 v12, v12, v154
        v_add_f32 v13, v13, v155
        v_add_f32 v14, v14, v156
        v_add_f32 v15, v15, v157
.Lno_bias_0_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_0_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_0_0
        v_mul_f32_e64 v158, |v8|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v8, v8, v161
        v_mul_f32 v8, 0.5, v8
        v_mul_f32_e64 v158, |v9|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v9, v9, v161
        v_mul_f32 v9, 0.5, v9
        v_mul_f32_e64 v158, |v10|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v10, v10, v161
        v_mul_f32 v10, 0.5, v10
        v_mul_f32_e64 v158, |v11|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v11, v11, v161
        v_mul_f32 v11, 0.5, v11
        v_mul_f32_e64 v158, |v12|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v12, v12, v161
        v_mul_f32 v12, 0.5, v12
        v_mul_f32_e64 v158, |v13|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v13, v13, v161
        v_mul_f32 v13, 0.5, v13
        v_mul_f32_e64 v158, |v14|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v14, v14, v161
        v_mul_f32 v14, 0.5, v14
        v_mul_f32_e64 v158, |v15|, 0x3f3504f3
        v_mov_b32 v159, 0x38349f61
        v_fma_f32 v159, v159, v158, 0x399100c1
        v_fma_f32 v159, v159, v158, 0x391f6662
        v_fma_f32 v159, v159, v158, 0x3c17e3ef
        v_fma_f32 v159, v159, v158, 0x3d2d3083
        v_fma_f32 v159, v159, v158, 0x3d906eba
        v_fma_f32 v159, v159, v158, 1.0
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_mul_f32 v159, v159, v159
        v_rcp_f32 v160, v159
        v_sub_f32 v161, 2.0, v160
        v_cmp_gt_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, v161, v160, vcc_lo
        v_mul_f32 v15, v15, v161
        v_mul_f32 v15, 0.5, v15
        s_branch .Lno_gelu_0_0
.Lgelu_tanh_0_0:
        v_mul_f32 v158, v8, v8
        v_mul_f32 v158, v158, v8
        v_fma_f32 v158, 0x3d372713, v158, v8
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v8, v8, v158
        v_mul_f32 v158, v9, v9
        v_mul_f32 v158, v158, v9
        v_fma_f32 v158, 0x3d372713, v158, v9
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v9, v9, v158
        v_mul_f32 v158, v10, v10
        v_mul_f32 v158, v158, v10
        v_fma_f32 v158, 0x3d372713, v158, v10
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v10, v10, v158
        v_mul_f32 v158, v11, v11
        v_mul_f32 v158, v158, v11
        v_fma_f32 v158, 0x3d372713, v158, v11
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v11, v11, v158
        v_mul_f32 v158, v12, v12
        v_mul_f32 v158, v158, v12
        v_fma_f32 v158, 0x3d372713, v158, v12
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v12, v12, v158
        v_mul_f32 v158, v13, v13
        v_mul_f32 v158, v158, v13
        v_fma_f32 v158, 0x3d372713, v158, v13
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v13, v13, v158
        v_mul_f32 v158, v14, v14
        v_mul_f32 v158, v158, v14
        v_fma_f32 v158, 0x3d372713, v158, v14
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v14, v14, v158
        v_mul_f32 v158, v15, v15
        v_mul_f32 v158, v158, v15
        v_fma_f32 v158, 0x3d372713, v158, v15
        v_mul_f32 v158, 0xc0135761, v158
        v_exp_f32 v158, v158
        v_add_f32 v158, 1.0, v158
        v_rcp_f32 v158, v158
        v_mul_f32 v15, v15, v158
.Lno_gelu_0_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_0_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v148, v147, s21
        v_add_u32 v148, v148, v146
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_0_0
        v_lshlrev_b32 v148, 2, v148
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_0_0
        global_load_dwordx4 v[150:153], v148, s[12:13]
        global_load_dwordx4 v[154:157], v148, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v150, v8
        v_add_f32 v9, v151, v9
        v_add_f32 v10, v152, v10
        v_add_f32 v11, v153, v11
        v_add_f32 v12, v154, v12
        v_add_f32 v13, v155, v13
        v_add_f32 v14, v156, v14
        v_add_f32 v15, v157, v15
.Lno_residual_0_0:
        global_store_dwordx4 v148, v[8:11], s[8:9]
        global_store_dwordx4 v148, v[12:15], s[8:9] offset:16
        s_branch .Lstored_0_0
.Lhalf_0_0:
        v_lshlrev_b32 v148, 1, v148
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        v_cvt_f16_f32 v13, v13
        v_cvt_f16_f32 v14, v14
        v_cvt_f16_f32 v15, v15
        v_pack_b32_f16 v150, v8, v9
        v_pack_b32_f16 v151, v10, v11
        v_pack_b32_f16 v152, v12, v13
        v_pack_b32_f16 v153, v14, v15
        global_store_dwordx4 v148, v[150:153], s[8:9]
        s_branch .Lstored_0_0
.Ltransposed_0_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v148, v146, s21
        v_add_u32 v148, v148, v147
        v_lshlrev_b32 v148, 1, v148
        v_cvt_f16_f32 v8, v8
        global_store_short v148, v8, s[8:9]
        v_add_u32 v148, s38, v148
        v_cvt_f16_f32 v9, v9
        global_store_short v148, v9, s[8:9]
        v_add_u32 v148, s38, v148
        v_cvt_f16_f32 v10, v10
        global_store_short v148, v10, s[8:9]
        v_add_u32 v148, s38, v148
        v_cvt_f16_f32 v11, v11
        global_store_short v148, v11, s[8:9]
        v_add_u32 v148, s38, v148
        v_cvt_f16_f32 v12, v12
        global_store_short v148, v12, s[8:9]
        v_add_u32 v148, s38, v148
        v_cvt_f16_f32 v13, v13
        global_store_short v148, v13, s[8:9]
        v_add_u32 v148, s38, v148
        v_cvt_f16_f32 v14, v14
        global_store_short v148, v14, s[8:9]
        v_add_u32 v148, s38, v148
        v_cvt_f16_f32 v15, v15
        global_store_short v148, v15, s[8:9]
        v_add_u32 v148, s38, v148
.Lstored_0_0:
.Lskip_0_0:
        s_mov_b32 exec_lo, s41
        s_endpgm
