// =============================================================================
// File: whisper_gemm_w4x1_gfx1201_v1.s
// Description: gfx1201 Whisper half-precision product C = W x X^T on v_wmma_f32_16x16x16_f16, strided and batched, one wave a workgroup, with a bias, GELU, residual and half or transposed-half epilogue.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_gemm_w4x1_gfx1201_v1.s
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
        s_mul_i32 s32, s31, 64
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
        v_add_u32 v80, v3, v7
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 16, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v81, v3, v7
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 32, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v82, v3, v7
        v_add_u32 v3, s32, v1
        v_add_u32 v3, 48, v3
        v_min_u32 v3, s35, v3
        v_mul_lo_u32 v3, v3, s19
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v83, v3, v7
        v_add_u32 v3, s33, v1
        v_add_u32 v3, 0, v3
        v_min_u32 v3, s36, v3
        v_mul_lo_u32 v3, v3, s20
        v_lshlrev_b32 v3, 1, v3
        v_add_u32 v84, v3, v7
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
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        // s34 the stages of k; one stage is always in flight ahead of the products
        s_lshr_b32 s34, s18, 4
        global_load_dwordx4 v[40:43], v80, s[4:5] offset:0
        global_load_dwordx4 v[44:47], v81, s[4:5] offset:0
        global_load_dwordx4 v[48:51], v82, s[4:5] offset:0
        global_load_dwordx4 v[52:55], v83, s[4:5] offset:0
        global_load_dwordx4 v[56:59], v84, s[6:7] offset:0
        s_add_u32 s4, s4, 32
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 32
        s_addc_u32 s7, s7, 0
.Lstep_a:
        s_wait_alu 0xfffe
        s_sub_u32 s34, s34, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s34, 0
        s_cbranch_scc1 .Llast_a
        global_load_dwordx4 v[60:63], v80, s[4:5] offset:0
        global_load_dwordx4 v[64:67], v81, s[4:5] offset:0
        global_load_dwordx4 v[68:71], v82, s[4:5] offset:0
        global_load_dwordx4 v[72:75], v83, s[4:5] offset:0
        global_load_dwordx4 v[76:79], v84, s[6:7] offset:0
        s_add_u32 s4, s4, 32
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 32
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x5
        v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[56:59], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[48:51], v[56:59], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[52:55], v[56:59], v[32:39]
        s_sub_u32 s34, s34, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s34, 0
        s_cbranch_scc1 .Llast_b
        global_load_dwordx4 v[40:43], v80, s[4:5] offset:0
        global_load_dwordx4 v[44:47], v81, s[4:5] offset:0
        global_load_dwordx4 v[48:51], v82, s[4:5] offset:0
        global_load_dwordx4 v[52:55], v83, s[4:5] offset:0
        global_load_dwordx4 v[56:59], v84, s[6:7] offset:0
        s_add_u32 s4, s4, 32
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, 32
        s_addc_u32 s7, s7, 0
        s_wait_loadcnt 0x5
        v_wmma_f32_16x16x16_f16 v[8:15], v[60:63], v[76:79], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[64:67], v[76:79], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[72:75], v[76:79], v[32:39]
        s_branch .Lstep_a
.Llast_a:
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[40:43], v[56:59], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[44:47], v[56:59], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[48:51], v[56:59], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[52:55], v[56:59], v[32:39]
        s_branch .Lepilogue
.Llast_b:
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[60:63], v[76:79], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[64:67], v[76:79], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[68:71], v[76:79], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[72:75], v[76:79], v[32:39]
.Lepilogue:
        // s38 the ldc in bytes of a half row, for the transposed store
        s_lshl_b32 s38, s21, 1
        // tile 0 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v85, 3, v2
        v_add_u32 v85, s32, v85
        v_add_u32 v85, 0, v85
        v_add_u32 v86, s33, v1
        v_add_u32 v86, 0, v86
        v_cmp_gt_u32 vcc_lo, s16, v85
        v_cmp_gt_u32 s40, s17, v86
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_0_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_0_0
        v_lshlrev_b32 v87, 2, v85
        global_load_dwordx4 v[89:92], v87, s[10:11]
        global_load_dwordx4 v[93:96], v87, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v8, v89
        v_add_f32 v9, v9, v90
        v_add_f32 v10, v10, v91
        v_add_f32 v11, v11, v92
        v_add_f32 v12, v12, v93
        v_add_f32 v13, v13, v94
        v_add_f32 v14, v14, v95
        v_add_f32 v15, v15, v96
.Lno_bias_0_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_0_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_0_0
        v_mul_f32_e64 v97, |v8|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v8, v8, v100
        v_mul_f32 v8, 0.5, v8
        v_mul_f32_e64 v97, |v9|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v9, v9, v100
        v_mul_f32 v9, 0.5, v9
        v_mul_f32_e64 v97, |v10|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v10, v10, v100
        v_mul_f32 v10, 0.5, v10
        v_mul_f32_e64 v97, |v11|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v11, v11, v100
        v_mul_f32 v11, 0.5, v11
        v_mul_f32_e64 v97, |v12|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v12, v12, v100
        v_mul_f32 v12, 0.5, v12
        v_mul_f32_e64 v97, |v13|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v13, v13, v100
        v_mul_f32 v13, 0.5, v13
        v_mul_f32_e64 v97, |v14|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v14, v14, v100
        v_mul_f32 v14, 0.5, v14
        v_mul_f32_e64 v97, |v15|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v15, v15, v100
        v_mul_f32 v15, 0.5, v15
        s_branch .Lno_gelu_0_0
.Lgelu_tanh_0_0:
        v_mul_f32 v97, v8, v8
        v_mul_f32 v97, v97, v8
        v_fma_f32 v97, 0x3d372713, v97, v8
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v8, v8, v97
        v_mul_f32 v97, v9, v9
        v_mul_f32 v97, v97, v9
        v_fma_f32 v97, 0x3d372713, v97, v9
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v9, v9, v97
        v_mul_f32 v97, v10, v10
        v_mul_f32 v97, v97, v10
        v_fma_f32 v97, 0x3d372713, v97, v10
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v10, v10, v97
        v_mul_f32 v97, v11, v11
        v_mul_f32 v97, v97, v11
        v_fma_f32 v97, 0x3d372713, v97, v11
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v11, v11, v97
        v_mul_f32 v97, v12, v12
        v_mul_f32 v97, v97, v12
        v_fma_f32 v97, 0x3d372713, v97, v12
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v12, v12, v97
        v_mul_f32 v97, v13, v13
        v_mul_f32 v97, v97, v13
        v_fma_f32 v97, 0x3d372713, v97, v13
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v13, v13, v97
        v_mul_f32 v97, v14, v14
        v_mul_f32 v97, v97, v14
        v_fma_f32 v97, 0x3d372713, v97, v14
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v14, v14, v97
        v_mul_f32 v97, v15, v15
        v_mul_f32 v97, v97, v15
        v_fma_f32 v97, 0x3d372713, v97, v15
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v15, v15, v97
.Lno_gelu_0_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_0_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v87, v86, s21
        v_add_u32 v87, v87, v85
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_0_0
        v_lshlrev_b32 v87, 2, v87
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_0_0
        global_load_dwordx4 v[89:92], v87, s[12:13]
        global_load_dwordx4 v[93:96], v87, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v89, v8
        v_add_f32 v9, v90, v9
        v_add_f32 v10, v91, v10
        v_add_f32 v11, v92, v11
        v_add_f32 v12, v93, v12
        v_add_f32 v13, v94, v13
        v_add_f32 v14, v95, v14
        v_add_f32 v15, v96, v15
.Lno_residual_0_0:
        global_store_dwordx4 v87, v[8:11], s[8:9]
        global_store_dwordx4 v87, v[12:15], s[8:9] offset:16
        s_branch .Lstored_0_0
.Lhalf_0_0:
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v8, v8
        v_cvt_f16_f32 v9, v9
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v11, v11
        v_cvt_f16_f32 v12, v12
        v_cvt_f16_f32 v13, v13
        v_cvt_f16_f32 v14, v14
        v_cvt_f16_f32 v15, v15
        v_pack_b32_f16 v89, v8, v9
        v_pack_b32_f16 v90, v10, v11
        v_pack_b32_f16 v91, v12, v13
        v_pack_b32_f16 v92, v14, v15
        global_store_dwordx4 v87, v[89:92], s[8:9]
        s_branch .Lstored_0_0
.Ltransposed_0_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v87, v85, s21
        v_add_u32 v87, v87, v86
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v8, v8
        global_store_short v87, v8, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v9, v9
        global_store_short v87, v9, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v10, v10
        global_store_short v87, v10, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v11, v11
        global_store_short v87, v11, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v12, v12
        global_store_short v87, v12, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v13, v13
        global_store_short v87, v13, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v14, v14
        global_store_short v87, v14, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v15, v15
        global_store_short v87, v15, s[8:9]
        v_add_u32 v87, s38, v87
.Lstored_0_0:
.Lskip_0_0:
        s_mov_b32 exec_lo, s41
        // tile 1 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v85, 3, v2
        v_add_u32 v85, s32, v85
        v_add_u32 v85, 16, v85
        v_add_u32 v86, s33, v1
        v_add_u32 v86, 0, v86
        v_cmp_gt_u32 vcc_lo, s16, v85
        v_cmp_gt_u32 s40, s17, v86
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_1_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_1_0
        v_lshlrev_b32 v87, 2, v85
        global_load_dwordx4 v[89:92], v87, s[10:11]
        global_load_dwordx4 v[93:96], v87, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v16, v16, v89
        v_add_f32 v17, v17, v90
        v_add_f32 v18, v18, v91
        v_add_f32 v19, v19, v92
        v_add_f32 v20, v20, v93
        v_add_f32 v21, v21, v94
        v_add_f32 v22, v22, v95
        v_add_f32 v23, v23, v96
.Lno_bias_1_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_1_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_1_0
        v_mul_f32_e64 v97, |v16|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v16
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v16, v16, v100
        v_mul_f32 v16, 0.5, v16
        v_mul_f32_e64 v97, |v17|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v17
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v17, v17, v100
        v_mul_f32 v17, 0.5, v17
        v_mul_f32_e64 v97, |v18|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v18
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v18, v18, v100
        v_mul_f32 v18, 0.5, v18
        v_mul_f32_e64 v97, |v19|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v19, v19, v100
        v_mul_f32 v19, 0.5, v19
        v_mul_f32_e64 v97, |v20|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v20
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v20, v20, v100
        v_mul_f32 v20, 0.5, v20
        v_mul_f32_e64 v97, |v21|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v21
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v21, v21, v100
        v_mul_f32 v21, 0.5, v21
        v_mul_f32_e64 v97, |v22|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v22, v22, v100
        v_mul_f32 v22, 0.5, v22
        v_mul_f32_e64 v97, |v23|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v23, v23, v100
        v_mul_f32 v23, 0.5, v23
        s_branch .Lno_gelu_1_0
.Lgelu_tanh_1_0:
        v_mul_f32 v97, v16, v16
        v_mul_f32 v97, v97, v16
        v_fma_f32 v97, 0x3d372713, v97, v16
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v16, v16, v97
        v_mul_f32 v97, v17, v17
        v_mul_f32 v97, v97, v17
        v_fma_f32 v97, 0x3d372713, v97, v17
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v17, v17, v97
        v_mul_f32 v97, v18, v18
        v_mul_f32 v97, v97, v18
        v_fma_f32 v97, 0x3d372713, v97, v18
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v18, v18, v97
        v_mul_f32 v97, v19, v19
        v_mul_f32 v97, v97, v19
        v_fma_f32 v97, 0x3d372713, v97, v19
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v19, v19, v97
        v_mul_f32 v97, v20, v20
        v_mul_f32 v97, v97, v20
        v_fma_f32 v97, 0x3d372713, v97, v20
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v20, v20, v97
        v_mul_f32 v97, v21, v21
        v_mul_f32 v97, v97, v21
        v_fma_f32 v97, 0x3d372713, v97, v21
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v21, v21, v97
        v_mul_f32 v97, v22, v22
        v_mul_f32 v97, v97, v22
        v_fma_f32 v97, 0x3d372713, v97, v22
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v22, v22, v97
        v_mul_f32 v97, v23, v23
        v_mul_f32 v97, v97, v23
        v_fma_f32 v97, 0x3d372713, v97, v23
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v23, v23, v97
.Lno_gelu_1_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_1_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v87, v86, s21
        v_add_u32 v87, v87, v85
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_1_0
        v_lshlrev_b32 v87, 2, v87
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_1_0
        global_load_dwordx4 v[89:92], v87, s[12:13]
        global_load_dwordx4 v[93:96], v87, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v16, v89, v16
        v_add_f32 v17, v90, v17
        v_add_f32 v18, v91, v18
        v_add_f32 v19, v92, v19
        v_add_f32 v20, v93, v20
        v_add_f32 v21, v94, v21
        v_add_f32 v22, v95, v22
        v_add_f32 v23, v96, v23
.Lno_residual_1_0:
        global_store_dwordx4 v87, v[16:19], s[8:9]
        global_store_dwordx4 v87, v[20:23], s[8:9] offset:16
        s_branch .Lstored_1_0
.Lhalf_1_0:
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v17, v17
        v_cvt_f16_f32 v18, v18
        v_cvt_f16_f32 v19, v19
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_pack_b32_f16 v89, v16, v17
        v_pack_b32_f16 v90, v18, v19
        v_pack_b32_f16 v91, v20, v21
        v_pack_b32_f16 v92, v22, v23
        global_store_dwordx4 v87, v[89:92], s[8:9]
        s_branch .Lstored_1_0
.Ltransposed_1_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v87, v85, s21
        v_add_u32 v87, v87, v86
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v16, v16
        global_store_short v87, v16, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v17, v17
        global_store_short v87, v17, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v18, v18
        global_store_short v87, v18, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v19, v19
        global_store_short v87, v19, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v20, v20
        global_store_short v87, v20, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v21, v21
        global_store_short v87, v21, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v22, v22
        global_store_short v87, v22, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v23, v23
        global_store_short v87, v23, s[8:9]
        v_add_u32 v87, s38, v87
.Lstored_1_0:
.Lskip_1_0:
        s_mov_b32 exec_lo, s41
        // tile 2 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v85, 3, v2
        v_add_u32 v85, s32, v85
        v_add_u32 v85, 32, v85
        v_add_u32 v86, s33, v1
        v_add_u32 v86, 0, v86
        v_cmp_gt_u32 vcc_lo, s16, v85
        v_cmp_gt_u32 s40, s17, v86
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_2_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_2_0
        v_lshlrev_b32 v87, 2, v85
        global_load_dwordx4 v[89:92], v87, s[10:11]
        global_load_dwordx4 v[93:96], v87, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v24, v24, v89
        v_add_f32 v25, v25, v90
        v_add_f32 v26, v26, v91
        v_add_f32 v27, v27, v92
        v_add_f32 v28, v28, v93
        v_add_f32 v29, v29, v94
        v_add_f32 v30, v30, v95
        v_add_f32 v31, v31, v96
.Lno_bias_2_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_2_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_2_0
        v_mul_f32_e64 v97, |v24|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v24
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v24, v24, v100
        v_mul_f32 v24, 0.5, v24
        v_mul_f32_e64 v97, |v25|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v25
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v25, v25, v100
        v_mul_f32 v25, 0.5, v25
        v_mul_f32_e64 v97, |v26|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v26
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v26, v26, v100
        v_mul_f32 v26, 0.5, v26
        v_mul_f32_e64 v97, |v27|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v27, v27, v100
        v_mul_f32 v27, 0.5, v27
        v_mul_f32_e64 v97, |v28|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v28
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v28, v28, v100
        v_mul_f32 v28, 0.5, v28
        v_mul_f32_e64 v97, |v29|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v29
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v29, v29, v100
        v_mul_f32 v29, 0.5, v29
        v_mul_f32_e64 v97, |v30|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v30
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v30, v30, v100
        v_mul_f32 v30, 0.5, v30
        v_mul_f32_e64 v97, |v31|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v31, v31, v100
        v_mul_f32 v31, 0.5, v31
        s_branch .Lno_gelu_2_0
.Lgelu_tanh_2_0:
        v_mul_f32 v97, v24, v24
        v_mul_f32 v97, v97, v24
        v_fma_f32 v97, 0x3d372713, v97, v24
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v24, v24, v97
        v_mul_f32 v97, v25, v25
        v_mul_f32 v97, v97, v25
        v_fma_f32 v97, 0x3d372713, v97, v25
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v25, v25, v97
        v_mul_f32 v97, v26, v26
        v_mul_f32 v97, v97, v26
        v_fma_f32 v97, 0x3d372713, v97, v26
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v26, v26, v97
        v_mul_f32 v97, v27, v27
        v_mul_f32 v97, v97, v27
        v_fma_f32 v97, 0x3d372713, v97, v27
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v27, v27, v97
        v_mul_f32 v97, v28, v28
        v_mul_f32 v97, v97, v28
        v_fma_f32 v97, 0x3d372713, v97, v28
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v28, v28, v97
        v_mul_f32 v97, v29, v29
        v_mul_f32 v97, v97, v29
        v_fma_f32 v97, 0x3d372713, v97, v29
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v29, v29, v97
        v_mul_f32 v97, v30, v30
        v_mul_f32 v97, v97, v30
        v_fma_f32 v97, 0x3d372713, v97, v30
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v30, v30, v97
        v_mul_f32 v97, v31, v31
        v_mul_f32 v97, v97, v31
        v_fma_f32 v97, 0x3d372713, v97, v31
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v31, v31, v97
.Lno_gelu_2_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_2_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v87, v86, s21
        v_add_u32 v87, v87, v85
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_2_0
        v_lshlrev_b32 v87, 2, v87
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_2_0
        global_load_dwordx4 v[89:92], v87, s[12:13]
        global_load_dwordx4 v[93:96], v87, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v24, v89, v24
        v_add_f32 v25, v90, v25
        v_add_f32 v26, v91, v26
        v_add_f32 v27, v92, v27
        v_add_f32 v28, v93, v28
        v_add_f32 v29, v94, v29
        v_add_f32 v30, v95, v30
        v_add_f32 v31, v96, v31
.Lno_residual_2_0:
        global_store_dwordx4 v87, v[24:27], s[8:9]
        global_store_dwordx4 v87, v[28:31], s[8:9] offset:16
        s_branch .Lstored_2_0
.Lhalf_2_0:
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v24, v24
        v_cvt_f16_f32 v25, v25
        v_cvt_f16_f32 v26, v26
        v_cvt_f16_f32 v27, v27
        v_cvt_f16_f32 v28, v28
        v_cvt_f16_f32 v29, v29
        v_cvt_f16_f32 v30, v30
        v_cvt_f16_f32 v31, v31
        v_pack_b32_f16 v89, v24, v25
        v_pack_b32_f16 v90, v26, v27
        v_pack_b32_f16 v91, v28, v29
        v_pack_b32_f16 v92, v30, v31
        global_store_dwordx4 v87, v[89:92], s[8:9]
        s_branch .Lstored_2_0
.Ltransposed_2_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v87, v85, s21
        v_add_u32 v87, v87, v86
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v24, v24
        global_store_short v87, v24, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v25, v25
        global_store_short v87, v25, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v26, v26
        global_store_short v87, v26, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v27, v27
        global_store_short v87, v27, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v28, v28
        global_store_short v87, v28, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v29, v29
        global_store_short v87, v29, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v30, v30
        global_store_short v87, v30, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v31, v31
        global_store_short v87, v31, s[8:9]
        v_add_u32 v87, s38, v87
.Lstored_2_0:
.Lskip_2_0:
        s_mov_b32 exec_lo, s41
        // tile 3 0: n = first n + 16i + 8 half, m = first m + 16j + row
        v_lshlrev_b32 v85, 3, v2
        v_add_u32 v85, s32, v85
        v_add_u32 v85, 48, v85
        v_add_u32 v86, s33, v1
        v_add_u32 v86, 0, v86
        v_cmp_gt_u32 vcc_lo, s16, v85
        v_cmp_gt_u32 s40, s17, v86
        s_and_b32 vcc_lo, vcc_lo, s40
        s_wait_alu 0xfffe
        s_and_saveexec_b32 s41, vcc_lo
        s_cbranch_execz .Lskip_3_0
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lno_bias_3_0
        v_lshlrev_b32 v87, 2, v85
        global_load_dwordx4 v[89:92], v87, s[10:11]
        global_load_dwordx4 v[93:96], v87, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v32, v32, v89
        v_add_f32 v33, v33, v90
        v_add_f32 v34, v34, v91
        v_add_f32 v35, v35, v92
        v_add_f32 v36, v36, v93
        v_add_f32 v37, v37, v94
        v_add_f32 v38, v38, v95
        v_add_f32 v39, v39, v96
.Lno_bias_3_0:
        s_bitcmp1_b32 s22, 0
        s_cbranch_scc0 .Lno_gelu_3_0
        s_bitcmp1_b32 s22, 3
        s_cbranch_scc1 .Lgelu_tanh_3_0
        v_mul_f32_e64 v97, |v32|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v32
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v32, v32, v100
        v_mul_f32 v32, 0.5, v32
        v_mul_f32_e64 v97, |v33|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v33
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v33, v33, v100
        v_mul_f32 v33, 0.5, v33
        v_mul_f32_e64 v97, |v34|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v34
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v34, v34, v100
        v_mul_f32 v34, 0.5, v34
        v_mul_f32_e64 v97, |v35|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v35, v35, v100
        v_mul_f32 v35, 0.5, v35
        v_mul_f32_e64 v97, |v36|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v36
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v36, v36, v100
        v_mul_f32 v36, 0.5, v36
        v_mul_f32_e64 v97, |v37|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v37
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v37, v37, v100
        v_mul_f32 v37, 0.5, v37
        v_mul_f32_e64 v97, |v38|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v38, v38, v100
        v_mul_f32 v38, 0.5, v38
        v_mul_f32_e64 v97, |v39|, 0x3f3504f3
        v_mov_b32 v98, 0x38349f61
        v_fma_f32 v98, v98, v97, 0x399100c1
        v_fma_f32 v98, v98, v97, 0x391f6662
        v_fma_f32 v98, v98, v97, 0x3c17e3ef
        v_fma_f32 v98, v98, v97, 0x3d2d3083
        v_fma_f32 v98, v98, v97, 0x3d906eba
        v_fma_f32 v98, v98, v97, 1.0
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_mul_f32 v98, v98, v98
        v_rcp_f32 v99, v98
        v_sub_f32 v100, 2.0, v99
        v_cmp_gt_f32 vcc_lo, 0, v39
        s_wait_alu 0xfffd
        v_cndmask_b32 v100, v100, v99, vcc_lo
        v_mul_f32 v39, v39, v100
        v_mul_f32 v39, 0.5, v39
        s_branch .Lno_gelu_3_0
.Lgelu_tanh_3_0:
        v_mul_f32 v97, v32, v32
        v_mul_f32 v97, v97, v32
        v_fma_f32 v97, 0x3d372713, v97, v32
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v32, v32, v97
        v_mul_f32 v97, v33, v33
        v_mul_f32 v97, v97, v33
        v_fma_f32 v97, 0x3d372713, v97, v33
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v33, v33, v97
        v_mul_f32 v97, v34, v34
        v_mul_f32 v97, v97, v34
        v_fma_f32 v97, 0x3d372713, v97, v34
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v34, v34, v97
        v_mul_f32 v97, v35, v35
        v_mul_f32 v97, v97, v35
        v_fma_f32 v97, 0x3d372713, v97, v35
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v35, v35, v97
        v_mul_f32 v97, v36, v36
        v_mul_f32 v97, v97, v36
        v_fma_f32 v97, 0x3d372713, v97, v36
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v36, v36, v97
        v_mul_f32 v97, v37, v37
        v_mul_f32 v97, v97, v37
        v_fma_f32 v97, 0x3d372713, v97, v37
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v37, v37, v97
        v_mul_f32 v97, v38, v38
        v_mul_f32 v97, v97, v38
        v_fma_f32 v97, 0x3d372713, v97, v38
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v38, v38, v97
        v_mul_f32 v97, v39, v39
        v_mul_f32 v97, v97, v39
        v_fma_f32 v97, 0x3d372713, v97, v39
        v_mul_f32 v97, 0xc0135761, v97
        v_exp_f32 v97, v97
        v_add_f32 v97, 1.0, v97
        v_rcp_f32 v97, v97
        v_mul_f32 v39, v39, v97
.Lno_gelu_3_0:
        s_bitcmp1_b32 s22, 2
        s_cbranch_scc1 .Ltransposed_3_0
        // the row-major offset (m ldc + n)
        v_mul_lo_u32 v87, v86, s21
        v_add_u32 v87, v87, v85
        s_bitcmp1_b32 s22, 1
        s_cbranch_scc1 .Lhalf_3_0
        v_lshlrev_b32 v87, 2, v87
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lno_residual_3_0
        global_load_dwordx4 v[89:92], v87, s[12:13]
        global_load_dwordx4 v[93:96], v87, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v32, v89, v32
        v_add_f32 v33, v90, v33
        v_add_f32 v34, v91, v34
        v_add_f32 v35, v92, v35
        v_add_f32 v36, v93, v36
        v_add_f32 v37, v94, v37
        v_add_f32 v38, v95, v38
        v_add_f32 v39, v96, v39
.Lno_residual_3_0:
        global_store_dwordx4 v87, v[32:35], s[8:9]
        global_store_dwordx4 v87, v[36:39], s[8:9] offset:16
        s_branch .Lstored_3_0
.Lhalf_3_0:
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v32, v32
        v_cvt_f16_f32 v33, v33
        v_cvt_f16_f32 v34, v34
        v_cvt_f16_f32 v35, v35
        v_cvt_f16_f32 v36, v36
        v_cvt_f16_f32 v37, v37
        v_cvt_f16_f32 v38, v38
        v_cvt_f16_f32 v39, v39
        v_pack_b32_f16 v89, v32, v33
        v_pack_b32_f16 v90, v34, v35
        v_pack_b32_f16 v91, v36, v37
        v_pack_b32_f16 v92, v38, v39
        global_store_dwordx4 v87, v[89:92], s[8:9]
        s_branch .Lstored_3_0
.Ltransposed_3_0:
        // C[n][m] at n ldc + m, the eight n a lane holds one ldc apart
        v_mul_lo_u32 v87, v85, s21
        v_add_u32 v87, v87, v86
        v_lshlrev_b32 v87, 1, v87
        v_cvt_f16_f32 v32, v32
        global_store_short v87, v32, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v33, v33
        global_store_short v87, v33, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v34, v34
        global_store_short v87, v34, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v35, v35
        global_store_short v87, v35, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v36, v36
        global_store_short v87, v36, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v37, v37
        global_store_short v87, v37, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v38, v38
        global_store_short v87, v38, s[8:9]
        v_add_u32 v87, s38, v87
        v_cvt_f16_f32 v39, v39
        global_store_short v87, v39, s[8:9]
        v_add_u32 v87, s38, v87
.Lstored_3_0:
.Lskip_3_0:
        s_mov_b32 exec_lo, s41
        s_endpgm
