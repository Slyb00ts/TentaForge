// =============================================================================
// File: rms_q8_fused_gfx1201_v5.s
// Description: Candidate gfx1201 fused RMS normalization and Q8_1 quantization that batches every strided load before waiting and reduces through DPP with two barriers instead of eighteen.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rms_q8_fused_gfx1201_v5.s
// =============================================================================

        .text
        .macro div_f32 output, numerator, denominator, temporary0, temporary1, temporary2, temporary3, temporary4
        v_div_scale_f32 \temporary0, null, \denominator, \denominator, \numerator
        v_rcp_f32 \temporary1, \temporary0
        v_xor_b32 \temporary0, 0x80000000, \temporary0
        v_fma_f32 \temporary2, \temporary0, \temporary1, 1.0
        v_fmac_f32 \temporary1, \temporary2, \temporary1
        v_div_scale_f32 \temporary2, vcc_lo, \numerator, \denominator, \numerator
        v_mul_f32 \temporary3, \temporary2, \temporary1
        v_fma_f32 \temporary4, \temporary0, \temporary3, \temporary2
        v_fmac_f32 \temporary3, \temporary4, \temporary1
        v_fmac_f32 \temporary2, \temporary0, \temporary3
        s_wait_alu 0xfffd
        v_div_fmas_f32 \temporary0, \temporary2, \temporary1, \temporary3
        v_div_fixup_f32 \output, \temporary0, \denominator, \numerator
        .endm

        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[20:21], s[0:1], 0x28
        s_waitcnt lgkmcnt(0)
        v_lshlrev_b32 v1, 2, v0
        global_load_dword v4, v1, s[6:7]
        global_load_dword v5, v1, s[6:7] offset:2048
        global_load_dword v6, v1, s[6:7] offset:4096
        global_load_dword v7, v1, s[6:7] offset:6144
        global_load_dword v8, v1, s[6:7] offset:8192
        global_load_dword v9, v1, s[6:7] offset:10240
        global_load_dword v10, v1, s[6:7] offset:12288
        global_load_dword v11, v1, s[6:7] offset:14336
        s_waitcnt vmcnt(0)
        v_mul_f32 v3, v4, v4
        v_fma_f32 v3, v5, v5, v3
        v_fma_f32 v3, v6, v6, v3
        v_fma_f32 v3, v7, v7, v3
        v_fma_f32 v3, v8, v8, v3
        v_fma_f32 v3, v9, v9, v3
        v_fma_f32 v3, v10, v10, v3
        v_fma_f32 v3, v11, v11, v3
        v_add_f32 v3, v3, v3 row_shr:1 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:2 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:4 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:8 bound_ctrl:0
        v_readlane_b32 s14, v3, 15
        v_mov_b32 v12, s14
        v_add_f32 v3, v3, v12
        v_lshrrev_b32 v13, 5, v0
        v_and_b32 v14, 31, v0
        v_lshlrev_b32 v15, 2, v13
        v_cmp_eq_u32_e32 vcc_lo, 31, v14
        s_and_saveexec_b32 s18, vcc_lo
        ds_store_b32 v15, v3
        s_mov_b32 exec_lo, s18
        s_waitcnt lgkmcnt(0)
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_and_b32 v16, 15, v14
        v_lshlrev_b32 v16, 2, v16
        ds_load_b32 v17, v16
        s_waitcnt lgkmcnt(0)
        v_add_f32 v17, v17, v17 row_shr:1 bound_ctrl:0
        v_add_f32 v17, v17, v17 row_shr:2 bound_ctrl:0
        v_add_f32 v17, v17, v17 row_shr:4 bound_ctrl:0
        v_add_f32 v17, v17, v17 row_shr:8 bound_ctrl:0
        v_readlane_b32 s15, v17, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v18, s15
        v_mov_b32 v2, 0
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s18, vcc_lo
        global_store_dword v2, v18, s[10:11]
        s_waitcnt vmcnt(0)
        s_mov_b32 exec_lo, s18
        v_mul_f32 v5, s12, v18
        v_add_f32 v5, s13, v5
        v_rsq_f32 v5, v5
        global_load_dword v20, v1, s[6:7]
        global_load_dword v21, v1, s[6:7] offset:2048
        global_load_dword v22, v1, s[6:7] offset:4096
        global_load_dword v23, v1, s[6:7] offset:6144
        global_load_dword v24, v1, s[6:7] offset:8192
        global_load_dword v25, v1, s[6:7] offset:10240
        global_load_dword v26, v1, s[6:7] offset:12288
        global_load_dword v27, v1, s[6:7] offset:14336
        global_load_dword v28, v1, s[8:9]
        global_load_dword v29, v1, s[8:9] offset:2048
        global_load_dword v30, v1, s[8:9] offset:4096
        global_load_dword v31, v1, s[8:9] offset:6144
        global_load_dword v32, v1, s[8:9] offset:8192
        global_load_dword v33, v1, s[8:9] offset:10240
        global_load_dword v34, v1, s[8:9] offset:12288
        global_load_dword v35, v1, s[8:9] offset:14336
        s_waitcnt vmcnt(0)
        v_mul_f32 v20, v20, v5
        v_mul_f32 v20, v20, v28
        global_store_dword v1, v20, s[4:5]
        v_mul_f32 v21, v21, v5
        v_mul_f32 v21, v21, v29
        global_store_dword v1, v21, s[4:5] offset:2048
        v_mul_f32 v22, v22, v5
        v_mul_f32 v22, v22, v30
        global_store_dword v1, v22, s[4:5] offset:4096
        v_mul_f32 v23, v23, v5
        v_mul_f32 v23, v23, v31
        global_store_dword v1, v23, s[4:5] offset:6144
        v_mul_f32 v24, v24, v5
        v_mul_f32 v24, v24, v32
        global_store_dword v1, v24, s[4:5] offset:8192
        v_mul_f32 v25, v25, v5
        v_mul_f32 v25, v25, v33
        global_store_dword v1, v25, s[4:5] offset:10240
        v_mul_f32 v26, v26, v5
        v_mul_f32 v26, v26, v34
        global_store_dword v1, v26, s[4:5] offset:12288
        v_mul_f32 v27, v27, v5
        v_mul_f32 v27, v27, v35
        global_store_dword v1, v27, s[4:5] offset:14336
        s_waitcnt vmcnt(0)
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_lshrrev_b32 v10, 5, v0
        v_and_b32 v11, 31, v0
        v_lshlrev_b32 v2, 7, v10
        v_lshlrev_b32 v3, 2, v11
        v_add_u32 v2, v2, v3
        global_load_dword v36, v2, s[4:5]
        global_load_dword v37, v2, s[4:5] offset:2048
        global_load_dword v38, v2, s[4:5] offset:4096
        global_load_dword v39, v2, s[4:5] offset:6144
        global_load_dword v40, v2, s[4:5] offset:8192
        global_load_dword v41, v2, s[4:5] offset:10240
        global_load_dword v42, v2, s[4:5] offset:12288
        global_load_dword v43, v2, s[4:5] offset:14336
        s_waitcnt vmcnt(0)
        s_mov_b32 s16, 8
        s_mov_b32 s17, 0
.Lquantize:
        v_mov_b32 v3, v36
        v_and_b32 v4, 0x7fffffff, v3
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s22, v4, 15
        s_wait_alu 0xf1ff
        v_max_f32 v4, v4, s22
        v_readlane_b32 s23, v4, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v4, s23
        v_mov_b32 v5, 0x42fe0000
        div_f32 v6, v4, v5, v7, v8, v9, v12, v13
        v_mov_b32 v5, 0x3f800000
        div_f32 v7, v5, v6, v8, v9, v12, v13, v14
        v_cmp_neq_f32_e32 vcc_lo, 0, v6
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v7, 0, v7, vcc_lo
        v_mul_f32 v15, v3, v7
        v_rndne_f32 v15, v15
        v_cvt_i32_f32 v15, v15
        v_add_u32 v16, s17, v10
        v_mul_lo_u32 v8, 36, v16
        v_add_u32 v9, 4, v8
        v_add_u32 v9, v9, v11
        global_store_byte v9, v15, s[20:21]
        v_cmp_eq_u32_e32 vcc_lo, 0, v11
        s_and_saveexec_b32 s24, vcc_lo
        global_store_dword v8, v6, s[20:21]
        s_waitcnt vmcnt(0)
        s_mov_b32 exec_lo, s24
        v_mov_b32 v36, v37
        v_mov_b32 v37, v38
        v_mov_b32 v38, v39
        v_mov_b32 v39, v40
        v_mov_b32 v40, v41
        v_mov_b32 v41, v42
        v_mov_b32 v42, v43
        s_add_u32 s17, s17, 16
        s_sub_u32 s16, s16, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s16, 0
        s_cbranch_scc1 .Lquantize
        s_waitcnt vmcnt(0)
        s_endpgm
