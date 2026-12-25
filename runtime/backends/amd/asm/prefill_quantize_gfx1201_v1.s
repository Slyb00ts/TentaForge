// =============================================================================
// File: prefill_quantize_gfx1201_v1.s
// Description: Project-owned gfx1201 batched quantization of activations into the 48-byte prefill record, one wave per 32-element block, carrying the exact integer sums of both halves so the matrix kernels correct the Q4_K minimum and the Q6_K bias without a second pass.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj prefill_quantize_gfx1201_v1.s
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

        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_waitcnt lgkmcnt(0)
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        v_lshrrev_b32 v4, 5, v1
        v_and_b32 v5, 31, v1
        v_mul_u32_u24 v11, 48, v4
        s_waitcnt vmcnt(0)
        // largest magnitude of the block, reduced across the wave through the two 16-lane rows
        v_and_b32 v6, 0x7fffffff, v3
        s_nop 3
        v_max_f32 v6, v6, v6 row_shr:1 bound_ctrl:0
        v_max_f32 v6, v6, v6 row_shr:2 bound_ctrl:0
        v_max_f32 v6, v6, v6 row_shr:4 bound_ctrl:0
        v_max_f32 v6, v6, v6 row_shr:8 bound_ctrl:0
        s_nop 3
        v_readlane_b32 s14, v6, 15
        v_max_f32 v6, v6, s14
        s_nop 3
        v_readlane_b32 s15, v6, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v6, s15
        v_mov_b32 v7, 0x42fe0000
        div_f32 v8, v6, v7, v9, v10, v12, v13, v14
        v_mov_b32 v7, 0x3f800000
        div_f32 v9, v7, v8, v10, v12, v13, v14, v15
        v_cmp_neq_f32_e32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v9, 0, v9, vcc_lo
        v_mul_f32 v10, v3, v9
        v_rndne_f32 v10, v10
        v_cvt_i32_f32 v10, v10
        v_add_u32 v12, v11, v5
        global_store_byte v12, v10, s[4:5] offset:16
        // exact integer sums of the two halves, one per 16-lane row
        v_cvt_f32_i32 v13, v10
        s_nop 3
        v_add_f32 v13, v13, v13 row_shr:1 bound_ctrl:0
        v_add_f32 v13, v13, v13 row_shr:2 bound_ctrl:0
        v_add_f32 v13, v13, v13 row_shr:4 bound_ctrl:0
        v_add_f32 v13, v13, v13 row_shr:8 bound_ctrl:0
        s_nop 3
        v_readlane_b32 s16, v13, 15
        v_readlane_b32 s17, v13, 31
        v_mov_b32 v14, s16
        v_mov_b32 v15, s17
        v_mov_b32 v16, 0
        v_cmp_eq_u32_e32 vcc_lo, 0, v5
        s_and_saveexec_b32 s18, vcc_lo
        global_store_dword v11, v8, s[4:5]
        global_store_dword v11, v14, s[4:5] offset:4
        global_store_dword v11, v15, s[4:5] offset:8
        global_store_dword v11, v16, s[4:5] offset:12
        s_mov_b32 exec_lo, s18
        s_waitcnt vmcnt(0)
        s_endpgm
