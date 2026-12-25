// =============================================================================
// File: q8_quantize_gfx1201_v1.s
// Description: Accepted gfx1201 wave32 F32 to Q8_1 quantization instruction source.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q8_quantize_gfx1201_v1.s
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
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v10, ttmp9
        v_and_b32 v11, 31, v0
        v_lshlrev_b32 v1, 5, v10
        v_add_u32 v1, v1, v11
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[6:7]
        s_waitcnt vmcnt(0)
        v_and_b32 v4, 0x7fffffff, v3
        v_max_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_max_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_readlane_b32 s12, v4, 15
        v_max_f32 v4, v4, s12
        v_readlane_b32 s13, v4, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v4, s13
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
        v_mul_lo_u32 v8, 36, v10
        v_add_u32 v9, 4, v8
        v_add_u32 v9, v9, v11
        global_store_byte v9, v15, s[4:5]
        v_cmp_eq_u32_e32 vcc_lo, 0, v11
        s_and_saveexec_b32 s14, vcc_lo
        global_store_dword v8, v6, s[4:5]
        s_waitcnt vmcnt(0)
        s_mov_b32 exec_lo, s14
        s_endpgm
