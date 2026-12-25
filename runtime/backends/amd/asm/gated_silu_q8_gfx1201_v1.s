// =============================================================================
// File: gated_silu_q8_gfx1201_v1.s
// Description: Accepted gfx1201 gated SiLU that also quantizes its own result to Q8_1, so the feed-forward down projection needs no separate quantize dispatch.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gated_silu_q8_gfx1201_v1.s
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
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_mov_b32 v16, v1
        v_lshlrev_b32 v1, 2, v1
        s_waitcnt lgkmcnt(0)
        global_load_dword v2, v1, s[6:7] scope:SCOPE_SYS
        global_load_dword v3, v1, s[8:9] scope:SCOPE_SYS
        s_waitcnt vmcnt(0)
        v_mov_b32 v4, s10
        v_mul_f32 v4, v2, v4
        v_exp_f32 v4, v4
        v_mov_b32 v5, s11
        v_add_f32 v4, v4, v5
        v_rcp_f32 v4, v4
        v_mul_f32 v2, v2, v3
        v_mul_f32 v2, v2, v4
        global_store_dword v1, v2, s[4:5] scope:SCOPE_SYS
        s_cmp_lg_u64 s[12:13], 0
        s_cbranch_scc0 .Ldone
        v_and_b32 v6, 0x7fffffff, v2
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
        div_f32 v8, v6, v7, v9, v10, v11, v12, v13
        v_mov_b32 v7, 0x3f800000
        div_f32 v9, v7, v8, v10, v11, v12, v13, v14
        v_cmp_neq_f32_e32 vcc_lo, 0, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v9, 0, v9, vcc_lo
        v_mul_f32 v10, v2, v9
        v_rndne_f32 v10, v10
        v_cvt_i32_f32 v10, v10
        v_lshrrev_b32 v11, 5, v16
        v_and_b32 v12, 31, v16
        v_mul_u32_u24 v13, 36, v11
        v_add_u32 v14, v13, v12
        global_store_byte v14, v10, s[12:13] offset:4
        v_cmp_eq_u32_e32 vcc_lo, 0, v12
        s_and_saveexec_b32 s16, vcc_lo
        global_store_dword v13, v8, s[12:13]
        s_mov_b32 exec_lo, s16
.Ldone:
        s_waitcnt vmcnt(0)
        s_endpgm
