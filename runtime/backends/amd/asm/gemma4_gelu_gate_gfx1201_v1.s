// =============================================================================
// File: gemma4_gelu_gate_gfx1201_v1.s
// Description: Project-owned gfx1201 GELU-tanh gate of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (g / (1 + e)) * u in binary32 with u read at (i >> s) * stride + (i & (2^s - 1)), the tanh GELU's equal form, y = sqrt(2/pi) * (g + 0.044715 * g^3), e = v_exp_f32(-2 log2(e) y), the quotient by the IEEE division; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_gelu_gate_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] gate, s[8:9] other, s10 count, s11 the other's shift, s14 its stride
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_load_dword s14, s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_lshl_b32 s12, ttmp9, 8
        v_add_nc_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Lg_end
        v_lshlrev_b32 v2, 2, v1
        // the other operand's element: (i >> s) * stride + (i & (2^s - 1))
        s_lshl_b32 s15, 1, s11
        s_sub_u32 s15, s15, 1
        v_lshrrev_b32 v20, s11, v1
        v_mul_lo_u32 v20, v20, s14
        v_and_b32 v21, s15, v1
        v_add_nc_u32 v20, v20, v21
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v3, v2, s[6:7]
        global_load_dword v4, v20, s[8:9]
        s_wait_loadcnt 0x0
        // y = sqrt(2/pi) * (x + 0.044715 * x^3)
        v_mul_f32 v5, v3, v3
        v_mul_f32 v5, v5, v3
        v_mul_f32 v5, 0x3d372713, v5
        v_add_f32 v5, v3, v5
        v_mul_f32 v5, 0x3f4c422a, v5
        // x / (1 + 2^(-2 log2(e) y))
        v_mul_f32 v7, 0xc038aa3b, v5
        v_exp_f32 v7, v7
        v_add_f32 v9, 1.0, v7
        v_div_scale_f32 v11, null, v9, v9, v3
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v3, v9, v3
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v9, v3
        v_mul_f32 v3, v10, v4
        global_store_dword v2, v3, s[4:5]
.Lg_end:
        s_endpgm
