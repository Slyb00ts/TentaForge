// =============================================================================
// File: gemma4_soft_cap_gfx1201_v2.s
// Description: Project-owned gfx1201 final logit soft-cap of a sampled row (tenta-soft-cap v2, ABI 71): in place, one f32 element a thread, x finite becomes cap * tenta_tanh_f32(x / cap) in IEEE binary32 (the correctly rounded quotient, the small and near forms side by side, the far form only on its lanes, no fused multiply-add), a NaN and both infinities kept, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_soft_cap_gfx1201_v2.s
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
        // t = x / cap (v6), correctly rounded; a = |t| (v7)
        v_mov_b32 v5, s7
        v_div_scale_f32 v30, null, v5, v5, v3
        v_rcp_f32 v31, v30
        v_xor_b32 v30, 0x80000000, v30
        v_fma_f32 v32, v30, v31, 1.0
        v_fmac_f32 v31, v32, v31
        v_div_scale_f32 v32, vcc_lo, v3, v5, v3
        v_mul_f32 v33, v32, v31
        v_fma_f32 v34, v30, v33, v32
        v_fmac_f32 v33, v34, v31
        v_fmac_f32 v32, v30, v33
        v_div_fmas_f32 v30, v32, v31, v33
        v_div_fixup_f32 v6, v30, v5, v3
        v_and_b32 v7, 0x7fffffff, v6
        // near: z = a * a, p = horner(z), w = a * z, a + w * p (v10)
        v_mul_f32 v8, v7, v7
        v_mov_b32 v9, 0x3b160f69
        v_mul_f32 v9, v9, v8
        v_add_f32 v9, 0xbc08a8a2, v9
        v_mul_f32 v9, v9, v8
        v_add_f32 v9, 0x3cb25297, v9
        v_mul_f32 v9, v9, v8
        v_add_f32 v9, 0xbd5d043c, v9
        v_mul_f32 v9, v9, v8
        v_add_f32 v9, 0x3e088874, v9
        v_mul_f32 v9, v9, v8
        v_add_f32 v9, 0xbeaaaaab, v9
        v_mul_f32 v10, v7, v8
        v_mul_f32 v10, v10, v9
        v_add_f32 v10, v7, v10
        // the far form only on the lanes at 0.625 and past it (a wave of near logits skips it)
        v_cmp_le_f32 vcc_lo, 0x3f200000, v7
        s_and_saveexec_b32 s14, vcc_lo
        s_cbranch_execz .Lnear
        // far: u = a + a, k = (u * inv_ln2 + 1.5 * 2^23) - 1.5 * 2^23, r = (u - k * hi) - k * lo
        v_add_f32 v11, v7, v7
        v_mul_f32 v12, 0x3fb8aa3b, v11
        v_add_f32 v12, 0x4b400000, v12
        v_subrev_f32 v12, 0x4b400000, v12
        v_mul_f32 v13, 0x3f317200, v12
        v_sub_f32 v14, v11, v13
        v_mul_f32 v13, 0x35bfbe8e, v12
        v_sub_f32 v14, v14, v13
        // e = (1 + (r + r * r * q)) * 2^k, then 1 - 2 / (e + 1) (v18)
        v_mul_f32 v15, v14, v14
        v_mov_b32 v16, 0x3ab61bf5
        v_mul_f32 v16, v16, v14
        v_add_f32 v16, 0x3c09057e, v16
        v_mul_f32 v16, v16, v14
        v_add_f32 v16, 0x3d2aaaf5, v16
        v_mul_f32 v16, v16, v14
        v_add_f32 v16, 0x3e2aaa6f, v16
        v_mul_f32 v16, v16, v14
        v_add_f32 v16, 0x3f000000, v16
        v_mul_f32 v15, v15, v16
        v_add_f32 v15, v14, v15
        v_add_f32 v15, 1.0, v15
        v_cvt_i32_f32 v16, v12
        v_add_nc_u32 v16, 0x7f, v16
        v_lshlrev_b32 v16, 23, v16
        v_mul_f32 v15, v15, v16
        v_add_f32 v15, 1.0, v15
        v_mov_b32 v17, 2.0
        v_div_scale_f32 v30, null, v15, v15, v17
        v_rcp_f32 v31, v30
        v_xor_b32 v30, 0x80000000, v30
        v_fma_f32 v32, v30, v31, 1.0
        v_fmac_f32 v31, v32, v31
        v_div_scale_f32 v32, vcc_lo, v17, v15, v17
        v_mul_f32 v33, v32, v31
        v_fma_f32 v34, v30, v33, v32
        v_fmac_f32 v33, v34, v31
        v_fmac_f32 v32, v30, v33
        s_wait_alu 0xfffd
        v_div_fmas_f32 v30, v32, v31, v33
        v_div_fixup_f32 v18, v30, v15, v17
        v_sub_f32 v18, 1.0, v18
.Lnear:
        s_mov_b32 exec_lo, s14
        // y: far, the near form below 0.625, a below 2^-12, 1 from 9.5 (v19); the sign of t put back
        v_cmp_gt_f32 vcc_lo, 0x3f200000, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v18, v10, vcc_lo
        v_cmp_gt_f32 vcc_lo, 0x39800000, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v19, v7, vcc_lo
        v_mov_b32 v20, 1.0
        v_cmp_le_f32 vcc_lo, 0x41180000, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v19, v20, vcc_lo
        v_and_b32 v21, 0x80000000, v6
        v_or_b32 v19, v19, v21
        // cap * y, one product; a NaN and both infinities stored as they were
        v_mul_f32 v19, s7, v19
        v_and_b32 v22, 0x7fffffff, v3
        v_cmp_gt_u32 vcc_lo, 0x7f800000, v22
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v19, vcc_lo
        global_store_dword v2, v3, s[4:5]
.Ldone:
        s_endpgm
