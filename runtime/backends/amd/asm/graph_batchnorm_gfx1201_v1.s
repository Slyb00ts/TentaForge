// =============================================================================
// File: graph_batchnorm_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph BatchNormalization-9 (inference), f32: one element a thread, d = x - mean, t = sqrt(var + eps) correctly rounded, q = d / t correctly rounded, y = q * scale + b, every operation rounded and none fused, single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_batchnorm_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] x, s[8:9] scale, s[10:11] bias, s[12:13] mean, s[14:15] var
        // s16 count, s17/s18 the plane's divisor, s19 C, s20/s21 C's divisor, s22 epsilon
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s24, ttmp9, 8
        v_add_u32 v1, s24, v0
        v_cmp_gt_u32 vcc_lo, s16, v1
        s_and_saveexec_b32 s25, vcc_lo
        s_cbranch_execz .Ldone
        // v2 = i / plane, v3 = v2 / C; v2 = c = v2 - v3 * C
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s17
        v_lshrrev_b32 v2, s18, v2
        v_lshlrev_b32 v3, 1, v2
        v_mul_hi_u32 v3, v3, s20
        v_lshrrev_b32 v3, s21, v3
        v_mul_lo_u32 v3, v3, s19
        v_sub_nc_u32 v2, v2, v3
        v_lshlrev_b32 v4, 2, v1
        v_lshlrev_b32 v5, 2, v2
        global_load_dword v6, v4, s[6:7]
        global_load_dword v7, v5, s[12:13]
        global_load_dword v8, v5, s[14:15]
        global_load_dword v9, v5, s[8:9]
        global_load_dword v10, v5, s[10:11]
        s_wait_loadcnt 0x0
        // d = x - mean
        v_sub_f32 v6, v6, v7
        // t = sqrt(var + epsilon)
        v_add_f32 v8, s22, v8
        // sqrt: an argument below 2^-96 is scaled by 2^32 first
        v_cmp_gt_f32 vcc_lo, 0x0f800000, v8
        s_mov_b32 s26, vcc_lo
        v_mul_f32 v11, 0x4f800000, v8
        v_cndmask_b32 v8, v8, v11, vcc_lo
        // s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals
        v_sqrt_f32 v11, v8
        s_nop 1
        v_add_nc_u32 v12, -1, v11
        v_fma_f32 v14, -v12, v11, v8
        v_add_nc_u32 v13, 1, v11
        v_fma_f32 v15, -v13, v11, v8
        // s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s
        v_cmp_ge_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, v11, v12, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, v11, v13, vcc_lo
        // the scale undone where it was applied
        v_mul_f32 v12, 0x37800000, v11
        s_mov_b32 vcc_lo, s26
        s_wait_alu 0xfffe
        v_cndmask_b32 v11, v11, v12, vcc_lo
        // a zero or +inf argument answers itself
        v_mov_b32 v12, 0x260
        v_cmp_class_f32 vcc_lo, v8, v12
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v11, v8, vcc_lo
        // q = d / t
        v_div_scale_f32 v11, null, v8, v8, v6
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v6, v8, v6
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        s_wait_alu 0xfffd
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v6, v11, v8, v6
        // y = (q * scale) + b
        v_mul_f32 v6, v6, v9
        v_add_f32 v6, v6, v10
        global_store_dword v4, v6, s[4:5]
.Ldone:
        s_endpgm
