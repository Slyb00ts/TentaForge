// =============================================================================
// File: silu_half_flat_gfx1201_v1.s
// Description: gfx1201 gated activation of one token, written straight into the half-precision vector the single-token matrix products read. The gate through its own logistic times the up projection, in the element order those products consume.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj silu_half_flat_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 3, v1
        // The width need not divide the workgroup, so the tail is masked rather than
        // rounded up into whatever follows the buffer.
        v_cmp_gt_u32 vcc_lo, s12, v2
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v3, 2, v2
        v_lshlrev_b32 v4, 1, v2
        global_load_dwordx4 v[10:13], v3, s[6:7]
        global_load_dwordx4 v[14:17], v3, s[6:7] offset:16
        global_load_dwordx4 v[30:33], v3, s[8:9]
        global_load_dwordx4 v[34:37], v3, s[8:9] offset:16
        s_wait_loadcnt 0x0
        // the gate through its own logistic, times the up projection
        v_mul_f32 v18, v10, s10
        v_mul_f32 v19, v11, s10
        v_mul_f32 v20, v12, s10
        v_mul_f32 v21, v13, s10
        v_mul_f32 v22, v14, s10
        v_mul_f32 v23, v15, s10
        v_mul_f32 v24, v16, s10
        v_mul_f32 v25, v17, s10
        v_exp_f32 v18, v18
        v_exp_f32 v19, v19
        v_exp_f32 v20, v20
        v_exp_f32 v21, v21
        v_exp_f32 v22, v22
        v_exp_f32 v23, v23
        v_exp_f32 v24, v24
        v_exp_f32 v25, v25
        v_add_f32 v18, s11, v18
        v_add_f32 v19, s11, v19
        v_add_f32 v20, s11, v20
        v_add_f32 v21, s11, v21
        v_add_f32 v22, s11, v22
        v_add_f32 v23, s11, v23
        v_add_f32 v24, s11, v24
        v_add_f32 v25, s11, v25
        v_rcp_f32 v18, v18
        v_rcp_f32 v19, v19
        v_rcp_f32 v20, v20
        v_rcp_f32 v21, v21
        v_rcp_f32 v22, v22
        v_rcp_f32 v23, v23
        v_rcp_f32 v24, v24
        v_rcp_f32 v25, v25
        v_mul_f32 v10, v10, v30
        v_mul_f32 v11, v11, v31
        v_mul_f32 v12, v12, v32
        v_mul_f32 v13, v13, v33
        v_mul_f32 v14, v14, v34
        v_mul_f32 v15, v15, v35
        v_mul_f32 v16, v16, v36
        v_mul_f32 v17, v17, v37
        v_mul_f32 v10, v10, v18
        v_mul_f32 v11, v11, v19
        v_mul_f32 v12, v12, v20
        v_mul_f32 v13, v13, v21
        v_mul_f32 v14, v14, v22
        v_mul_f32 v15, v15, v23
        v_mul_f32 v16, v16, v24
        v_mul_f32 v17, v17, v25
        v_cvt_f16_f32 v18, v10
        v_cvt_f16_f32 v19, v12
        v_cvt_f16_f32 v20, v11
        v_cvt_f16_f32 v21, v13
        v_cvt_f16_f32 v22, v14
        v_cvt_f16_f32 v23, v16
        v_cvt_f16_f32 v24, v15
        v_cvt_f16_f32 v25, v17
        v_pack_b32_f16 v26, v18, v19
        v_pack_b32_f16 v27, v20, v21
        v_pack_b32_f16 v28, v22, v23
        v_pack_b32_f16 v29, v24, v25
        global_store_dwordx4 v4, v[26:29], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
