// =============================================================================
// File: gelu_tanh_half_gfx1201_v1.s
// Description: Project-owned gfx1201 tanh-GELU gate times the up projection, converted to the half-precision matrix operand. The explicit mode selects one flat token or a sixteen-token lane-major tile; the cubic uses single precision and the tanh is evaluated through its logistic identity.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gelu_tanh_half_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s17, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc0 .Ltile
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 3, v1
        // The width need not divide the workgroup, so the tail is masked rather than
        // rounded up into whatever follows the buffer.
        v_cmp_gt_u32 vcc_lo, s15, v2
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v3, 2, v2
        v_lshlrev_b32 v4, 1, v2
        v_mov_b32 v5, v3
        v_mov_b32 v7, v4
        s_mov_b32 s13, 1
        s_branch .Laddressready
.Ltile:
        s_lshl_b32 s19, 1, s17
        s_add_u32 s19, s19, -1
        v_mov_b32 v40, ttmp9
        v_lshrrev_b32 v41, s17, v40
        v_and_b32 v42, s19, v40
        v_mul_lo_u32 v43, s13, v42
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_lshl_add_u32 v5, v41, 4, v3
        v_mul_lo_u32 v5, s12, v5
        v_lshlrev_b32 v6, 4, v2
        v_add_u32 v5, v6, v5
        v_lshlrev_b32 v6, 3, v4
        v_add_u32 v5, v6, v5
        v_lshlrev_b32 v5, 2, v5
        v_lshlrev_b32 v6, 9, v43
        v_add_u32 v5, v6, v5
        v_mul_lo_u32 v7, s14, v41
        v_lshlrev_b32 v8, 9, v2
        v_add_u32 v7, v8, v7
        v_lshlrev_b32 v8, 4, v1
        v_add_u32 v7, v8, v7
        v_lshlrev_b32 v8, 12, v43
        v_add_u32 v7, v8, v7
.Laddressready:
        s_mov_b32 s16, 0
.Lstep:
        global_load_dwordx4 v[10:13], v5, s[6:7]
        global_load_dwordx4 v[14:17], v5, s[6:7] offset:16
        global_load_dwordx4 v[30:33], v5, s[8:9]
        global_load_dwordx4 v[34:37], v5, s[8:9] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v18, v10, v10
        v_mul_f32 v18, v18, v10
        v_fma_f32 v18, 0x3d372713, v18, v10
        v_mul_f32 v18, 0xc0135761, v18
        v_mul_f32 v19, v11, v11
        v_mul_f32 v19, v19, v11
        v_fma_f32 v19, 0x3d372713, v19, v11
        v_mul_f32 v19, 0xc0135761, v19
        v_mul_f32 v20, v12, v12
        v_mul_f32 v20, v20, v12
        v_fma_f32 v20, 0x3d372713, v20, v12
        v_mul_f32 v20, 0xc0135761, v20
        v_mul_f32 v21, v13, v13
        v_mul_f32 v21, v21, v13
        v_fma_f32 v21, 0x3d372713, v21, v13
        v_mul_f32 v21, 0xc0135761, v21
        v_mul_f32 v22, v14, v14
        v_mul_f32 v22, v22, v14
        v_fma_f32 v22, 0x3d372713, v22, v14
        v_mul_f32 v22, 0xc0135761, v22
        v_mul_f32 v23, v15, v15
        v_mul_f32 v23, v23, v15
        v_fma_f32 v23, 0x3d372713, v23, v15
        v_mul_f32 v23, 0xc0135761, v23
        v_mul_f32 v24, v16, v16
        v_mul_f32 v24, v24, v16
        v_fma_f32 v24, 0x3d372713, v24, v16
        v_mul_f32 v24, 0xc0135761, v24
        v_mul_f32 v25, v17, v17
        v_mul_f32 v25, v25, v17
        v_fma_f32 v25, 0x3d372713, v25, v17
        v_mul_f32 v25, 0xc0135761, v25
        v_exp_f32 v18, v18
        v_exp_f32 v19, v19
        v_exp_f32 v20, v20
        v_exp_f32 v21, v21
        v_exp_f32 v22, v22
        v_exp_f32 v23, v23
        v_exp_f32 v24, v24
        v_exp_f32 v25, v25
        v_add_f32 v18, 1.0, v18
        v_add_f32 v19, 1.0, v19
        v_add_f32 v20, 1.0, v20
        v_add_f32 v21, 1.0, v21
        v_add_f32 v22, 1.0, v22
        v_add_f32 v23, 1.0, v23
        v_add_f32 v24, 1.0, v24
        v_add_f32 v25, 1.0, v25
        v_rcp_f32 v18, v18
        v_rcp_f32 v19, v19
        v_rcp_f32 v20, v20
        v_rcp_f32 v21, v21
        v_rcp_f32 v22, v22
        v_rcp_f32 v23, v23
        v_rcp_f32 v24, v24
        v_rcp_f32 v25, v25
        v_mul_f32 v10, v10, v30
        v_mul_f32 v10, v10, v18
        v_mul_f32 v11, v11, v31
        v_mul_f32 v11, v11, v19
        v_mul_f32 v12, v12, v32
        v_mul_f32 v12, v12, v20
        v_mul_f32 v13, v13, v33
        v_mul_f32 v13, v13, v21
        v_mul_f32 v14, v14, v34
        v_mul_f32 v14, v14, v22
        v_mul_f32 v15, v15, v35
        v_mul_f32 v15, v15, v23
        v_mul_f32 v16, v16, v36
        v_mul_f32 v16, v16, v24
        v_mul_f32 v17, v17, v37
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
        global_store_dwordx4 v7, v[26:29], s[4:5]
        v_add_u32 v5, 0x200, v5
        v_add_u32 v7, 0x1000, v7
        s_wait_alu 0xfffe
        s_add_u32 s16, s16, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s13
        s_cbranch_scc1 .Lstep
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
