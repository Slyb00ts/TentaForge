// =============================================================================
// File: nano_step_norm_gfx1201_v1.s
// Description: The gate and the norm of one head of a Nano recurrent row, as FP32 words and as codes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_norm_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s20, ttmp9, s14
        s_cmp_eq_u32 s13, 1
        s_cselect_b32 s20, ttmp9, s20
        s_mul_i32 s21, s20, s13
        s_sub_u32 s21, ttmp9, s21
        s_lshl_b32 s22, ttmp9, 8
        s_lshl_b32 s23, s21, 8
        v_lshlrev_b32 v1, 3, v0
        v_add_nc_u32 v2, s22, v1
        v_add_nc_u32 v3, s23, v1
        global_load_dwordx2 v[8:9], v2, s[4:5]
        global_load_dwordx2 v[10:11], v2, s[6:7]
        global_load_dwordx2 v[12:13], v3, s[8:9]
        s_cmp_eq_u64 s[10:11], 0
        s_cselect_b32 s26, 0, -1
        s_mul_i32 s46, s20, s12
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        s_wait_loadcnt 0x0
        // the gate flushes numbers below the normal ones, and the norm keeps them
        s_denorm_mode 12
        v_mul_f32 v4, 0x3fb8aa3b, v10
        v_xor_b32 v4, 0x80000000, v4
        v_exp_f32 v4, v4
        v_add_f32 v4, 1.0, v4
        v_rcp_f32 v4, v4
        v_mul_f32 v4, v10, v4
        v_mul_f32 v8, v8, v4
        v_mul_f32 v5, 0x3fb8aa3b, v11
        v_xor_b32 v5, 0x80000000, v5
        v_exp_f32 v5, v5
        v_add_f32 v5, 1.0, v5
        v_rcp_f32 v5, v5
        v_mul_f32 v5, v11, v5
        v_mul_f32 v9, v9, v5
        s_denorm_mode 15
        // each sixteen lanes sum the squares of 32 columns in their order, and then the two sums are added
        v_mul_f32 v4, v8, v8
        v_mul_f32 v5, v9, v9
        v_mov_b32 v14, 0
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_add_f32_dpp v14, v14, v4 row_ror:1 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_readlane_b32 s24, v14, 15
        v_readlane_b32 s25, v14, 31
        v_mov_b32 v14, s24
        v_add_f32 v14, s25, v14
        v_mul_f32 v14, 0x3c800000, v14
        v_add_f32 v14, 0x3727c5ac, v14
        v_sqrt_f32 v14, v14
        v_rcp_f32 v14, v14
        v_mul_f32 v8, v8, v14
        v_mul_f32 v8, v8, v12
        v_mul_f32 v9, v9, v14
        v_mul_f32 v9, v9, v13
        s_cmp_eq_u32 s26, 0
        s_cbranch_scc1 .Lstored
        global_store_dwordx2 v3, v[8:9], s[10:11]
.Lstored:
        s_cmp_eq_u64 s[16:17], 0
        s_cbranch_scc1 .Ldone
        v_lshlrev_b32 v3, 1, v0
        s_and_b32 s24, s20, 15
        v_lshrrev_b32 v16, 5, v3
        v_mul_u32_u24 v29, 1088, v16
        v_and_b32 v16, 7, v3
        v_add_nc_u32 v28, v29, v16
        v_bfe_u32 v16, v3, 4, 1
        v_lshl_add_u32 v28, v16, 3, v28
        v_bfe_u32 v16, v3, 3, 1
        v_lshl_add_u32 v28, v16, 8, v28
        s_wait_alu 0xfffe
        s_lshl_b32 s25, s24, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v28, s25, v28
        s_lshl_b32 s25, s24, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v29, s25, v29
        // the tile of the row, and the head's two blocks in it
        s_lshr_b32 s24, s20, 4
        s_wait_alu 0xfffe
        s_mul_i32 s24, s24, s18
        s_add_u32 s25, s15, s21
        s_wait_alu 0xfffe
        s_mul_i32 s25, s25, 2176
        s_wait_alu 0xfffe
        s_add_u32 s24, s24, s25
        s_wait_alu 0xfffe
        s_add_u32 s16, s16, s24
        s_addc_u32 s17, s17, 0
        v_maximum_f32 v18, |v8|, |v9|
        v_maximum_f32_e64_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v19, 0x46fefe00
        v_div_scale_f32 v20, null, v19, v19, v18
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v18, v19, v18
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v16, v20, v19, v18
        v_div_scale_f32 v20, null, v18, v18, v19
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v19, v18, v19
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v17, v20, v18, v19
        v_cmp_class_f32 s24, v18, 0x203
        v_cmp_gt_f32 s25, 0x0d800000, v18
        s_or_b32 vcc_lo, s24, s25
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v16, v16, 0, s25
        v_cndmask_b32_e64 v16, v16, 0x7fc00000, s24
        v_mul_f32 v8, v8, v17
        v_mul_f32 v9, v9, v17
        v_add_f32 v8, 0x4b400080, v8
        v_add_f32 v9, 0x4b400080, v9
        v_perm_b32 v24, v9, v8, 0x0c0c0501
        v_perm_b32 v26, v9, v8, 0x0c0c0400
        v_xor_b32 v26, 0x80808080, v26
        v_mov_b32 v19, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v24, v24, v19, vcc_lo
        v_cndmask_b32 v26, v26, v19, vcc_lo
        global_store_short v28, v24, s[16:17] offset:64
        global_store_short v28, v26, s[16:17] offset:576
        s_mov_b32 exec_lo, 0x00010001
        global_store_dword v29, v16, s[16:17]
        s_mov_b32 exec_lo, -1
.Ldone:
        s_endpgm
