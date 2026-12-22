// =============================================================================
// File: nano_partial_gfx1201_v1.s
// Description: Nano signed KV, one wave per head and 32 selected rows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_partial_gfx1201_v1.s
// =============================================================================

        .text
        // Keys, values, queries, indices, output, count, capacity, half, reserved.
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_mov_b32 s18, ttmp9
        s_and_b32 s19, s18, 15
        s_lshl_b32 s19, s19, 10
        s_lshr_b32 s20, s18, 4
        s_lshl_b32 s20, s20, 7
        s_mul_i32 s21, s18, 1032
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        v_lshlrev_b32 v1, 5, v0
        v_add_u32 v3, s21, v1
        v_add_u32 v1, s19, v1
        s_wait_kmcnt 0x0
        global_load_dwordx4 v[4:7], v1, s[8:9]
        global_load_dwordx4 v[8:11], v1, s[8:9] offset:16
        s_lshl_b32 s14, s14, 2
        s_add_u32 s22, s20, 128
        s_min_u32 s22, s22, s14
        s_add_u32 s26, s16, 3
        v_mov_b32 v20, 0xff7fffff
        v_mov_b32 v21, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        s_wait_loadcnt 0x0
.Lnext:
        s_load_dword s23, s[10:11], s20
        s_wait_kmcnt 0x0
        s_cmp_ge_u32 s23, s15
        s_cbranch_scc1 .Linvalid
        s_lshl_b32 s23, s23, 5
        v_add_u32 v2, s23, v0
        v_lshlrev_b32 v2, s26, v2
        s_cmp_eq_u32 s16, 0
        s_cbranch_scc1 .Lbytek
        global_load_dwordx4 v[32:35], v2, s[4:5]
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v24, v32
        v_lshrrev_b32 v32, 16, v32
        v_cvt_f32_f16_e32 v25, v32
        v_cvt_f32_f16_e32 v26, v33
        v_lshrrev_b32 v33, 16, v33
        v_cvt_f32_f16_e32 v27, v33
        v_cvt_f32_f16_e32 v28, v34
        v_lshrrev_b32 v34, 16, v34
        v_cvt_f32_f16_e32 v29, v34
        v_cvt_f32_f16_e32 v30, v35
        v_lshrrev_b32 v35, 16, v35
        v_cvt_f32_f16_e32 v31, v35
        s_branch .Ldonek
.Lbytek:
        global_load_dwordx2 v[32:33], v2, s[4:5]
        s_wait_loadcnt 0x0
        v_cvt_pk_f32_fp8 v[24:25], v32 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v32 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v33 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v33 op_sel:[1,0]
.Ldonek:
        v_mul_f32 v22, v4, v24
        v_fma_f32 v22, v5, v25, v22
        v_fma_f32 v22, v6, v26, v22
        v_fma_f32 v22, v7, v27, v22
        v_fma_f32 v22, v8, v28, v22
        v_fma_f32 v22, v9, v29, v22
        v_fma_f32 v22, v10, v30, v22
        v_fma_f32 v22, v11, v31, v22
        v_permlanex16_b32 v23, v22, s24, s25
        v_add_f32 v22, v23, v22
        v_add_f32_dpp v22, v22, v22 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v22, v22, v22 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mul_f32 v22, 0x3d800000, v22
        v_cmp_class_f32 vcc_lo, v22, 0x207
        s_cbranch_vccnz .Linvalid
        v_max_f32 v23, v20, v22
        v_sub_f32 v1, v20, v23
        v_sub_f32 v22, v22, v23
        v_mov_b32 v20, v23
        v_mul_f32 v1, 0x3fb8aa3b, v1
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_exp_f32 v1, v1
        v_exp_f32 v22, v22
        v_fma_f32 v21, v21, v1, v22
        s_cmp_eq_u32 s16, 0
        s_cbranch_scc1 .Lbytev
        global_load_dwordx4 v[32:35], v2, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f32_f16_e32 v24, v32
        v_lshrrev_b32 v32, 16, v32
        v_cvt_f32_f16_e32 v25, v32
        v_cvt_f32_f16_e32 v26, v33
        v_lshrrev_b32 v33, 16, v33
        v_cvt_f32_f16_e32 v27, v33
        v_cvt_f32_f16_e32 v28, v34
        v_lshrrev_b32 v34, 16, v34
        v_cvt_f32_f16_e32 v29, v34
        v_cvt_f32_f16_e32 v30, v35
        v_lshrrev_b32 v35, 16, v35
        v_cvt_f32_f16_e32 v31, v35
        s_branch .Ldonev
.Lbytev:
        global_load_dwordx2 v[32:33], v2, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_pk_f32_fp8 v[24:25], v32 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[26:27], v32 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[28:29], v33 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[30:31], v33 op_sel:[1,0]
.Ldonev:
        v_mul_f32 v12, v1, v12
        v_fma_f32 v12, v22, v24, v12
        v_mul_f32 v13, v1, v13
        v_fma_f32 v13, v22, v25, v13
        v_mul_f32 v14, v1, v14
        v_fma_f32 v14, v22, v26, v14
        v_mul_f32 v15, v1, v15
        v_fma_f32 v15, v22, v27, v15
        v_mul_f32 v16, v1, v16
        v_fma_f32 v16, v22, v28, v16
        v_mul_f32 v17, v1, v17
        v_fma_f32 v17, v22, v29, v17
        v_mul_f32 v18, v1, v18
        v_fma_f32 v18, v22, v30, v18
        v_mul_f32 v19, v1, v19
        v_fma_f32 v19, v22, v31, v19
        s_add_u32 s20, s20, 4
        s_cmp_lt_u32 s20, s22
        s_cbranch_scc1 .Lnext
        s_branch .Lstore
.Linvalid:
        v_mov_b32 v21, 0x7fc00000
.Lstore:
        global_store_dwordx4 v3, v[12:15], s[12:13]
        global_store_dwordx4 v3, v[16:19], s[12:13] offset:16
        s_mov_b32 exec_lo, 1
        global_store_dwordx2 v3, v[20:21], s[12:13] offset:1024
        s_wait_storecnt 0x0
        s_endpgm
