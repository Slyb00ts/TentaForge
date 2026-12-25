// =============================================================================
// File: nano_sparse_seek_gfx1201_v1.s
// Description: The Nano index's query heads as E4M3 codes, and the factors of their dots.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sparse_seek_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        v_and_b32 v0, 31, v0
        s_lshl_b32 s12, ttmp9, 11
        v_lshlrev_b32 v1, 6, v0
        v_add_nc_u32 v1, s12, v1
        s_lshl_b32 s13, ttmp9, 9
        v_lshlrev_b32 v2, 4, v0
        s_wait_alu 0xfffe
        v_add_nc_u32 v2, s13, v2
        s_lshl_b32 s14, ttmp9, 4
        v_lshrrev_b32 v3, 3, v0
        v_lshlrev_b32 v3, 2, v3
        v_add_nc_u32 v3, s14, v3
        s_wait_kmcnt 0x0
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:0
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:16
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:32
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:48
        global_load_dword v4, v3, s[6:7]
        s_wait_loadcnt 0x0
        // v5 the largest number of the head, v6 zero where each of them and the weight is one
        v_mov_b32 v5, 0
        v_mul_f32 v6, 0, v4
        v_max_num_f32 v5, v5, |v16|
        v_fma_f32 v6, v16, 0, v6
        v_max_num_f32 v5, v5, |v17|
        v_fma_f32 v6, v17, 0, v6
        v_max_num_f32 v5, v5, |v18|
        v_fma_f32 v6, v18, 0, v6
        v_max_num_f32 v5, v5, |v19|
        v_fma_f32 v6, v19, 0, v6
        v_max_num_f32 v5, v5, |v20|
        v_fma_f32 v6, v20, 0, v6
        v_max_num_f32 v5, v5, |v21|
        v_fma_f32 v6, v21, 0, v6
        v_max_num_f32 v5, v5, |v22|
        v_fma_f32 v6, v22, 0, v6
        v_max_num_f32 v5, v5, |v23|
        v_fma_f32 v6, v23, 0, v6
        v_max_num_f32 v5, v5, |v24|
        v_fma_f32 v6, v24, 0, v6
        v_max_num_f32 v5, v5, |v25|
        v_fma_f32 v6, v25, 0, v6
        v_max_num_f32 v5, v5, |v26|
        v_fma_f32 v6, v26, 0, v6
        v_max_num_f32 v5, v5, |v27|
        v_fma_f32 v6, v27, 0, v6
        v_max_num_f32 v5, v5, |v28|
        v_fma_f32 v6, v28, 0, v6
        v_max_num_f32 v5, v5, |v29|
        v_fma_f32 v6, v29, 0, v6
        v_max_num_f32 v5, v5, |v30|
        v_fma_f32 v6, v30, 0, v6
        v_max_num_f32 v5, v5, |v31|
        v_fma_f32 v6, v31, 0, v6
        v_max_num_f32_dpp v5, v5, v5 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v5, v5, v5 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_max_num_f32_dpp v5, v5, v5 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_frexp_exp_i32_f32 v7, v5
        v_sub_nc_u32 v8, 8, v7
        v_add_nc_u32 v7, -8, v7
        v_ldexp_f32 v16, v16, v8
        v_ldexp_f32 v17, v17, v8
        v_ldexp_f32 v18, v18, v8
        v_ldexp_f32 v19, v19, v8
        v_ldexp_f32 v20, v20, v8
        v_ldexp_f32 v21, v21, v8
        v_ldexp_f32 v22, v22, v8
        v_ldexp_f32 v23, v23, v8
        v_ldexp_f32 v24, v24, v8
        v_ldexp_f32 v25, v25, v8
        v_ldexp_f32 v26, v26, v8
        v_ldexp_f32 v27, v27, v8
        v_ldexp_f32 v28, v28, v8
        v_ldexp_f32 v29, v29, v8
        v_ldexp_f32 v30, v30, v8
        v_ldexp_f32 v31, v31, v8
        v_cvt_pk_fp8_f32 v12, v16, v17
        v_cvt_pk_fp8_f32 v12, v18, v19 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v13, v20, v21
        v_cvt_pk_fp8_f32 v13, v22, v23 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v14, v24, v25
        v_cvt_pk_fp8_f32 v14, v26, v27 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v15, v28, v29
        v_cvt_pk_fp8_f32 v15, v30, v31 op_sel:[0,0,1]
        global_store_dwordx4 v2, v[12:15], s[8:9]
        v_mul_f32 v4, 0x3d3504f3, v4
        v_ldexp_f32 v4, v4, v7
        v_cmp_class_f32 vcc_lo, v6, 0x207
        v_mov_b32 v5, 0x7fc00000
        v_cndmask_b32 v4, v4, v5, vcc_lo
        s_mov_b32 exec_lo, 0x1010101
        global_store_dword v3, v4, s[10:11]
        s_endpgm
