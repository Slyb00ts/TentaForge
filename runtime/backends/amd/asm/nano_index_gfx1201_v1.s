// =============================================================================
// File: nano_index_gfx1201_v1.s
// Description: Four signed query weights over one normalized Nano index row.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_index_gfx1201_v1.s
// =============================================================================

        .text
        // index keys, queries, weights, scores. One visible row per wave.
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_mov_b32 s12, ttmp9
        s_lshl_b32 s13, s12, 7
        s_lshl_b32 s14, s12, 2
        s_mov_b32 s24, 0x76543210
        s_mov_b32 s25, 0xfedcba98
        v_lshlrev_b32 v1, 2, v0
        v_add_u32 v1, s13, v1
        v_lshlrev_b32 v2, 4, v0
        v_mov_b32 v3, s14
        v_mov_b32 v4, 0
        s_wait_kmcnt 0x0
        global_load_dword v5, v1, s[4:5]
        s_load_dwordx4 s[16:19], s[8:9], 0x0
        s_wait_loadcnt 0x0
        v_cvt_pk_f32_fp8 v[8:9], v5 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[10:11], v5 op_sel:[1,0]
        s_wait_kmcnt 0x0
        global_load_dwordx4 v[12:15], v2, s[6:7]
        v_mov_b32 v6, s16
        v_mul_f32 v6, 0x3d3504f3, v6
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cmp_class_f32 vcc_lo, v18, 0x207
        v_max_f32 v18, 0, v18
        v_mov_b32 v7, 0x7fc00000
        v_cndmask_b32 v18, v18, v7, vcc_lo
        v_fma_f32 v4, v18, v6, v4
        v_add_u32 v2, 512, v2
        global_load_dwordx4 v[12:15], v2, s[6:7]
        v_mov_b32 v6, s17
        v_mul_f32 v6, 0x3d3504f3, v6
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cmp_class_f32 vcc_lo, v18, 0x207
        v_max_f32 v18, 0, v18
        v_mov_b32 v7, 0x7fc00000
        v_cndmask_b32 v18, v18, v7, vcc_lo
        v_fma_f32 v4, v18, v6, v4
        v_add_u32 v2, 512, v2
        global_load_dwordx4 v[12:15], v2, s[6:7]
        v_mov_b32 v6, s18
        v_mul_f32 v6, 0x3d3504f3, v6
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cmp_class_f32 vcc_lo, v18, 0x207
        v_max_f32 v18, 0, v18
        v_mov_b32 v7, 0x7fc00000
        v_cndmask_b32 v18, v18, v7, vcc_lo
        v_fma_f32 v4, v18, v6, v4
        v_add_u32 v2, 512, v2
        global_load_dwordx4 v[12:15], v2, s[6:7]
        v_mov_b32 v6, s19
        v_mul_f32 v6, 0x3d3504f3, v6
        s_wait_loadcnt 0x0
        v_mul_f32 v18, v8, v12
        v_fma_f32 v18, v9, v13, v18
        v_fma_f32 v18, v10, v14, v18
        v_fma_f32 v18, v11, v15, v18
        v_permlanex16_b32 v19, v18, s24, s25
        v_add_f32 v18, v19, v18
        v_add_f32_dpp v18, v18, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v18, v18, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_cmp_class_f32 vcc_lo, v18, 0x207
        v_max_f32 v18, 0, v18
        v_mov_b32 v7, 0x7fc00000
        v_cndmask_b32 v18, v18, v7, vcc_lo
        v_fma_f32 v4, v18, v6, v4
        s_mov_b32 exec_lo, 1
        global_store_dword v3, v4, s[10:11]
        s_wait_storecnt 0x0
        s_endpgm
