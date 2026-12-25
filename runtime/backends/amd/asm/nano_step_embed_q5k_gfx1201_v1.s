// =============================================================================
// File: nano_step_embed_q5k_gfx1201_v1.s
// Description: Nano token embeddings from the file's own rows, 256 columns a workgroup.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_embed_q5k_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        v_and_b32 v0, 0xff, v0
        s_mul_hi_u32 s12, ttmp9, 0x15555556
        s_mul_i32 s13, s12, 12
        s_sub_u32 s13, ttmp9, s13
        s_lshl_b32 s14, s12, 2
        s_wait_kmcnt 0x0
        s_load_dword s15, s[4:5], s14
        s_mul_i32 s16, s12, 12288
        s_lshl_b32 s17, s13, 10
        s_add_u32 s16, s16, s17
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v1, s16, v1
        s_mul_i32 s17, s13, 176
        s_wait_kmcnt 0x0
        s_mul_hi_u32 s18, s15, s10
        s_mul_i32 s19, s15, s10
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, s17
        s_addc_u32 s18, s18, 0
        s_add_u32 s6, s6, s19
        s_addc_u32 s7, s7, s18
        v_and_b32 v2, 31, v0
        v_lshrrev_b32 v3, 5, v0
        // v2 the column in its 32, v3 the 32 columns it is in
        v_lshrrev_b32 v4, 1, v3
        v_lshl_add_u32 v4, v4, 5, v2
        global_load_ubyte v6, v4, s[6:7] offset:48
        v_and_b32 v5, 1, v3
        v_lshlrev_b32 v5, 2, v5
        v_and_b32 v12, 3, v3
        v_mov_b32 v13, 0
        global_load_ubyte v14, v12, s[6:7] offset:4
        global_load_dword v13, v13, s[6:7]
        global_load_ubyte v15, v12, s[6:7] offset:8
        global_load_ubyte v16, v12, s[6:7] offset:12
        global_load_ubyte v17, v2, s[6:7] offset:16
        s_wait_loadcnt 0x0
        v_lshrrev_b32 v6, v5, v6
        v_and_b32 v6, 15, v6
        v_lshrrev_b32 v17, v3, v17
        v_and_b32 v17, 1, v17
        v_lshl_or_b32 v6, v17, 4, v6
        // scale and minimum of a sub-block below four, then of one from four on
        v_and_b32 v18, 63, v14
        v_and_b32 v19, 63, v15
        v_and_b32 v20, 15, v16
        v_lshrrev_b32 v14, 6, v14
        v_lshl_or_b32 v20, v14, 4, v20
        v_lshrrev_b32 v21, 4, v16
        v_lshrrev_b32 v15, 6, v15
        v_lshl_or_b32 v21, v15, 4, v21
        v_cmp_gt_u32 vcc_lo, 4, v3
        v_cndmask_b32 v18, v20, v18, vcc_lo
        v_cndmask_b32 v19, v21, v19, vcc_lo
        v_cvt_f32_u32 v18, v18
        v_cvt_f32_u32 v19, v19
        v_cvt_f32_u32 v6, v6
        v_cvt_f32_f16 v8, v13.l
        v_cvt_f32_f16 v9, v13.h
        v_mul_f32 v8, v8, v18
        v_mul_f32 v8, v8, v6
        v_mul_f32 v9, v9, v19
        v_sub_f32 v6, v8, v9
        global_store_dword v1, v6, s[8:9]
        s_endpgm
