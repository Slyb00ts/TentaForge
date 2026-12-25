// =============================================================================
// File: nano_step_embed_q6k_gfx1201_v1.s
// Description: Nano token embeddings from the file's own rows, 256 columns a workgroup.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_embed_q6k_gfx1201_v1.s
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
        s_mul_i32 s17, s13, 210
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
        v_lshrrev_b32 v4, 2, v3
        v_and_b32 v5, 1, v3
        v_lshlrev_b32 v5, 5, v5
        v_lshl_add_u32 v5, v4, 6, v5
        v_add_nc_u32 v5, v5, v2
        global_load_ubyte v6, v5, s[6:7]
        v_lshl_add_u32 v7, v4, 5, v2
        global_load_ubyte v7, v7, s[6:7] offset:128
        v_lshrrev_b32 v8, 4, v0
        global_load_sbyte v8, v8, s[6:7] offset:192
        v_mov_b32 v9, 0
        global_load_u16 v9, v9, s[6:7] offset:208
        v_bfe_u32 v10, v3, 1, 1
        v_lshlrev_b32 v10, 2, v10
        v_and_b32 v11, 3, v3
        v_lshlrev_b32 v11, 1, v11
        s_wait_loadcnt 0x0
        v_lshrrev_b32 v6, v10, v6
        v_and_b32 v6, 15, v6
        v_lshrrev_b32 v7, v11, v7
        v_and_b32 v7, 3, v7
        v_lshl_or_b32 v6, v7, 4, v6
        v_subrev_nc_u32 v6, 32, v6
        v_cvt_f32_i32 v6, v6
        v_cvt_f32_i32 v8, v8
        v_cvt_f32_f16 v9, v9.l
        v_mul_f32 v9, v9, v8
        v_mul_f32 v6, v9, v6
        global_store_dword v1, v6, s[8:9]
        s_endpgm
