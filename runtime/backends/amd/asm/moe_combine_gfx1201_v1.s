// =============================================================================
// File: moe_combine_gfx1201_v1.s
// Description: Project-owned gfx1201 combine of the routed feed-forward (ADR-0066): one thread an element, ffn = ((+0 + f32(w0 * y0)) + f32(w1 * y1)) + ... over the row's eight slots in ascending expert order, each product and each sum rounded apart, then x + ffn; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj moe_combine_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] residual, s[8:9] expert outputs, s[10:11] routes, s[12:13] places,
        // s14 n, s15 the shift of n / 256
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // s17 = the row, s19 = the first column
        s_mov_b32 s16, ttmp9
        s_lshr_b32 s17, s16, s15
        s_lshl_b32 s18, 1, s15
        s_add_u32 s18, s18, -1
        s_and_b32 s19, s16, s18
        s_lshl_b32 s19, s19, 8
        v_add_nc_u32 v1, s19, v0
        // the row's eight weights and the eight sorted rows its pairs landed on
        s_lshl_b32 s20, s17, 6
        s_add_u32 s20, s20, 32
        s_add_u32 s22, s10, s20
        s_addc_u32 s23, s11, 0
        s_load_dwordx8 s[40:47], s[22:23], 0x0
        s_lshl_b32 s20, s17, 5
        s_add_u32 s24, s12, s20
        s_addc_u32 s25, s13, 0
        s_load_dwordx8 s[48:55], s[24:25], 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s26, s48, s14
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v10, v3, s[8:9]
        s_mul_i32 s26, s49, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v11, v3, s[8:9]
        s_mul_i32 s26, s50, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v12, v3, s[8:9]
        s_mul_i32 s26, s51, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v13, v3, s[8:9]
        s_mul_i32 s26, s52, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v14, v3, s[8:9]
        s_mul_i32 s26, s53, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v15, v3, s[8:9]
        s_mul_i32 s26, s54, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v16, v3, s[8:9]
        s_mul_i32 s26, s55, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v17, v3, s[8:9]
        s_mul_i32 s26, s17, s14
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s26, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v4, v3, s[6:7]
        s_wait_loadcnt 0x0
        // from +0, the slots in ascending expert order, each product rounded then added
        v_mov_b32 v2, 0
        v_mul_f32 v10, s40, v10
        v_add_f32 v2, v2, v10
        v_mul_f32 v11, s41, v11
        v_add_f32 v2, v2, v11
        v_mul_f32 v12, s42, v12
        v_add_f32 v2, v2, v12
        v_mul_f32 v13, s43, v13
        v_add_f32 v2, v2, v13
        v_mul_f32 v14, s44, v14
        v_add_f32 v2, v2, v14
        v_mul_f32 v15, s45, v15
        v_add_f32 v2, v2, v15
        v_mul_f32 v16, s46, v16
        v_add_f32 v2, v2, v16
        v_mul_f32 v17, s47, v17
        v_add_f32 v2, v2, v17
        v_add_f32 v4, v4, v2
        global_store_dword v3, v4, s[4:5]
        s_endpgm
