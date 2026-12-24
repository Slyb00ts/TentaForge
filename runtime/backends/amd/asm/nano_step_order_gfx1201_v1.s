// =============================================================================
// File: nano_step_order_gfx1201_v1.s
// Description: The stored positions of a short Nano seat in their order, from its list of cache blocks.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_order_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        v_and_b32 v0, 0x3ff, v0
        s_wait_kmcnt 0x0
        s_mul_i32 s46, ttmp9, 32
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, ttmp9, 8192
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        s_load_dwordx2 s[10:11], s[4:5], 0x8
        s_bfm_b32 s12, s8, 0
        s_wait_kmcnt 0x0
        v_add_nc_u32 v1, 0, v0
        v_lshrrev_b32 v3, s8, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v4, v3, s[10:11]
        v_add_nc_u32 v2, 1024, v0
        v_lshrrev_b32 v3, s8, v2
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v5, v3, s[10:11]
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v0, 2, v0
        v_mul_lo_u32 v4, s9, v4
        v_and_b32 v1, s12, v1
        v_add_nc_u32 v4, v4, v1
        global_store_dword v0, v4, s[6:7] offset:0
        v_mul_lo_u32 v5, s9, v5
        v_and_b32 v2, s12, v2
        v_add_nc_u32 v5, v5, v2
        global_store_dword v0, v5, s[6:7] offset:4096
        s_endpgm
