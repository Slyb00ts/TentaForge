// =============================================================================
// File: nano_sample_send_gfx1201_v1.s
// Description: Publish the selected Nano draws and judgments to the selection page.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_sample_send_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0
        s_load_dwordx4 s[12:15], s[0:1], 32
        s_mov_b32 s16, ttmp9
        s_lshl_b32 s17, s16, 5
        v_add_nc_u32_e32 v1, s17, v0
        s_wait_kmcnt 0
        s_bitcmp1_b32 s16, 0
        s_cselect_b32 s18, s13, s12
        s_cselect_b32 s19, s15, s14
        s_bitcmp1_b32 s16, 1
        s_cselect_b32 s18, s19, s18
        s_mov_b32 exec_lo, s18
        s_cbranch_execz .Lend
        v_lshlrev_b32_e32 v6, 4, v1
        global_load_dwordx4 v[2:5], v6, s[4:5]
        v_lshlrev_b32_e32 v1, 2, v1
        s_wait_loadcnt 0
        global_store_dword v1, v2, s[6:7]
        global_store_dwordx4 v6, v[2:5], s[8:9]
        s_wait_storecnt 0
.Lend:
        s_endpgm
