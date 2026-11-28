// =============================================================================
// File: stamp_gfx1201_v1.s
// Description: Project-owned gfx1201 diagnostic stamp: one wave reads the device's 100 MHz real-time counter and stores it into the slot the host names, so a pass is timed on the device between its dispatches.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj stamp_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx2 s[4:5], s[0:1], 0x0
        s_load_dword s6, s[0:1], 0x8
        s_sendmsg_rtn_b64 s[8:9], sendmsg(MSG_RTN_GET_REALTIME)
        s_wait_kmcnt 0x0
        s_lshl_b32 s6, s6, 3
        v_mov_b32 v0, s6
        v_mov_b32 v1, s8
        v_mov_b32 v2, s9
        global_store_dwordx2 v0, v[1:2], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
