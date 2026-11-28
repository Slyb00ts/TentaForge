// =============================================================================
// File: copy_flat_gfx1201_v1.s
// Description: Project-owned gfx1201 flat copy: dwordx4 per slot with several loads in flight, so a key/value prefix leaves the device by being written by it rather than read across the aperture.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj copy_flat_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] destination, s[6:7] source, s8 quads of sixteen bytes
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_wait_kmcnt 0x0
        // the workgroup identifier this dispatch put in ttmp9
        s_mov_b32 s9, ttmp9
        s_mul_i32 s10, s9, 512
        v_add_u32 v1, s10, v0
        // 2 loads are issued before the first is waited on, which is what fills the memory
        // pipeline; one load per thread leaves a wave stalled for a whole round trip
        v_add_u32 v2, 0, v1
        v_lshlrev_b32 v3, 4, v2
        v_add_u32 v4, 256, v1
        v_lshlrev_b32 v5, 4, v4
        // a quad past the end is a lane that does nothing, not a store past the buffer
        v_cmp_lt_u32 vcc_lo, v2, s8
        s_and_saveexec_b32 s12, vcc_lo
        global_load_dwordx4 v[6:9], v3, s[6:7]
        s_mov_b32 exec_lo, s12
        // a quad past the end is a lane that does nothing, not a store past the buffer
        v_cmp_lt_u32 vcc_lo, v4, s8
        s_and_saveexec_b32 s13, vcc_lo
        global_load_dwordx4 v[10:13], v5, s[6:7]
        s_mov_b32 exec_lo, s13
        s_wait_loadcnt 0x1
        v_cmp_lt_u32 vcc_lo, v2, s8
        s_and_saveexec_b32 s12, vcc_lo
        global_store_dwordx4 v3, v[6:9], s[4:5]
        s_mov_b32 exec_lo, s12
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_u32 vcc_lo, v4, s8
        s_and_saveexec_b32 s13, vcc_lo
        global_store_dwordx4 v5, v[10:13], s[4:5]
        s_mov_b32 exec_lo, s13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
