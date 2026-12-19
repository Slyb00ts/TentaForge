// =============================================================================
// File: phase_prefetch_lines_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `prefetch_lines_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_prefetch_lines_gfx1201_v1.s
// =============================================================================

        .text
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xc
        // s[4:5] the range's first byte, s6 its sectors of sixty-four bytes (at least one)
        s_load_dwordx2 s[4:5], s[0:1], 0x0
        s_load_dword s6, s[0:1], 0x8
        s_wait_kmcnt 0x0
        // the workgroup identifier this dispatch put in s92: its first sector, and the range's last
        s_mov_b32 s9, s92
        s_mul_i32 s10, s9, 256
        s_sub_u32 s7, s6, 1
        v_add_u32 v1, s10, v0
        v_add_u32 v2, 0, v1
        v_min_u32 v2, s7, v2
        v_lshlrev_b32 v2, 6, v2
        v_add_u32 v3, 64, v1
        v_min_u32 v3, s7, v3
        v_lshlrev_b32 v3, 6, v3
        v_add_u32 v4, 128, v1
        v_min_u32 v4, s7, v4
        v_lshlrev_b32 v4, 6, v4
        v_add_u32 v5, 192, v1
        v_min_u32 v5, s7, v5
        v_lshlrev_b32 v5, 6, v5
        global_load_dword v6, v2, s[4:5]
        global_load_dword v7, v3, s[4:5]
        global_load_dword v8, v4, s[4:5]
        global_load_dword v9, v5, s[4:5]
        s_wait_loadcnt 0x0
        s_setpc_b64 s[102:103]
