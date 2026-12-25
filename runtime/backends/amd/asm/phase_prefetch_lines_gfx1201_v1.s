// =============================================================================
// File: phase_prefetch_lines_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `prefetch_lines_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_prefetch_lines_gfx1201_v1.s
// =============================================================================

        .text
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xc
        // s[74:75] the range's first byte, s76 its sectors of sixty-four bytes (at least one)
        s_load_dwordx2 s[74:75], s[0:1], 0x0
        s_load_dword s76, s[0:1], 0x8
        s_wait_kmcnt 0x0
        // the workgroup identifier this dispatch put in s92: its first sector, and the range's last
        s_mov_b32 s77, s92
        s_mul_i32 s3, s77, 256
        s_sub_u32 s2, s76, 1
        s_wait_alu 0xfffe
        v_add_u32 v1, s3, v0
        v_add_u32 v2, 0, v1
        v_min_u32 v2, s2, v2
        v_lshlrev_b32 v2, 6, v2
        v_add_u32 v3, 64, v1
        v_min_u32 v3, s2, v3
        v_lshlrev_b32 v3, 6, v3
        v_add_u32 v4, 128, v1
        v_min_u32 v4, s2, v4
        v_lshlrev_b32 v4, 6, v4
        v_add_u32 v5, 192, v1
        v_min_u32 v5, s2, v5
        v_lshlrev_b32 v5, 6, v5
        global_load_dword v6, v2, s[74:75]
        global_load_dword v7, v3, s[74:75]
        global_load_dword v8, v4, s[74:75]
        global_load_dword v9, v5, s[74:75]
        s_wait_loadcnt 0x0
        s_setpc_b64 s[102:103]
