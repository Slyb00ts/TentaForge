// =============================================================================
// File: tr_probe_gfx1201_v1.s
// Description: Single-wave gfx1201 probe of `global_load_tr_b128`, checking on hardware that the address each lane supplies turns one transposed load into a ready matrix-instruction operand of a transposed value tile.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj tr_probe_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_waitcnt lgkmcnt(0)
        v_and_b32 v1, 31, v0
        // donor lane D supplies the address of row 8*(D/16) + (D mod 8), column 8*((D/8) mod 2)
        v_lshrrev_b32 v2, 4, v1
        v_lshlrev_b32 v2, 3, v2
        v_and_b32 v3, 7, v1
        v_add_u32 v2, v3, v2
        v_mul_lo_u32 v2, s8, v2
        v_lshrrev_b32 v3, 3, v1
        v_and_b32 v3, 1, v3
        v_lshlrev_b32 v3, 3, v3
        v_add_u32 v2, v3, v2
        v_lshlrev_b32 v2, 1, v2
        global_load_tr_b128 v[4:7], v2, s[6:7]
        v_lshlrev_b32 v8, 4, v1
        s_waitcnt vmcnt(0)
        global_store_dwordx4 v8, v[4:7], s[4:5]
        s_waitcnt vmcnt(0)
        s_endpgm
