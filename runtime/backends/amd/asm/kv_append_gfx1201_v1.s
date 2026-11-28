// =============================================================================
// File: kv_append_gfx1201_v1.s
// Description: Project-owned gfx1201 FP16 key/value cache append kernel source.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj kv_append_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_waitcnt lgkmcnt(0)
        v_lshl_or_b32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 2, v1
        global_load_dword v3, v2, s[8:9]
        global_load_dword v4, v2, s[10:11]
        v_mov_b32 v5, s12
        v_lshlrev_b32 v5, 10, v5
        v_mov_b32 v6, s13
        v_lshlrev_b32 v6, 24, v6
        v_add_u32 v5, v5, v6
        v_add_u32 v5, v5, v1
        v_lshlrev_b32 v5, 1, v5
        s_waitcnt vmcnt(0)
        v_cvt_f16_f32 v3, v3
        v_cvt_f16_f32 v4, v4
        global_store_short v5, v3, s[4:5]
        global_store_short v5, v4, s[6:7]
        s_waitcnt vmcnt(0)
        s_endpgm
