// =============================================================================
// File: rotary_half_gfx1201_v1.s
// Description: Project-owned gfx1201 in-place interleaved rotary over a half-precision key cache. One thread owns one pair; the head-relative coefficient index falls out of the flat identifier, and the token index the shift leaves decides whether the table is walked or read once.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rotary_half_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] destination, s[6:7] source, s[8:9] cosine, s[10:11] sine, s12 token shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the pair this thread owns, flat across the whole span
        v_lshl_add_u32 v1, ttmp9, 8, v0
        // a pair is two halves, so four bytes
        v_lshlrev_b32 v2, 2, v1
        // coefficient index: the token the shift leaves, then the pair inside its head
        v_lshrrev_b32 v3, s12, v1
        v_lshlrev_b32 v3, 6, v3
        v_and_b32 v4, 63, v1
        v_add_u32 v3, v4, v3
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v5, v2, s[6:7]
        global_load_dword v6, v3, s[8:9]
        global_load_dword v7, v3, s[10:11]
        s_wait_loadcnt 0x0
        // the pair widened, rotated in single precision, and narrowed back
        v_cvt_f32_f16 v8, v5
        v_lshrrev_b32 v9, 16, v5
        v_cvt_f32_f16 v9, v9
        v_mul_f32 v10, v8, v6
        v_mul_f32 v11, v9, v7
        v_sub_f32 v10, v10, v11
        v_mul_f32 v12, v8, v7
        v_mul_f32 v13, v9, v6
        v_add_f32 v12, v12, v13
        v_cvt_f16_f32 v10, v10
        v_cvt_f16_f32 v12, v12
        v_and_b32 v10, 0xffff, v10
        v_lshlrev_b32 v12, 16, v12
        v_or_b32 v10, v10, v12
        global_store_dword v2, v10, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
