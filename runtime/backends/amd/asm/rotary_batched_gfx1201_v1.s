// =============================================================================
// File: rotary_batched_gfx1201_v1.s
// Description: Project-owned gfx1201 batched interleaved rotary embedding. One thread owns one pair; the pair index inside a token and the head-relative coefficient index both fall out of the flat identifier, because a token holds a power-of-two number of pairs and the coefficient pattern repeats every head.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rotary_batched_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_waitcnt lgkmcnt(0)
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 3, v1
        v_lshrrev_b32 v3, s12, v1
        v_lshlrev_b32 v3, 6, v3
        v_and_b32 v12, 63, v1
        v_add_u32 v3, v12, v3
        v_lshlrev_b32 v3, 2, v3
        global_load_dwordx2 v[4:5], v2, s[6:7]
        global_load_dword v6, v3, s[8:9]
        global_load_dword v7, v3, s[10:11]
        s_waitcnt vmcnt(0)
        // Two products and one add, in the order the reference uses, rather than a fused
        // multiply-add: the frozen contract compares against that exact rounding.
        v_mul_f32 v8, v4, v6
        v_mul_f32 v10, v5, v7
        v_sub_f32 v8, v8, v10
        v_mul_f32 v9, v4, v7
        v_mul_f32 v11, v5, v6
        v_add_f32 v9, v9, v11
        global_store_dwordx2 v2, v[8:9], s[4:5]
        s_waitcnt vmcnt(0)
        s_endpgm
