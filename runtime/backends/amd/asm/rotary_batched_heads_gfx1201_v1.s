// =============================================================================
// File: rotary_batched_heads_gfx1201_v1.s
// Description: Project-owned gfx1201 batched interleaved rotary embedding over tokens of any number of heads of a hundred and twenty-eight elements. One thread owns one pair; the token is the pair's head row divided by the heads a token holds, and the head-relative coefficient index is the pair inside its head, so every pair is turned by the coefficients and in the operation order rotary_batched uses.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rotary_batched_heads_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 3, v1
        // the pair's head row, then the token: the row over the heads a token holds
        v_lshrrev_b32 v13, 6, v1
        v_mov_b32 v15, v13
        v_cvt_f32_u32 v3, s12
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v14, v15
        v_mul_f32 v3, v14, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v14, s12, v3
        v_sub_u32 v14, v15, v14
        v_cmp_ge_u32 vcc_lo, v14, s12
        v_mov_b32 v15, s12
        v_cndmask_b32 v15, 0, v15, vcc_lo
        v_sub_u32 v14, v14, v15
        v_mov_b32 v15, 1
        v_cndmask_b32 v15, 0, v15, vcc_lo
        v_add_u32 v3, v3, v15
        v_lshlrev_b32 v3, 6, v3
        v_and_b32 v12, 63, v1
        v_add_u32 v3, v12, v3
        v_lshlrev_b32 v3, 2, v3
        global_load_dwordx2 v[4:5], v2, s[6:7]
        global_load_dword v6, v3, s[8:9]
        global_load_dword v7, v3, s[10:11]
        s_wait_loadcnt 0x0
        // two products and one add, in the order the reference uses, as rotary_batched
        v_mul_f32 v8, v4, v6
        v_mul_f32 v10, v5, v7
        v_sub_f32 v8, v8, v10
        v_mul_f32 v9, v4, v7
        v_mul_f32 v11, v5, v6
        v_add_f32 v9, v9, v11
        global_store_dwordx2 v2, v[8:9], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
