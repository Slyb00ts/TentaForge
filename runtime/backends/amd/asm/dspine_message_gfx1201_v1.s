// =============================================================================
// File: dspine_message_gfx1201_v1.s
// Description: Project-owned gfx1201 DSpine bridge message: one row a workgroup of 256 threads, m = sigmoid((q + s_prev) + b) * v_prev from the packed rows [q; s; v] of this row and the one before it in its draft block, zero on a block's first row; f32 in and out.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj dspine_message_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] packed, s[8:9] bias, s10 rank, s11 block mask
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // s12 the row; s13 its message's first byte; s14 its packed row's, s15 the previous
        s_mov_b32 s12, ttmp9
        s_mul_i32 s13, s12, s10
        s_lshl_b32 s13, s13, 2
        s_mul_i32 s14, s13, 3
        s_mul_i32 s20, s10, 12
        s_sub_u32 s15, s14, s20
        // s16 the rank in bytes: the sender is one rank past the query, the value two
        s_lshl_b32 s16, s10, 2
        s_lshl_b32 s17, s10, 3
        s_and_b32 s18, s12, s11
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s19, 0
.Lelement:
        s_lshl_b32 s21, s19, 2
        s_wait_alu 0xfffe
        v_add_u32 v2, s21, v1
        v_add_u32 v3, s13, v2
        v_mov_b32 v4, 0
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc1 .Lfirst
        v_add_u32 v5, s14, v2
        global_load_dword v6, v5, s[6:7]
        v_add_u32 v7, s15, v2
        v_add_u32 v7, s16, v7
        global_load_dword v8, v7, s[6:7]
        v_add_u32 v9, s15, v2
        v_add_u32 v9, s17, v9
        global_load_dword v10, v9, s[6:7]
        global_load_dword v11, v2, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // x = (q + s) + b; sigmoid(x) = rcp(1 + 2^(-x log2 e))
        v_add_f32 v6, v6, v8
        v_add_f32 v6, v6, v11
        v_mul_f32 v6, 0xbfb8aa3b, v6
        v_exp_f32 v6, v6
        v_add_f32 v6, 1.0, v6
        v_rcp_f32 v6, v6
        v_mul_f32 v4, v6, v10
.Lfirst:
        global_store_dword v3, v4, s[4:5]
        s_add_u32 s19, s19, 256
        s_cmp_lt_u32 s19, s10
        s_cbranch_scc1 .Lelement
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
