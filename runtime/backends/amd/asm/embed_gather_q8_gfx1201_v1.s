// =============================================================================
// File: embed_gather_q8_gfx1201_v1.s
// Description: Project-owned gfx1201 embedding lookup over a resident Q8_0 table: one workgroup per token expands that token's row of the interleaved Q8_0 step layout into the single-precision hidden state. The hidden width is the step count the host passes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj embed_gather_q8_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] hidden state out, s[6:7] table, s[8:9] token ids, s12 steps a row
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        // this workgroup's token, and where its row of the hidden state begins
        s_mov_b32 s13, ttmp9
        s_lshl_b32 s14, s13, 2
        v_mov_b32 v1, s14
        global_load_dword v2, v1, s[8:9]
        s_mul_i32 s15, s12, 8704
        s_lshl_b32 s16, s12, 10
        s_mul_i32 s17, s13, s16
        v_lshlrev_b32 v3, 2, v0
        v_add_u32 v3, s17, v3
        // this thread's scale (one per thirty-two values) and value inside a step
        v_lshrrev_b32 v4, 5, v0
        v_lshlrev_b32 v4, 1, v4
        v_add_u32 v5, 16, v0
        s_wait_loadcnt 0x0
        // the token's row: its group of thirty-two, then its place in the group
        v_lshrrev_b32 v6, 5, v2
        s_wait_alu 0xfffe
        v_mul_lo_u32 v6, s15, v6
        v_and_b32 v7, 31, v2
        v_mul_u32_u24 v7, 272, v7
        v_add_u32 v6, v6, v7
        v_add_u32 v8, v6, v4
        v_add_u32 v9, v6, v5
        s_mov_b32 s18, 0
.Lstep:
        global_load_u16 v10, v8, s[6:7]
        global_load_ubyte v11, v9, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v10, v10
        // the stored byte is the value XOR 0x80, so the value is the byte less 128
        v_add_u32 v11, 0xffffff80, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v10, v10, v11
        global_store_dword v3, v10, s[4:5]
        v_add_u32 v8, 8704, v8
        v_add_u32 v9, 8704, v9
        v_add_u32 v3, 0x400, v3
        s_add_u32 s18, s18, 1
        s_cmp_lt_u32 s18, s12
        s_cbranch_scc1 .Lstep
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
