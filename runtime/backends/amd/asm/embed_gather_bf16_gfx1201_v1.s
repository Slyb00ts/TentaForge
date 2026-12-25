// =============================================================================
// File: embed_gather_bf16_gfx1201_v1.s
// Description: Project-owned gfx1201 embedding lookup over a resident BF16 table: one workgroup per token widens that token's row of the interleaved BF16 step layout into the single-precision hidden state, exactly. The hidden width is the step count the host passes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj embed_gather_bf16_gfx1201_v1.s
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
        s_mul_i32 s15, s12, 16384
        s_lshl_b32 s16, s12, 10
        s_mul_i32 s17, s13, s16
        v_lshlrev_b32 v3, 2, v0
        v_add_u32 v3, s17, v3
        // where this thread's element e = v0 sits inside a step: 256h + 16g + 2 o(e mod 8)
        v_lshrrev_b32 v4, 3, v0
        v_and_b32 v4, 1, v4
        v_lshlrev_b32 v4, 8, v4
        v_lshrrev_b32 v5, 4, v0
        v_lshlrev_b32 v5, 4, v5
        v_add_u32 v4, v4, v5
        // o(i): bit 2 kept, bits 0 and 1 swapped
        v_and_b32 v5, 4, v0
        v_and_b32 v6, 1, v0
        v_lshlrev_b32 v6, 1, v6
        v_or_b32 v5, v5, v6
        v_bfe_u32 v6, v0, 1, 1
        v_or_b32 v5, v5, v6
        v_lshlrev_b32 v5, 1, v5
        v_add_u32 v4, v4, v5
        s_wait_loadcnt 0x0
        // the token's row: its group of thirty-two, then its place in the group
        v_lshrrev_b32 v6, 5, v2
        s_wait_alu 0xfffe
        v_mul_lo_u32 v6, s15, v6
        v_and_b32 v7, 31, v2
        v_mul_u32_u24 v7, 512, v7
        v_add_u32 v6, v6, v7
        v_add_u32 v8, v6, v4
        s_mov_b32 s18, 0
.Lstep:
        global_load_u16 v10, v8, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshlrev_b32 v10, 16, v10
        global_store_dword v3, v10, s[4:5]
        v_add_u32 v8, 16384, v8
        v_add_u32 v3, 0x400, v3
        s_add_u32 s18, s18, 1
        s_cmp_lt_u32 s18, s12
        s_cbranch_scc1 .Lstep
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
