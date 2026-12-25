// =============================================================================
// File: embed_gather_q6_gfx1201_v1.s
// Description: Project-owned gfx1201 embedding lookup over a resident Q6_K table: one workgroup per token expands that token's row of the interleaved Q6_K step layout into the single-precision hidden state, one thread an element, in ggml's arithmetic order. The hidden width is the step count the host passes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj embed_gather_q6_gfx1201_v1.s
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
        s_mul_i32 s15, s12, 6720
        s_lshl_b32 s16, s12, 10
        s_mul_i32 s17, s13, s16
        v_lshlrev_b32 v3, 2, v0
        v_add_u32 v3, s17, v3
        // this thread's element: its half n, its quarter and its place l in the quarter
        v_lshrrev_b32 v4, 7, v0
        v_and_b32 v5, 0x7f, v0
        v_lshrrev_b32 v6, 5, v5
        v_and_b32 v7, 31, v5
        // its low nibble's byte, 64 n + l + 32 (quarter % 2), and the nibble's shift
        v_lshlrev_b32 v8, 6, v4
        v_add_u32 v8, v8, v7
        v_and_b32 v9, 1, v6
        v_lshlrev_b32 v9, 5, v9
        v_add_u32 v8, v8, v9
        v_lshrrev_b32 v10, 1, v6
        v_lshlrev_b32 v10, 2, v10
        // its high bits' byte, 128 + 32 n + l, and their shift, 2 quarter
        v_lshlrev_b32 v11, 5, v4
        v_add_u32 v11, v11, v7
        v_add_u32 v11, 128, v11
        v_lshlrev_b32 v12, 1, v6
        // its scale, 192 + 8 n + l / 16 + 2 quarter
        v_lshlrev_b32 v13, 3, v4
        v_lshrrev_b32 v14, 4, v7
        v_add_u32 v13, v13, v14
        v_add_u32 v13, v13, v12
        v_add_u32 v13, 192, v13
        s_wait_loadcnt 0x0
        // the token's row: its group of thirty-two, then its place in the group
        v_lshrrev_b32 v14, 5, v2
        s_wait_alu 0xfffe
        v_mul_lo_u32 v14, s15, v14
        v_and_b32 v15, 31, v2
        v_mul_u32_u24 v15, 210, v15
        v_add_u32 v14, v14, v15
        s_mov_b32 s18, 0
.Lstep:
        v_add_u32 v16, v14, v8
        global_load_ubyte v17, v16, s[6:7]
        v_add_u32 v16, v14, v11
        global_load_ubyte v18, v16, s[6:7]
        v_add_u32 v16, v14, v13
        global_load_sbyte v19, v16, s[6:7]
        global_load_u16 v20, v14, s[6:7] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v17, v10, v17
        v_and_b32 v17, 15, v17
        v_lshrrev_b32 v18, v12, v18
        v_and_b32 v18, 3, v18
        v_lshl_or_b32 v17, v18, 4, v17
        // the stored value is biased by thirty-two
        v_add_u32 v17, 0xffffffe0, v17
        v_cvt_f32_i32 v17, v17
        v_cvt_f32_i32 v19, v19
        v_cvt_f32_f16 v20, v20
        v_mul_f32 v20, v20, v19
        v_mul_f32 v20, v20, v17
        global_store_dword v3, v20, s[4:5]
        v_add_u32 v14, 6720, v14
        v_add_u32 v3, 0x400, v3
        s_add_u32 s18, s18, 1
        s_cmp_lt_u32 s18, s12
        s_cbranch_scc1 .Lstep
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
