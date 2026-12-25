// =============================================================================
// File: embed_gather_q5_gfx1201_v1.s
// Description: Project-owned gfx1201 embedding lookup over a resident Q5_K table: one workgroup per token expands that token's row of the interleaved Q5_K step layout into the single-precision hidden state, one thread an element, in ggml's arithmetic order. The hidden width is the step count the host passes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj embed_gather_q5_gfx1201_v1.s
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
        s_mul_i32 s15, s12, 5632
        s_lshl_b32 s16, s12, 10
        s_mul_i32 s17, s13, s16
        v_lshlrev_b32 v3, 2, v0
        v_add_u32 v3, s17, v3
        // this thread's element: its sub-block j (v4), its lane in it (v7), and j / 4 (v5)
        v_lshrrev_b32 v4, 5, v0
        v_and_b32 v7, 31, v0
        v_lshrrev_b32 v5, 2, v4
        // its nibble's byte, 48 + 32 (j / 2) + l, and the nibble's shift, 4 (j % 2)
        v_lshrrev_b32 v6, 1, v4
        v_lshlrev_b32 v6, 5, v6
        v_add_u32 v6, v6, v7
        v_add_u32 v6, 48, v6
        v_and_b32 v8, 1, v4
        v_lshlrev_b32 v8, 2, v8
        // its high bit's byte, 16 + l; the bit is j
        v_add_u32 v9, 16, v7
        // the packed scale bytes it reads: 4 + j, 4 + j + 4 and 4 + j % 4
        v_add_u32 v10, 4, v4
        v_add_u32 v11, 8, v4
        v_and_b32 v12, 3, v4
        v_add_u32 v12, 4, v12
        s_wait_loadcnt 0x0
        // the token's row: its group of thirty-two, then its place in the group
        v_lshrrev_b32 v14, 5, v2
        s_wait_alu 0xfffe
        v_mul_lo_u32 v14, s15, v14
        v_and_b32 v15, 31, v2
        v_mul_u32_u24 v15, 176, v15
        v_add_u32 v14, v14, v15
        s_mov_b32 s18, 0
.Lstep:
        v_add_u32 v13, v14, v6
        global_load_ubyte v16, v13, s[6:7]
        v_add_u32 v13, v14, v9
        global_load_ubyte v17, v13, s[6:7]
        v_add_u32 v13, v14, v10
        global_load_ubyte v18, v13, s[6:7]
        v_add_u32 v13, v14, v11
        global_load_ubyte v19, v13, s[6:7]
        v_add_u32 v13, v14, v12
        global_load_ubyte v20, v13, s[6:7]
        global_load_u16 v21, v14, s[6:7]
        global_load_u16 v22, v14, s[6:7] offset:2
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the code: the nibble, and sixteen when bit j of the high byte is set
        v_lshrrev_b32 v16, v8, v16
        v_and_b32 v16, 15, v16
        v_lshrrev_b32 v17, v4, v17
        v_and_b32 v17, 1, v17
        v_lshl_or_b32 v16, v17, 4, v16
        // the scale and minimum of sub-block j below four: bytes j and j + 4, six bits each
        v_and_b32 v23, 63, v18
        v_and_b32 v24, 63, v19
        // and from four on: the low nibble of byte j + 4 with the top two bits of byte j - 4,
        // and the high nibble of byte j + 4 with the top two bits of byte j
        v_lshrrev_b32 v25, 6, v20
        v_lshlrev_b32 v25, 4, v25
        v_and_b32 v26, 15, v19
        v_or_b32 v25, v25, v26
        v_lshrrev_b32 v26, 4, v19
        v_lshrrev_b32 v27, 6, v18
        v_lshlrev_b32 v27, 4, v27
        v_or_b32 v26, v26, v27
        // one or the other: low + (j / 4) * (high - low), in wrapping integers
        v_sub_u32 v25, v25, v23
        v_mul_lo_u32 v25, v5, v25
        v_add_u32 v23, v23, v25
        v_sub_u32 v26, v26, v24
        v_mul_lo_u32 v26, v5, v26
        v_add_u32 v24, v24, v26
        v_cvt_f32_u32 v23, v23
        v_cvt_f32_u32 v24, v24
        v_cvt_f32_u32 v16, v16
        v_cvt_f32_f16 v21, v21
        v_cvt_f32_f16 v22, v22
        // (d * sc) * q - (dmin * m), each product rounded once
        v_mul_f32 v21, v21, v23
        v_mul_f32 v21, v21, v16
        v_mul_f32 v22, v22, v24
        v_sub_f32 v21, v21, v22
        global_store_dword v3, v21, s[4:5]
        v_add_u32 v14, 5632, v14
        v_add_u32 v3, 0x400, v3
        s_add_u32 s18, s18, 1
        s_cmp_lt_u32 s18, s12
        s_cbranch_scc1 .Lstep
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
