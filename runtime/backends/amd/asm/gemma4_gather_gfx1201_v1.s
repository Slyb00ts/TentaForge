// =============================================================================
// File: gemma4_gather_gfx1201_v1.s
// Description: Project-owned gfx1201 gather of Gemma 4's Q6_K tables (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a token's row, one lane an element of each 256-value step, value ((d * f32(sc)) * f32(q - 32)) * scale in binary32, every product rounded once; the CPU oracle's dequantize_q6k and the engine's scale bit for bit, denormals kept; a token past the table's rows reads nothing and writes a NaN row.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_gather_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] table, s[8:9] tokens, s10 scale, s11 steps, s20 the table's rows, s21 its group shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[20:21], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_lshl_b32 s12, ttmp9, 2
        s_load_dword s13, s[8:9], s12
        s_mul_i32 s14, s11, 210
        s_wait_kmcnt 0x0
        // s15: the token's row in the table; s16: the row's first value in the output, in bytes
        // (t >> g) * S * 210 << g, then (t mod 2^g) * 210; s23 the bytes between two of the row's steps
        s_lshr_b32 s15, s13, s21
        s_mul_i32 s15, s15, s14
        s_lshl_b32 s15, s15, s21
        s_lshl_b32 s22, 1, s21
        s_add_i32 s22, s22, -1
        s_and_b32 s22, s13, s22
        s_mul_i32 s22, s22, 210
        s_add_u32 s15, s15, s22
        s_lshl_b32 s23, 210, s21
        s_mul_i32 s16, ttmp9, s11
        s_lshl_b32 s16, s16, 10
        // v2 half, v3 lane, v4 quarter: the element's ql byte, qh byte and scale byte, the shifts
        v_lshrrev_b32 v2, 7, v0
        v_and_b32 v3, 31, v0
        v_bfe_u32 v4, v0, 5, 2
        // v5 = half*64 + lane + 32*(quarter & 1): the ql byte
        v_and_b32 v5, 1, v4
        v_lshlrev_b32 v5, 5, v5
        v_lshl_add_u32 v5, v2, 6, v5
        v_add_nc_u32 v5, v5, v3
        // v6 = 128 + half*32 + lane: the qh byte
        v_lshl_add_u32 v6, v2, 5, v3
        v_add_nc_u32 v6, 0x80, v6
        // v7 = 192 + half*8 + lane/16 + 2*quarter: the scale byte
        v_lshrrev_b32 v7, 4, v3
        v_lshl_add_u32 v7, v2, 3, v7
        v_lshl_add_u32 v7, v4, 1, v7
        v_add_nc_u32 v7, 0xc0, v7
        // v8: the nibble shift 4*(quarter >> 1); v9: the pair shift 2*quarter
        v_lshrrev_b32 v8, 1, v4
        v_lshlrev_b32 v8, 2, v8
        v_lshlrev_b32 v9, 1, v4
        // v10: the lane's output byte offset of the first step
        v_lshlrev_b32 v10, 2, v0
        v_add_nc_u32 v10, s16, v10
        s_mov_b32 s17, 0
        // a token past the table's rows: a NaN row, nothing read
        s_cmp_lt_u32 s13, s20
        s_cbranch_scc1 .Lg_step
        v_mov_b32 v19, 0x7fc00000
.Lg_nan:
        global_store_dword v10, v19, s[4:5]
        v_add_nc_u32 v10, 0x400, v10
        s_wait_alu 0xfffe
        s_add_u32 s17, s17, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s17, s11
        s_cbranch_scc1 .Lg_nan
        s_endpgm
.Lg_step:
        s_wait_alu 0xfffe
        s_mul_i32 s18, s17, s23
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s15
        s_wait_alu 0xfffe
        v_add_nc_u32 v11, s18, v5
        v_add_nc_u32 v12, s18, v6
        v_add_nc_u32 v13, s18, v7
        v_mov_b32 v14, s18
        global_load_u8 v15, v11, s[6:7]
        global_load_u8 v16, v12, s[6:7]
        global_load_i8 v17, v13, s[6:7]
        global_load_u16 v18, v14, s[6:7] offset:208
        s_wait_loadcnt 0x0
        // q = ((ql >> nibble) & 15) | (((qh >> pair) & 3) << 4), less 32
        v_lshrrev_b32 v15, v8, v15
        v_and_b32 v15, 15, v15
        v_lshrrev_b32 v16, v9, v16
        v_and_b32 v16, 3, v16
        v_lshl_or_b32 v15, v16, 4, v15
        v_subrev_nc_u32 v15, 32, v15
        v_cvt_f32_i32 v15, v15
        v_cvt_f32_i32 v17, v17
        v_cvt_f32_f16 v18, v18
        // ((d * sc) * q) * scale
        v_mul_f32 v19, v18, v17
        v_mul_f32 v19, v19, v15
        v_mul_f32 v19, s10, v19
        global_store_dword v10, v19, s[4:5]
        v_add_nc_u32 v10, 0x400, v10
        s_add_u32 s17, s17, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s17, s11
        s_cbranch_scc1 .Lg_step
        s_endpgm
