// =============================================================================
// File: mlx_affine_gather_gfx1201_v1.s
// Description: gfx1201 embedding gather over an MLX affine resident table (ADR-0016 amendment of 2026-10-07): one workgroup a token, one thread a column of each 128-column step, each value fma(s, q, b) in single precision. The bits a code and the group are arguments.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mlx_affine_gather_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] hidden state out, s[6:7] table, s[8:9] token ids, s10 steps a row,
        // s11 bits a code, s12 the group's shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        // this workgroup's token
        s_mov_b32 s13, ttmp9
        s_lshl_b32 s14, s13, 2
        v_mov_b32 v1, s14
        global_load_dword v2, v1, s[8:9]
        // the step: a header of 32 >> group-shift bytes, then 16 * bits of codes
        s_lshr_b32 s15, 32, s12
        s_lshl_b32 s16, s11, 4
        s_wait_alu 0xfffe
        s_add_u32 s16, s15, s16
        s_lshl_b32 s17, s16, 5
        s_mul_i32 s24, s10, s17
        // where the token's row of the hidden state begins: steps * 128 * 4 bytes in
        s_lshl_b32 s19, s10, 9
        s_mul_i32 s19, s13, s19
        v_lshlrev_b32 v3, 2, v0
        v_add_u32 v3, s19, v3
        // this thread's column: chunk c = column / 8, stored at (c mod 2) * 8 + c / 2 runs
        // of `bits` bytes into the codes, and code column mod 8 inside its run
        v_lshrrev_b32 v4, 3, v0
        v_and_b32 v5, 1, v4
        v_lshrrev_b32 v6, 1, v4
        v_and_b32 v7, 7, v0
        v_lshlrev_b32 v8, 3, v5
        v_add_u32 v8, v8, v6
        v_lshlrev_b32 v8, 3, v8
        v_add_u32 v8, v8, v7
        v_mul_lo_u32 v8, s11, v8
        s_lshl_b32 s20, s15, 3
        v_add_u32 v8, s20, v8
        // the word that holds the code's first bit, and the next one only when the code
        // crosses into it, so nothing past the code's own bytes is read
        v_lshrrev_b32 v9, 5, v8
        v_lshlrev_b32 v9, 2, v9
        v_and_b32 v10, 31, v8
        v_add_u32 v11, s11, v10
        v_cmp_lt_u32 vcc_lo, 32, v11
        v_mov_b32 v12, 4
        v_cndmask_b32 v12, 0, v12, vcc_lo
        v_add_u32 v12, v9, v12
        s_lshl_b32 s21, 1, s11
        s_wait_alu 0xfffe
        s_add_i32 s21, s21, -1
        // the column's pair: 8 * (column >> (5 + group-shift)) into the step
        s_add_u32 s22, s12, 5
        v_lshrrev_b32 v13, s22, v0
        v_lshlrev_b32 v13, 3, v13
        s_wait_loadcnt 0x0
        // the token's row: its group of thirty-two, then its place in the group
        v_lshrrev_b32 v14, 5, v2
        v_mul_lo_u32 v14, s24, v14
        v_and_b32 v15, 31, v2
        v_mul_lo_u32 v15, s16, v15
        v_add_u32 v14, v14, v15
        v_add_u32 v16, v14, v9
        v_add_u32 v17, v14, v12
        v_add_u32 v18, v14, v13
        s_mov_b32 s23, 0
.Lstep:
        global_load_dword v19, v16, s[6:7]
        global_load_dword v20, v17, s[6:7]
        global_load_dwordx2 v[21:22], v18, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_alignbit_b32 v23, v20, v19, v10
        s_wait_alu 0xfffe
        v_and_b32 v23, s21, v23
        v_cvt_f32_u32 v23, v23
        // s * q + b with one rounding, which is the reference's value
        v_fma_f32 v23, v21, v23, v22
        global_store_dword v3, v23, s[4:5]
        v_add_u32 v16, s17, v16
        v_add_u32 v17, s17, v17
        v_add_u32 v18, s17, v18
        v_add_u32 v3, 0x200, v3
        s_add_u32 s23, s23, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s23, s10
        s_cbranch_scc1 .Lstep
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
