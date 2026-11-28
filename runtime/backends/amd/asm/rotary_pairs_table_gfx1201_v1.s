// =============================================================================
// File: rotary_pairs_table_gfx1201_v1.s
// Description: Project-owned gfx1201 rotary over adjacent pairs of a head, element 2i with 2i + 1 as llama.cpp's Llama form pairs them, at a per-pair rate in turns a position read from a table the host computes once as a high and a low single-precision part. The turn is position times the rate with the product's rounding error kept by a fused multiply-add and the whole turns dropped before the error is added, so the angle stays exact to a few units of 2^-24 turns at any position. One workgroup per head row; the position comes from the row and the head count.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rotary_pairs_table_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[60:63], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s16, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s16, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s4, s4, s64
        s_addc_u32 s5, s5, s65
        s_add_u32 s9, s9, s66
.Lunfolded:
        s_lshr_b32 s17, s7, 1
        v_cmp_lt_u32 vcc_lo, v0, s17
        s_and_saveexec_b32 s18, vcc_lo
        s_cbranch_execz .Ldone
        // the row's own position, which is the token this head belongs to
        v_mov_b32 v20, s16
        v_cvt_f32_u32 v3, s8
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v21, v20
        v_mul_f32 v3, v21, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v21, s8, v3
        v_sub_u32 v21, v20, v21
        v_cmp_ge_u32 vcc_lo, v21, s8
        v_mov_b32 v20, s8
        v_cndmask_b32 v20, 0, v20, vcc_lo
        v_sub_u32 v21, v21, v20
        v_mov_b32 v20, 1
        v_cndmask_b32 v20, 0, v20, vcc_lo
        v_add_u32 v3, v3, v20
        v_add_u32 v3, s9, v3
        v_cvt_f32_u32 v4, v3
        // this pair's rate in turns a position, high and low parts, from the table
        v_lshlrev_b32 v5, 3, v0
        global_load_dwordx2 v[6:7], v5, s[14:15]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **The turn, compensated** (TF-P02-079 Nemotron review L-3): t = p·hi rounded, its exact
        // error e by a fused multiply-add, the whole turns of t dropped (exact), then e and p·lo
        // added to the fraction: the angle no longer loses the bits a large p·hi spends on whole turns
        v_mul_f32 v8, v4, v6
        v_fma_f32 v20, v4, v6, -v8
        v_fract_f32 v9, v8
        v_add_f32 v9, v9, v20
        v_fma_f32 v9, v4, v7, v9
        // the hardware's sine and cosine take turns, not radians
        v_fract_f32 v9, v9
        v_sin_f32 v10, v9
        v_cos_f32 v11, v9
        s_nop 1
        // the pair: elements 2i and 2i + 1 of this head row
        s_mul_i32 s19, s16, s6
        v_lshlrev_b32 v12, 1, v0
        v_add_u32 v12, s19, v12
        v_lshlrev_b32 v12, 2, v12
        global_load_dwordx2 v[14:15], v12, s[4:5]
        s_wait_loadcnt 0x0
        v_mul_f32 v16, v14, v11
        v_mul_f32 v17, v15, v10
        v_sub_f32 v16, v16, v17
        v_mul_f32 v18, v14, v10
        v_mul_f32 v19, v15, v11
        v_add_f32 v17, v18, v19
        global_store_dwordx2 v12, v[16:17], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s18
        s_endpgm
