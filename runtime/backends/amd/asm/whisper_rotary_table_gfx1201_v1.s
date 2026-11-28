// =============================================================================
// File: whisper_rotary_table_gfx1201_v1.s
// Description: gfx1201 vision-tower rotary by a per-row f32 cosine and sine table, in place on a half-precision tensor of padded 80-wide heads: the 36 rotate-half pairs of one row and one head a single-wave workgroup, in f32 and rounded to half once.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj whisper_rotary_table_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // s8 rows, s9 heads, s10 stride; s12 row, s13 head
        s_mov_b32 s28, ttmp9
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v2, s9
        v_rcp_iflag_f32 v2, v2
        s_nop 1
        v_mul_f32 v2, 0x3f7ffffc, v2
        v_cvt_f32_u32 v3, v4
        v_mul_f32 v2, v3, v2
        v_trunc_f32 v2, v2
        v_cvt_u32_f32 v2, v2
        v_mul_lo_u32 v3, s9, v2
        v_sub_u32 v3, v4, v3
        v_cmp_ge_u32 vcc_lo, v3, s9
        v_mov_b32 v4, s9
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v3, v3, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v2, v2, v4
        v_readfirstlane_b32 s12, v2
        v_readfirstlane_b32 s13, v3
        s_cmp_ge_u32 s12, s8
        s_cbranch_scc1 .Ldone
        // the head: (row stride + 80 head) halves; the table row: 288 bytes a row
        s_mul_i32 s14, s12, s10
        s_mul_i32 s15, s13, 80
        s_add_u32 s14, s14, s15
        s_lshl_b32 s14, s14, 1
        s_add_u32 s4, s4, s14
        s_addc_u32 s5, s5, 0
        s_mul_i32 s14, s12, 288
        s_add_u32 s6, s6, s14
        s_addc_u32 s7, s7, 0
        // lane l < 18 holds the pairs 2l and 2l + 1
        v_cmp_gt_u32 vcc_lo, 18, v0
        s_and_saveexec_b32 s16, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v1, 2, v0
        v_lshlrev_b32 v5, 3, v0
        global_load_dword v6, v1, s[4:5]
        global_load_dword v7, v1, s[4:5] offset:72
        global_load_dwordx2 v[8:9], v5, s[6:7]
        global_load_dwordx2 v[10:11], v5, s[6:7] offset:144
        s_wait_loadcnt 0x0
        // v12, v13 the first half's pair, v14, v15 the second's
        v_cvt_f32_f16_e32 v12, v6
        v_lshrrev_b32 v6, 16, v6
        v_cvt_f32_f16_e32 v13, v6
        v_cvt_f32_f16_e32 v14, v7
        v_lshrrev_b32 v7, 16, v7
        v_cvt_f32_f16_e32 v15, v7
        v_mul_f32 v16, v14, v10
        v_fma_f32 v16, v12, v8, -v16
        v_mul_f32 v18, v12, v10
        v_fma_f32 v18, v14, v8, v18
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v18, v18
        v_mul_f32 v17, v15, v11
        v_fma_f32 v17, v13, v9, -v17
        v_mul_f32 v19, v13, v11
        v_fma_f32 v19, v15, v9, v19
        v_cvt_f16_f32 v17, v17
        v_cvt_f16_f32 v19, v19
        v_pack_b32_f16 v6, v16, v17
        v_pack_b32_f16 v7, v18, v19
        global_store_dword v1, v6, s[4:5]
        global_store_dword v1, v7, s[4:5] offset:72
.Ldone:
        s_endpgm
