// =============================================================================
// File: half_fp8_gfx1201_v1.s
// Description: Prototype gfx1201 E4M3 quantization of the W4A8 gated activation (TF-P02-095 S17, lossy, default off): the wide half-precision tile and the tokens' maxima the gated product wrote become the fragment-tiled E4M3 tile under max|x|/448 a token, one thread a lane's slot.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj half_fp8_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the workgroup's first tile, its row of sixteen tokens and its feature tile
        s_lshl_b32 s14, ttmp9, 3
        s_lshr_b32 s13, s12, 4
        v_mov_b32 v7, s14
        v_cvt_f32_u32 v5, s13
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s13, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s13
        v_mov_b32 v7, s13
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s15, v5
        v_readfirstlane_b32 s16, v6
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        s_lshl_b32 s17, s15, 4
        v_add_u32 v2, s17, v2
        v_lshlrev_b32 v3, 2, v2
        s_lshl_b32 s18, ttmp9, 8
        v_add_u32 v4, s18, v0
        v_lshlrev_b32 v5, 4, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        global_load_dword v6, v3, s[6:7]
        s_wait_loadcnt 0x0
        v_maximum_f32 v6, 0x0da24260, v6
        v_mul_f32 v6, 0x3b124925, v6
        v_rcp_f32 v7, v6
        // the feature tile zero's first sixteen lanes write their tokens' scales
        s_cmp_eq_u32 s16, 0
        s_cbranch_scc0 .Lscaled
        v_cmp_gt_u32_e32 vcc_lo, 16, v0
        s_and_saveexec_b32 s19, vcc_lo
        global_store_dword v3, v6, s[10:11]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s19
.Lscaled:
        s_mov_b32 s20, 0x43e00000
        s_mov_b32 s21, 0xc3e00000
        v_cvt_f32_f16 v12, v8
        v_lshrrev_b32 v13, 16, v8
        v_cvt_f32_f16 v13, v13
        v_cvt_f32_f16 v14, v9
        v_lshrrev_b32 v15, 16, v9
        v_cvt_f32_f16 v15, v15
        v_cvt_f32_f16 v16, v10
        v_lshrrev_b32 v17, 16, v10
        v_cvt_f32_f16 v17, v17
        v_cvt_f32_f16 v18, v11
        v_lshrrev_b32 v19, 16, v11
        v_cvt_f32_f16 v19, v19
        v_mul_f32 v12, v7, v12
        v_maximum_f32 v12, s21, v12
        v_minimum_f32 v12, s20, v12
        v_mul_f32 v13, v7, v13
        v_maximum_f32 v13, s21, v13
        v_minimum_f32 v13, s20, v13
        v_mul_f32 v14, v7, v14
        v_maximum_f32 v14, s21, v14
        v_minimum_f32 v14, s20, v14
        v_mul_f32 v15, v7, v15
        v_maximum_f32 v15, s21, v15
        v_minimum_f32 v15, s20, v15
        v_mul_f32 v16, v7, v16
        v_maximum_f32 v16, s21, v16
        v_minimum_f32 v16, s20, v16
        v_mul_f32 v17, v7, v17
        v_maximum_f32 v17, s21, v17
        v_minimum_f32 v17, s20, v17
        v_mul_f32 v18, v7, v18
        v_maximum_f32 v18, s21, v18
        v_minimum_f32 v18, s20, v18
        v_mul_f32 v19, v7, v19
        v_maximum_f32 v19, s21, v19
        v_minimum_f32 v19, s20, v19
        v_cvt_pk_fp8_f32 v20, v12, v13
        v_cvt_pk_fp8_f32 v20, v14, v15 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v21, v16, v17
        v_cvt_pk_fp8_f32 v21, v18, v19 op_sel:[0,0,1]
        v_lshlrev_b32 v5, 3, v4
        global_store_dwordx2 v5, v[20:21], s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
