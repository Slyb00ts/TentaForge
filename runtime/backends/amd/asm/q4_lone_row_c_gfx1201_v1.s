// =============================================================================
// File: q4_lone_row_c_gfx1201_v1.s
// Description: gfx1201 Q4_K product of a lone decode row (plan role 23, ADR-0050 amendment of 2026-12-07) over token zero of the sixteen-token half tile the normalization writes: one wave32 a row, lane l the eight values 8l to 8l + 7 of every 256-value step, each weight fma(d*sc, q, -dmin*m) and the lane's sum fma(w, x, acc) in f32 in ascending order, the lanes added by the xor tree 16, 8, 4, 2, 1, the next step's loads issued before the current step is computed.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_lone_row_c_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] output, s[6:7] weights, s[8:9] activation, s10 steps, s11 rows
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        // s12: add the product to what the output holds; s13: the plane's row-group shift
        s_load_dword s12, s[0:1], 0x30
        s_load_dword s13, s[0:1], 0x78
        s_wait_kmcnt 0x0
        // the wave's row: two a workgroup
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s15, v1
        s_mul_i32 s14, ttmp9, 2
        s_add_u32 s14, s14, s15
        s_cmp_ge_u32 s14, s11
        s_cbranch_scc1 .Lend
        // the row's first step: (row >> shift) * steps * 144 << shift + (row & mask) * 144
        s_lshr_b32 s15, s14, s13
        s_mul_i32 s15, s15, 144
        s_mul_i32 s15, s15, s10
        s_lshl_b32 s15, s15, s13
        s_lshl_b32 s16, 1, s13
        s_add_i32 s16, s16, -1
        s_and_b32 s16, s14, s16
        s_mul_i32 s16, s16, 144
        s_add_u32 s15, s15, s16
        s_add_u32 s24, s6, s15
        s_addc_u32 s25, s7, 0
        // s30: a step's stride in the plane, 144 << shift
        s_lshl_b32 s30, 144, s13
        s_mov_b64 s[28:29], s[8:9]
        s_mov_b32 s32, s10
        // lane constants: v1 lane, v2 its code bytes past the header, v3 its activation bytes
        v_and_b32 v1, 31, v0
        // code bytes: 32 (s / 2) + 8 k with s = l / 4, k = l mod 4, past the 16-byte header
        v_lshrrev_b32 v2, 3, v1
        v_lshlrev_b32 v2, 5, v2
        v_and_b32 v20, 3, v1
        v_lshl_add_u32 v2, v20, 3, v2
        v_add_u32 v2, 16, v2
        v_mul_u32_u24 v3, 256, v1
        // v4: the nibble's shift, 4 for an odd sub-block
        v_lshrrev_b32 v4, 2, v1
        v_and_b32 v4, 1, v4
        v_lshlrev_b32 v4, 2, v4
        // v5, v6, v7: the scale's bit offset 8 (s mod 4) and that plus 4 and 6; vcc the sub-blocks 4 to 7
        v_lshrrev_b32 v5, 2, v1
        v_and_b32 v5, 3, v5
        v_lshlrev_b32 v5, 3, v5
        v_add_u32 v6, 4, v5
        v_add_u32 v7, 6, v5
        v_cmp_le_u32 vcc_lo, 16, v1
        v_mov_b32 v41, 0
        // step zero into set A: its header, codes and activations
        s_load_dwordx4 s[16:19], s[24:25], 0x0
        global_load_dwordx2 v[8:9], v2, s[24:25]
        global_load_dwordx4 v[10:13], v3, s[28:29]
        s_add_u32 s24, s24, s30
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, 8192
        s_addc_u32 s29, s29, 0
.LstepA:
        // this step's header landed while the step before computed
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s32, 1
        s_cbranch_scc1 .LlastA
        // the next step's loads, ahead of this step's arithmetic
        s_load_dwordx4 s[20:23], s[24:25], 0x0
        global_load_dwordx2 v[14:15], v2, s[24:25]
        global_load_dwordx4 v[16:19], v3, s[28:29]
        s_add_u32 s24, s24, s30
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, 8192
        s_addc_u32 s29, s29, 0
        s_wait_loadcnt 0x2
        s_branch .LcomputeA
.LlastA:
        s_wait_loadcnt 0x0
.LcomputeA:
        // the sub-block's scale: bits 8j..8j+5 of bytes 0-3, or for j >= 4 the low nibble of byte j + 4 under the top bits of byte j - 4
        v_bfe_u32 v20, s17, v5, 6
        v_bfe_u32 v21, s19, v5, 4
        v_bfe_u32 v22, s17, v7, 2
        v_lshl_or_b32 v21, v22, 4, v21
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // its minimum: bytes 4-7, or the high nibble of byte j + 4 under the top bits of byte j
        v_bfe_u32 v23, s18, v5, 6
        v_bfe_u32 v24, s19, v6, 4
        v_bfe_u32 v25, s18, v7, 2
        v_lshl_or_b32 v24, v25, 4, v24
        v_cndmask_b32 v23, v23, v24, vcc_lo
        v_cvt_f32_u32 v20, v20
        v_cvt_f32_u32 v23, v23
        // d and dmin, then d*sc and dmin*m, both exact
        v_cvt_f32_f16 v26, s16
        s_lshr_b32 s33, s16, 16
        v_cvt_f32_f16 v27, s33
        v_mul_f32 v20, v26, v20
        v_mul_f32 v23, v27, v23
        // the eight codes: the lane's nibble of each byte
        v_lshrrev_b32 v28, v4, v8
        v_lshrrev_b32 v29, v4, v9
        v_and_b32 v28, 0x0f0f0f0f, v28
        v_and_b32 v29, 0x0f0f0f0f, v29
        v_cvt_f32_ubyte0 v30, v28
        v_cvt_f32_ubyte1 v31, v28
        v_cvt_f32_ubyte2 v32, v28
        v_cvt_f32_ubyte3 v33, v28
        v_cvt_f32_ubyte0 v34, v29
        v_cvt_f32_ubyte1 v35, v29
        v_cvt_f32_ubyte2 v36, v29
        v_cvt_f32_ubyte3 v37, v29
        // value j's activation sits at lane position 0, 2, 1, 3, 4, 6, 5, 7
        v_fma_f32 v38, v20, v30, -v23
        v_fma_mix_f32 v41, v38, v10, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v31, -v23
        v_fma_mix_f32 v41, v38, v11, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v32, -v23
        v_fma_mix_f32 v41, v38, v10, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v33, -v23
        v_fma_mix_f32 v41, v38, v11, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v34, -v23
        v_fma_mix_f32 v41, v38, v12, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v35, -v23
        v_fma_mix_f32 v41, v38, v13, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v36, -v23
        v_fma_mix_f32 v41, v38, v12, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v37, -v23
        v_fma_mix_f32 v41, v38, v13, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_sub_u32 s32, s32, 1
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lsum
.LstepB:
        // this step's header landed while the step before computed
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s32, 1
        s_cbranch_scc1 .LlastB
        // the next step's loads, ahead of this step's arithmetic
        s_load_dwordx4 s[16:19], s[24:25], 0x0
        global_load_dwordx2 v[8:9], v2, s[24:25]
        global_load_dwordx4 v[10:13], v3, s[28:29]
        s_add_u32 s24, s24, s30
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, 8192
        s_addc_u32 s29, s29, 0
        s_wait_loadcnt 0x2
        s_branch .LcomputeB
.LlastB:
        s_wait_loadcnt 0x0
.LcomputeB:
        // the sub-block's scale: bits 8j..8j+5 of bytes 0-3, or for j >= 4 the low nibble of byte j + 4 under the top bits of byte j - 4
        v_bfe_u32 v20, s21, v5, 6
        v_bfe_u32 v21, s23, v5, 4
        v_bfe_u32 v22, s21, v7, 2
        v_lshl_or_b32 v21, v22, 4, v21
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // its minimum: bytes 4-7, or the high nibble of byte j + 4 under the top bits of byte j
        v_bfe_u32 v23, s22, v5, 6
        v_bfe_u32 v24, s23, v6, 4
        v_bfe_u32 v25, s22, v7, 2
        v_lshl_or_b32 v24, v25, 4, v24
        v_cndmask_b32 v23, v23, v24, vcc_lo
        v_cvt_f32_u32 v20, v20
        v_cvt_f32_u32 v23, v23
        // d and dmin, then d*sc and dmin*m, both exact
        v_cvt_f32_f16 v26, s20
        s_lshr_b32 s33, s20, 16
        v_cvt_f32_f16 v27, s33
        v_mul_f32 v20, v26, v20
        v_mul_f32 v23, v27, v23
        // the eight codes: the lane's nibble of each byte
        v_lshrrev_b32 v28, v4, v14
        v_lshrrev_b32 v29, v4, v15
        v_and_b32 v28, 0x0f0f0f0f, v28
        v_and_b32 v29, 0x0f0f0f0f, v29
        v_cvt_f32_ubyte0 v30, v28
        v_cvt_f32_ubyte1 v31, v28
        v_cvt_f32_ubyte2 v32, v28
        v_cvt_f32_ubyte3 v33, v28
        v_cvt_f32_ubyte0 v34, v29
        v_cvt_f32_ubyte1 v35, v29
        v_cvt_f32_ubyte2 v36, v29
        v_cvt_f32_ubyte3 v37, v29
        // value j's activation sits at lane position 0, 2, 1, 3, 4, 6, 5, 7
        v_fma_f32 v38, v20, v30, -v23
        v_fma_mix_f32 v41, v38, v16, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v31, -v23
        v_fma_mix_f32 v41, v38, v17, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v32, -v23
        v_fma_mix_f32 v41, v38, v16, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v33, -v23
        v_fma_mix_f32 v41, v38, v17, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v34, -v23
        v_fma_mix_f32 v41, v38, v18, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v35, -v23
        v_fma_mix_f32 v41, v38, v19, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v36, -v23
        v_fma_mix_f32 v41, v38, v18, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v37, -v23
        v_fma_mix_f32 v41, v38, v19, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_sub_u32 s32, s32, 1
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lsum
        s_branch .LstepA
.Lsum:
        // the lanes' sums by the xor tree 16, 8, 4, 2, 1
        s_mov_b32 s34, 0x76543210
        s_mov_b32 s35, 0xfedcba98
        v_permlanex16_b32 v20, v41, s34, s35
        v_add_f32 v41, v41, v20
        s_nop 1
        v_add_f32_dpp v41, v41, v41 row_xmask:8 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_add_f32_dpp v41, v41, v41 row_xmask:4 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_add_f32_dpp v41, v41, v41 row_xmask:2 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_add_f32_dpp v41, v41, v41 row_xmask:1 row_mask:0xf bank_mask:0xf
        // lane 0 writes the row, adding what the output holds where the product accumulates
        s_nop 1
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s15, s14, 2
        v_mov_b32 v20, s15
        s_cmp_eq_u32 s12, 0
        s_cbranch_scc1 .Lstore
        global_load_dword v21, v20, s[4:5]
        s_wait_loadcnt 0x0
        v_add_f32 v41, v21, v41
.Lstore:
        global_store_dword v20, v41, s[4:5]
.Lend:
        s_endpgm
