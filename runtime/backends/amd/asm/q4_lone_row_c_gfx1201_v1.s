// =============================================================================
// File: q4_lone_row_c_gfx1201_v1.s
// Description: gfx1201 Q4_K product of a lone decode row (plan role 23, ADR-0050 amendment of 2026-12-07) over token zero of the sixteen-token half tile the normalization writes: 2 waves a row, wave w its steps w, w + 2, ..., lane l the eight values 8l to 8l + 7 of each, each weight fma(d*sc, q, -dmin*m) and the lane's sum fma(w, x, acc) in f32 in ascending order, the lanes added by the xor tree 16, 8, 4, 2, 1 and the waves by the pairwise tree, 4 steps of a wave in flight.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_lone_row_c_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] output, s[6:7] weights, s[8:9] activation, s10 steps, s11 rows
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        // s12: add the product to what the output holds; s13: the plane's row-group shift
        s_load_dword s12, s[0:1], 0x30
        s_load_dword s13, s[0:1], 0x78
        s_wait_kmcnt 0x0
        // s15 the wave in its workgroup, s17 its row there, s18 its share of the row's steps
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s15, v1
        s_lshr_b32 s17, s15, 1
        s_and_b32 s18, s15, 1
        // the wave's row
        s_mul_i32 s14, ttmp9, 2
        s_add_u32 s14, s14, s17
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
        // s30: a step's stride in the plane, 144 << shift; the wave's first step is its share's
        s_lshl_b32 s30, 144, s13
        s_mul_i32 s16, s30, s18
        s_add_u32 s15, s15, s16
        s_add_u32 s24, s6, s15
        s_addc_u32 s25, s7, 0
        s_mul_i32 s16, s18, 8192
        s_add_u32 s28, s8, s16
        s_addc_u32 s29, s9, 0
        // s26, s31: the strides of the wave's steps in the plane and the activations
        s_lshl_b32 s26, s30, 1
        s_mov_b32 s31, 16384
        // s32 the wave's steps left to compute, s20 left to issue: (steps - share + W - 1) / W
        s_sub_u32 s32, s10, s18
        s_add_u32 s32, s32, 1
        s_lshr_b32 s32, s32, 1
        s_mov_b32 s20, s32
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
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lsum
        // the first steps' loads, all before any is computed
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Lstep0
        s_load_dwordx4 s[40:43], s[24:25], 0x0
        global_load_dwordx2 v[42:43], v2, s[24:25]
        global_load_dwordx4 v[44:47], v3, s[28:29]
        s_add_u32 s24, s24, s26
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, s31
        s_addc_u32 s29, s29, 0
        s_sub_u32 s20, s20, 1
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Lstep0
        s_load_dwordx4 s[44:47], s[24:25], 0x0
        global_load_dwordx2 v[48:49], v2, s[24:25]
        global_load_dwordx4 v[50:53], v3, s[28:29]
        s_add_u32 s24, s24, s26
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, s31
        s_addc_u32 s29, s29, 0
        s_sub_u32 s20, s20, 1
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Lstep0
        s_load_dwordx4 s[48:51], s[24:25], 0x0
        global_load_dwordx2 v[54:55], v2, s[24:25]
        global_load_dwordx4 v[56:59], v3, s[28:29]
        s_add_u32 s24, s24, s26
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, s31
        s_addc_u32 s29, s29, 0
        s_sub_u32 s20, s20, 1
.Lstep0:
        // this step's header and every header issued before it
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ltail0
        // the loads of the step 3 after this one, ahead of this step's arithmetic
        s_load_dwordx4 s[52:55], s[24:25], 0x0
        global_load_dwordx2 v[60:61], v2, s[24:25]
        global_load_dwordx4 v[62:65], v3, s[28:29]
        s_add_u32 s24, s24, s26
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, s31
        s_addc_u32 s29, s29, 0
        s_sub_u32 s20, s20, 1
        s_wait_loadcnt 0x6
        s_branch .Lcompute0
.Ltail0:
        // past the last issue: the steps behind this one still in flight are s32 - 1
        s_sub_u32 s33, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s33, 0
        s_cbranch_scc1 .Lwait0x0
        s_cmp_eq_u32 s33, 1
        s_cbranch_scc1 .Lwait0x1
        s_cmp_eq_u32 s33, 2
        s_cbranch_scc1 .Lwait0x2
.Lwait0x0:
        s_wait_loadcnt 0x0
        s_branch .Lcompute0
.Lwait0x1:
        s_wait_loadcnt 0x2
        s_branch .Lcompute0
.Lwait0x2:
        s_wait_loadcnt 0x4
        s_branch .Lcompute0
.Lcompute0:
        // the sub-block's scale: bits 8j..8j+5 of bytes 0-3, or for j >= 4 the low nibble of byte j + 4 under the top bits of byte j - 4
        v_bfe_u32 v20, s41, v5, 6
        v_bfe_u32 v21, s43, v5, 4
        v_bfe_u32 v22, s41, v7, 2
        v_lshl_or_b32 v21, v22, 4, v21
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // its minimum: bytes 4-7, or the high nibble of byte j + 4 under the top bits of byte j
        v_bfe_u32 v23, s42, v5, 6
        v_bfe_u32 v24, s43, v6, 4
        v_bfe_u32 v25, s42, v7, 2
        v_lshl_or_b32 v24, v25, 4, v24
        v_cndmask_b32 v23, v23, v24, vcc_lo
        v_cvt_f32_u32 v20, v20
        v_cvt_f32_u32 v23, v23
        // d and dmin, then d*sc and dmin*m, both exact
        v_cvt_f32_f16 v26, s40
        s_lshr_b32 s33, s40, 16
        s_wait_alu 0xfffe
        v_cvt_f32_f16 v27, s33
        v_mul_f32 v20, v26, v20
        v_mul_f32 v23, v27, v23
        // the eight codes: the lane's nibble of each byte
        v_lshrrev_b32 v28, v4, v42
        v_lshrrev_b32 v29, v4, v43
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
        v_fma_mix_f32 v41, v38, v44, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v31, -v23
        v_fma_mix_f32 v41, v38, v45, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v32, -v23
        v_fma_mix_f32 v41, v38, v44, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v33, -v23
        v_fma_mix_f32 v41, v38, v45, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v34, -v23
        v_fma_mix_f32 v41, v38, v46, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v35, -v23
        v_fma_mix_f32 v41, v38, v47, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v36, -v23
        v_fma_mix_f32 v41, v38, v46, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v37, -v23
        v_fma_mix_f32 v41, v38, v47, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_sub_u32 s32, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lsum
.Lstep1:
        // this step's header and every header issued before it
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ltail1
        // the loads of the step 3 after this one, ahead of this step's arithmetic
        s_load_dwordx4 s[40:43], s[24:25], 0x0
        global_load_dwordx2 v[42:43], v2, s[24:25]
        global_load_dwordx4 v[44:47], v3, s[28:29]
        s_add_u32 s24, s24, s26
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, s31
        s_addc_u32 s29, s29, 0
        s_sub_u32 s20, s20, 1
        s_wait_loadcnt 0x6
        s_branch .Lcompute1
.Ltail1:
        // past the last issue: the steps behind this one still in flight are s32 - 1
        s_sub_u32 s33, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s33, 0
        s_cbranch_scc1 .Lwait1x0
        s_cmp_eq_u32 s33, 1
        s_cbranch_scc1 .Lwait1x1
        s_cmp_eq_u32 s33, 2
        s_cbranch_scc1 .Lwait1x2
.Lwait1x0:
        s_wait_loadcnt 0x0
        s_branch .Lcompute1
.Lwait1x1:
        s_wait_loadcnt 0x2
        s_branch .Lcompute1
.Lwait1x2:
        s_wait_loadcnt 0x4
        s_branch .Lcompute1
.Lcompute1:
        // the sub-block's scale: bits 8j..8j+5 of bytes 0-3, or for j >= 4 the low nibble of byte j + 4 under the top bits of byte j - 4
        v_bfe_u32 v20, s45, v5, 6
        v_bfe_u32 v21, s47, v5, 4
        v_bfe_u32 v22, s45, v7, 2
        v_lshl_or_b32 v21, v22, 4, v21
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // its minimum: bytes 4-7, or the high nibble of byte j + 4 under the top bits of byte j
        v_bfe_u32 v23, s46, v5, 6
        v_bfe_u32 v24, s47, v6, 4
        v_bfe_u32 v25, s46, v7, 2
        v_lshl_or_b32 v24, v25, 4, v24
        v_cndmask_b32 v23, v23, v24, vcc_lo
        v_cvt_f32_u32 v20, v20
        v_cvt_f32_u32 v23, v23
        // d and dmin, then d*sc and dmin*m, both exact
        v_cvt_f32_f16 v26, s44
        s_lshr_b32 s33, s44, 16
        s_wait_alu 0xfffe
        v_cvt_f32_f16 v27, s33
        v_mul_f32 v20, v26, v20
        v_mul_f32 v23, v27, v23
        // the eight codes: the lane's nibble of each byte
        v_lshrrev_b32 v28, v4, v48
        v_lshrrev_b32 v29, v4, v49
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
        v_fma_mix_f32 v41, v38, v50, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v31, -v23
        v_fma_mix_f32 v41, v38, v51, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v32, -v23
        v_fma_mix_f32 v41, v38, v50, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v33, -v23
        v_fma_mix_f32 v41, v38, v51, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v34, -v23
        v_fma_mix_f32 v41, v38, v52, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v35, -v23
        v_fma_mix_f32 v41, v38, v53, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v36, -v23
        v_fma_mix_f32 v41, v38, v52, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v37, -v23
        v_fma_mix_f32 v41, v38, v53, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_sub_u32 s32, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lsum
.Lstep2:
        // this step's header and every header issued before it
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ltail2
        // the loads of the step 3 after this one, ahead of this step's arithmetic
        s_load_dwordx4 s[44:47], s[24:25], 0x0
        global_load_dwordx2 v[48:49], v2, s[24:25]
        global_load_dwordx4 v[50:53], v3, s[28:29]
        s_add_u32 s24, s24, s26
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, s31
        s_addc_u32 s29, s29, 0
        s_sub_u32 s20, s20, 1
        s_wait_loadcnt 0x6
        s_branch .Lcompute2
.Ltail2:
        // past the last issue: the steps behind this one still in flight are s32 - 1
        s_sub_u32 s33, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s33, 0
        s_cbranch_scc1 .Lwait2x0
        s_cmp_eq_u32 s33, 1
        s_cbranch_scc1 .Lwait2x1
        s_cmp_eq_u32 s33, 2
        s_cbranch_scc1 .Lwait2x2
.Lwait2x0:
        s_wait_loadcnt 0x0
        s_branch .Lcompute2
.Lwait2x1:
        s_wait_loadcnt 0x2
        s_branch .Lcompute2
.Lwait2x2:
        s_wait_loadcnt 0x4
        s_branch .Lcompute2
.Lcompute2:
        // the sub-block's scale: bits 8j..8j+5 of bytes 0-3, or for j >= 4 the low nibble of byte j + 4 under the top bits of byte j - 4
        v_bfe_u32 v20, s49, v5, 6
        v_bfe_u32 v21, s51, v5, 4
        v_bfe_u32 v22, s49, v7, 2
        v_lshl_or_b32 v21, v22, 4, v21
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // its minimum: bytes 4-7, or the high nibble of byte j + 4 under the top bits of byte j
        v_bfe_u32 v23, s50, v5, 6
        v_bfe_u32 v24, s51, v6, 4
        v_bfe_u32 v25, s50, v7, 2
        v_lshl_or_b32 v24, v25, 4, v24
        v_cndmask_b32 v23, v23, v24, vcc_lo
        v_cvt_f32_u32 v20, v20
        v_cvt_f32_u32 v23, v23
        // d and dmin, then d*sc and dmin*m, both exact
        v_cvt_f32_f16 v26, s48
        s_lshr_b32 s33, s48, 16
        s_wait_alu 0xfffe
        v_cvt_f32_f16 v27, s33
        v_mul_f32 v20, v26, v20
        v_mul_f32 v23, v27, v23
        // the eight codes: the lane's nibble of each byte
        v_lshrrev_b32 v28, v4, v54
        v_lshrrev_b32 v29, v4, v55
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
        v_fma_mix_f32 v41, v38, v56, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v31, -v23
        v_fma_mix_f32 v41, v38, v57, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v32, -v23
        v_fma_mix_f32 v41, v38, v56, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v33, -v23
        v_fma_mix_f32 v41, v38, v57, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v34, -v23
        v_fma_mix_f32 v41, v38, v58, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v35, -v23
        v_fma_mix_f32 v41, v38, v59, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v36, -v23
        v_fma_mix_f32 v41, v38, v58, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v37, -v23
        v_fma_mix_f32 v41, v38, v59, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_sub_u32 s32, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lsum
.Lstep3:
        // this step's header and every header issued before it
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s20, 0
        s_cbranch_scc1 .Ltail3
        // the loads of the step 3 after this one, ahead of this step's arithmetic
        s_load_dwordx4 s[48:51], s[24:25], 0x0
        global_load_dwordx2 v[54:55], v2, s[24:25]
        global_load_dwordx4 v[56:59], v3, s[28:29]
        s_add_u32 s24, s24, s26
        s_addc_u32 s25, s25, 0
        s_add_u32 s28, s28, s31
        s_addc_u32 s29, s29, 0
        s_sub_u32 s20, s20, 1
        s_wait_loadcnt 0x6
        s_branch .Lcompute3
.Ltail3:
        // past the last issue: the steps behind this one still in flight are s32 - 1
        s_sub_u32 s33, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s33, 0
        s_cbranch_scc1 .Lwait3x0
        s_cmp_eq_u32 s33, 1
        s_cbranch_scc1 .Lwait3x1
        s_cmp_eq_u32 s33, 2
        s_cbranch_scc1 .Lwait3x2
.Lwait3x0:
        s_wait_loadcnt 0x0
        s_branch .Lcompute3
.Lwait3x1:
        s_wait_loadcnt 0x2
        s_branch .Lcompute3
.Lwait3x2:
        s_wait_loadcnt 0x4
        s_branch .Lcompute3
.Lcompute3:
        // the sub-block's scale: bits 8j..8j+5 of bytes 0-3, or for j >= 4 the low nibble of byte j + 4 under the top bits of byte j - 4
        v_bfe_u32 v20, s53, v5, 6
        v_bfe_u32 v21, s55, v5, 4
        v_bfe_u32 v22, s53, v7, 2
        v_lshl_or_b32 v21, v22, 4, v21
        v_cndmask_b32 v20, v20, v21, vcc_lo
        // its minimum: bytes 4-7, or the high nibble of byte j + 4 under the top bits of byte j
        v_bfe_u32 v23, s54, v5, 6
        v_bfe_u32 v24, s55, v6, 4
        v_bfe_u32 v25, s54, v7, 2
        v_lshl_or_b32 v24, v25, 4, v24
        v_cndmask_b32 v23, v23, v24, vcc_lo
        v_cvt_f32_u32 v20, v20
        v_cvt_f32_u32 v23, v23
        // d and dmin, then d*sc and dmin*m, both exact
        v_cvt_f32_f16 v26, s52
        s_lshr_b32 s33, s52, 16
        s_wait_alu 0xfffe
        v_cvt_f32_f16 v27, s33
        v_mul_f32 v20, v26, v20
        v_mul_f32 v23, v27, v23
        // the eight codes: the lane's nibble of each byte
        v_lshrrev_b32 v28, v4, v60
        v_lshrrev_b32 v29, v4, v61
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
        v_fma_mix_f32 v41, v38, v62, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v31, -v23
        v_fma_mix_f32 v41, v38, v63, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v32, -v23
        v_fma_mix_f32 v41, v38, v62, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v33, -v23
        v_fma_mix_f32 v41, v38, v63, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v34, -v23
        v_fma_mix_f32 v41, v38, v64, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v35, -v23
        v_fma_mix_f32 v41, v38, v65, v41 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v36, -v23
        v_fma_mix_f32 v41, v38, v64, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_f32 v38, v20, v37, -v23
        v_fma_mix_f32 v41, v38, v65, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_sub_u32 s32, s32, 1
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lsum
        s_branch .Lstep0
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
        s_nop 1
        s_mov_b32 exec_lo, 1
        // each wave's sum into the workgroup's memory at 4 (row * W + share)
        v_lshrrev_b32 v20, 5, v0
        v_lshlrev_b32 v20, 2, v20
        ds_store_b32 v20, v41
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the row's first wave adds the row's wave sums by the pairwise tree
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc0 .Lend
        s_lshl_b32 s16, s17, 3
        v_mov_b32 v20, s16
        ds_load_b32 v21, v20 offset:0
        ds_load_b32 v22, v20 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v21, v21, v22
        v_mov_b32 v41, v21
        // lane 0 writes the row, adding what the output holds where the product accumulates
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
