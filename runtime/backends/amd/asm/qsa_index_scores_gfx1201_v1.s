// =============================================================================
// File: qsa_index_scores_gfx1201_v1.s
// Description: Project-owned gfx1201 QSA block scores of the qwen4exp family (ADR-0068): a workgroup a tile of up to sixteen rows of one seat and 256 blocks, a thread a block whose half-precision key it holds, each row's score the four index heads' fused multiply-add chains over the 128 widened elements from +0, each clamped at zero and added in head order from +0.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj qsa_index_scores_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] turned queries, s[6:7] index layer, s[8:9] the table row, s[10:11] scores, s12 first
        // position, s13 seated, s14 stride, s15 the layer's offset, s16 chunks, s17 the block shift
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx4 s[60:63], s[0:1], 0x40
        s_mov_b32 s19, 0
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s18, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s18, ttmp9, s62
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
        s_add_u32 s8, s8, s66
        s_addc_u32 s9, s9, s67
        s_add_u32 s12, s12, s64
        s_add_u32 s19, s19, s70
.Lunfolded:
        // s20 the tile, s21 the chunk
        v_mov_b32 v1, s18
        v_mov_b32 v2, s16
        v_mov_b32 v5, v1
        v_cvt_f32_u32 v3, v2
        v_rcp_iflag_f32 v3, v3
        s_nop 1
        v_mul_f32 v3, 0x3f7ffffc, v3
        v_cvt_f32_u32 v4, v5
        v_mul_f32 v3, v4, v3
        v_trunc_f32 v3, v3
        v_cvt_u32_f32 v3, v3
        v_mul_lo_u32 v4, v2, v3
        v_sub_u32 v4, v5, v4
        v_cmp_ge_u32 vcc_lo, v4, v2
        v_mov_b32 v5, v2
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_sub_u32 v4, v4, v5
        v_mov_b32 v5, 1
        v_cndmask_b32 v5, 0, v5, vcc_lo
        v_add_u32 v3, v3, v5
        v_readfirstlane_b32 s20, v3
        v_readfirstlane_b32 s21, v4
        // s22 the tile's first index in its seat, s23 its rows, s24 its first row of the dispatch
        s_mul_i32 s22, s20, 16
        s_sub_u32 s23, s13, s22
        s_min_u32 s23, s23, 16
        s_cmp_gt_u32 s13, 1
        s_cselect_b32 s22, s22, 0
        s_add_u32 s24, s19, s22
        // s25 the position of the tile's first row, s26 the blocks its last row sees
        s_add_u32 s25, s12, s22
        s_add_u32 s26, s25, s23
        s_lshr_b32 s26, s26, 2
        // v1 this thread's block; a chunk past the last row's blocks has nothing to score
        s_lshl_b32 s27, s21, 8
        s_cmp_ge_u32 s27, s26
        s_cbranch_scc1 .Ldone
        v_add_u32 v1, s27, v0
        // the tile's queries into local memory, eight quads a thread
        s_lshl_b32 s28, s24, 11
        s_lshl_b32 s29, s23, 9
        v_lshlrev_b32 v2, 2, v0
        v_add_u32 v3, 0, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        v_add_u32 v3, 1024, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        v_add_u32 v3, 2048, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        v_add_u32 v3, 3072, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        v_add_u32 v3, 4096, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        v_add_u32 v3, 5120, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        v_add_u32 v3, 6144, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        v_add_u32 v3, 7168, v2
        v_cmp_gt_u32 vcc_lo, s29, v3
        s_and_saveexec_b32 s30, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v5, s28, v4
        global_load_dwordx4 v[8:11], v5, s[4:5]
        s_wait_loadcnt 0x0
        ds_store_b128 v4, v[8:11]
        s_mov_b32 exec_lo, s30
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // this thread's key: 64 words of halves; a block past the last row's has none
        v_cmp_gt_u32 vcc_lo, s26, v1
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lscored
        v_lshrrev_b32 v3, 2, v1
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v4, v3, s[8:9]
        s_wait_loadcnt 0x0
        v_lshlrev_b32 v4, s17, v4
        v_and_b32 v5, 3, v1
        v_lshlrev_b32 v5, 8, v5
        v_add3_u32 v4, v4, v5, s15
        global_load_dwordx4 v[64:67], v4, s[6:7] offset:0
        global_load_dwordx4 v[68:71], v4, s[6:7] offset:16
        global_load_dwordx4 v[72:75], v4, s[6:7] offset:32
        global_load_dwordx4 v[76:79], v4, s[6:7] offset:48
        global_load_dwordx4 v[80:83], v4, s[6:7] offset:64
        global_load_dwordx4 v[84:87], v4, s[6:7] offset:80
        global_load_dwordx4 v[88:91], v4, s[6:7] offset:96
        global_load_dwordx4 v[92:95], v4, s[6:7] offset:112
        global_load_dwordx4 v[96:99], v4, s[6:7] offset:128
        global_load_dwordx4 v[100:103], v4, s[6:7] offset:144
        global_load_dwordx4 v[104:107], v4, s[6:7] offset:160
        global_load_dwordx4 v[108:111], v4, s[6:7] offset:176
        global_load_dwordx4 v[112:115], v4, s[6:7] offset:192
        global_load_dwordx4 v[116:119], v4, s[6:7] offset:208
        global_load_dwordx4 v[120:123], v4, s[6:7] offset:224
        global_load_dwordx4 v[124:127], v4, s[6:7] offset:240
        s_wait_loadcnt 0x0
        // s31 the tile's row, s32 its position's blocks, s33 the local memory of its queries
        s_mov_b32 s31, 0
.Ltilerow:
        s_add_u32 s32, s25, s31
        s_add_u32 s32, s32, 1
        s_lshr_b32 s32, s32, 2
        v_cmp_gt_u32 vcc_lo, s32, v1
        s_and_saveexec_b32 s34, vcc_lo
        s_cbranch_execz .Lnext
        s_lshl_b32 s33, s31, 11
        v_mov_b32 v6, s33
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        ds_load_b128 v[16:19], v6 offset:0
        ds_load_b128 v[20:23], v6 offset:512
        ds_load_b128 v[24:27], v6 offset:1024
        ds_load_b128 v[28:31], v6 offset:1536
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v64, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v64, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v65, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v65, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v64, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v64, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v65, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v65, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v64, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v64, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v65, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v65, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v64, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v64, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v65, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v65, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:16
        ds_load_b128 v[20:23], v6 offset:528
        ds_load_b128 v[24:27], v6 offset:1040
        ds_load_b128 v[28:31], v6 offset:1552
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v66, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v66, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v67, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v67, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v66, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v66, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v67, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v67, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v66, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v66, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v67, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v67, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v66, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v66, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v67, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v67, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:32
        ds_load_b128 v[20:23], v6 offset:544
        ds_load_b128 v[24:27], v6 offset:1056
        ds_load_b128 v[28:31], v6 offset:1568
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v68, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v68, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v69, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v69, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v68, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v68, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v69, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v69, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v68, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v68, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v69, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v69, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v68, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v68, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v69, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v69, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:48
        ds_load_b128 v[20:23], v6 offset:560
        ds_load_b128 v[24:27], v6 offset:1072
        ds_load_b128 v[28:31], v6 offset:1584
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v70, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v70, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v71, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v71, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v70, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v70, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v71, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v71, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v70, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v70, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v71, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v71, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v70, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v70, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v71, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v71, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:64
        ds_load_b128 v[20:23], v6 offset:576
        ds_load_b128 v[24:27], v6 offset:1088
        ds_load_b128 v[28:31], v6 offset:1600
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v72, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v72, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v73, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v73, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v72, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v72, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v73, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v73, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v72, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v72, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v73, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v73, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v72, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v72, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v73, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v73, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:80
        ds_load_b128 v[20:23], v6 offset:592
        ds_load_b128 v[24:27], v6 offset:1104
        ds_load_b128 v[28:31], v6 offset:1616
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v74, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v74, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v75, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v75, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v74, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v74, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v75, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v75, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v74, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v74, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v75, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v75, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v74, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v74, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v75, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v75, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:96
        ds_load_b128 v[20:23], v6 offset:608
        ds_load_b128 v[24:27], v6 offset:1120
        ds_load_b128 v[28:31], v6 offset:1632
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v76, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v76, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v77, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v77, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v76, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v76, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v77, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v77, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v76, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v76, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v77, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v77, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v76, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v76, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v77, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v77, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:112
        ds_load_b128 v[20:23], v6 offset:624
        ds_load_b128 v[24:27], v6 offset:1136
        ds_load_b128 v[28:31], v6 offset:1648
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v78, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v78, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v79, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v79, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v78, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v78, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v79, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v79, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v78, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v78, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v79, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v79, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v78, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v78, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v79, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v79, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:128
        ds_load_b128 v[20:23], v6 offset:640
        ds_load_b128 v[24:27], v6 offset:1152
        ds_load_b128 v[28:31], v6 offset:1664
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v80, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v80, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v81, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v81, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v80, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v80, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v81, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v81, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v80, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v80, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v81, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v81, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v80, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v80, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v81, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v81, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:144
        ds_load_b128 v[20:23], v6 offset:656
        ds_load_b128 v[24:27], v6 offset:1168
        ds_load_b128 v[28:31], v6 offset:1680
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v82, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v82, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v83, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v83, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v82, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v82, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v83, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v83, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v82, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v82, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v83, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v83, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v82, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v82, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v83, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v83, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:160
        ds_load_b128 v[20:23], v6 offset:672
        ds_load_b128 v[24:27], v6 offset:1184
        ds_load_b128 v[28:31], v6 offset:1696
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v84, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v84, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v85, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v85, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v84, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v84, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v85, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v85, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v84, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v84, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v85, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v85, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v84, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v84, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v85, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v85, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:176
        ds_load_b128 v[20:23], v6 offset:688
        ds_load_b128 v[24:27], v6 offset:1200
        ds_load_b128 v[28:31], v6 offset:1712
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v86, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v86, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v87, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v87, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v86, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v86, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v87, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v87, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v86, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v86, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v87, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v87, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v86, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v86, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v87, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v87, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:192
        ds_load_b128 v[20:23], v6 offset:704
        ds_load_b128 v[24:27], v6 offset:1216
        ds_load_b128 v[28:31], v6 offset:1728
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v88, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v88, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v89, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v89, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v88, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v88, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v89, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v89, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v88, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v88, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v89, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v89, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v88, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v88, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v89, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v89, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:208
        ds_load_b128 v[20:23], v6 offset:720
        ds_load_b128 v[24:27], v6 offset:1232
        ds_load_b128 v[28:31], v6 offset:1744
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v90, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v90, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v91, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v91, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v90, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v90, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v91, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v91, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v90, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v90, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v91, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v91, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v90, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v90, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v91, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v91, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:224
        ds_load_b128 v[20:23], v6 offset:736
        ds_load_b128 v[24:27], v6 offset:1248
        ds_load_b128 v[28:31], v6 offset:1760
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v92, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v92, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v93, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v93, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v92, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v92, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v93, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v93, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v92, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v92, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v93, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v93, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v92, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v92, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v93, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v93, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:240
        ds_load_b128 v[20:23], v6 offset:752
        ds_load_b128 v[24:27], v6 offset:1264
        ds_load_b128 v[28:31], v6 offset:1776
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v94, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v94, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v95, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v95, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v94, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v94, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v95, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v95, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v94, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v94, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v95, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v95, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v94, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v94, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v95, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v95, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:256
        ds_load_b128 v[20:23], v6 offset:768
        ds_load_b128 v[24:27], v6 offset:1280
        ds_load_b128 v[28:31], v6 offset:1792
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v96, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v96, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v97, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v97, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v96, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v96, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v97, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v97, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v96, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v96, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v97, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v97, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v96, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v96, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v97, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v97, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:272
        ds_load_b128 v[20:23], v6 offset:784
        ds_load_b128 v[24:27], v6 offset:1296
        ds_load_b128 v[28:31], v6 offset:1808
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v98, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v98, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v99, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v99, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v98, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v98, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v99, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v99, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v98, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v98, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v99, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v99, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v98, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v98, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v99, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v99, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:288
        ds_load_b128 v[20:23], v6 offset:800
        ds_load_b128 v[24:27], v6 offset:1312
        ds_load_b128 v[28:31], v6 offset:1824
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v100, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v100, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v101, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v101, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v100, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v100, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v101, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v101, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v100, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v100, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v101, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v101, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v100, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v100, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v101, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v101, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:304
        ds_load_b128 v[20:23], v6 offset:816
        ds_load_b128 v[24:27], v6 offset:1328
        ds_load_b128 v[28:31], v6 offset:1840
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v102, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v102, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v103, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v103, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v102, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v102, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v103, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v103, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v102, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v102, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v103, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v103, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v102, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v102, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v103, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v103, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:320
        ds_load_b128 v[20:23], v6 offset:832
        ds_load_b128 v[24:27], v6 offset:1344
        ds_load_b128 v[28:31], v6 offset:1856
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v104, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v104, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v105, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v105, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v104, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v104, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v105, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v105, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v104, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v104, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v105, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v105, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v104, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v104, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v105, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v105, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:336
        ds_load_b128 v[20:23], v6 offset:848
        ds_load_b128 v[24:27], v6 offset:1360
        ds_load_b128 v[28:31], v6 offset:1872
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v106, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v106, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v107, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v107, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v106, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v106, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v107, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v107, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v106, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v106, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v107, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v107, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v106, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v106, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v107, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v107, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:352
        ds_load_b128 v[20:23], v6 offset:864
        ds_load_b128 v[24:27], v6 offset:1376
        ds_load_b128 v[28:31], v6 offset:1888
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v108, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v108, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v109, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v109, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v108, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v108, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v109, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v109, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v108, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v108, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v109, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v109, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v108, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v108, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v109, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v109, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:368
        ds_load_b128 v[20:23], v6 offset:880
        ds_load_b128 v[24:27], v6 offset:1392
        ds_load_b128 v[28:31], v6 offset:1904
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v110, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v110, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v111, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v111, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v110, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v110, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v111, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v111, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v110, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v110, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v111, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v111, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v110, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v110, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v111, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v111, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:384
        ds_load_b128 v[20:23], v6 offset:896
        ds_load_b128 v[24:27], v6 offset:1408
        ds_load_b128 v[28:31], v6 offset:1920
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v112, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v112, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v113, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v113, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v112, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v112, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v113, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v113, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v112, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v112, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v113, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v113, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v112, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v112, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v113, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v113, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:400
        ds_load_b128 v[20:23], v6 offset:912
        ds_load_b128 v[24:27], v6 offset:1424
        ds_load_b128 v[28:31], v6 offset:1936
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v114, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v114, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v115, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v115, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v114, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v114, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v115, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v115, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v114, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v114, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v115, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v115, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v114, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v114, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v115, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v115, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:416
        ds_load_b128 v[20:23], v6 offset:928
        ds_load_b128 v[24:27], v6 offset:1440
        ds_load_b128 v[28:31], v6 offset:1952
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v116, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v116, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v117, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v117, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v116, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v116, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v117, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v117, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v116, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v116, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v117, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v117, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v116, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v116, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v117, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v117, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:432
        ds_load_b128 v[20:23], v6 offset:944
        ds_load_b128 v[24:27], v6 offset:1456
        ds_load_b128 v[28:31], v6 offset:1968
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v118, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v118, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v119, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v119, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v118, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v118, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v119, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v119, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v118, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v118, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v119, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v119, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v118, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v118, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v119, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v119, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:448
        ds_load_b128 v[20:23], v6 offset:960
        ds_load_b128 v[24:27], v6 offset:1472
        ds_load_b128 v[28:31], v6 offset:1984
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v120, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v120, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v121, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v121, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v120, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v120, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v121, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v121, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v120, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v120, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v121, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v121, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v120, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v120, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v121, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v121, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:464
        ds_load_b128 v[20:23], v6 offset:976
        ds_load_b128 v[24:27], v6 offset:1488
        ds_load_b128 v[28:31], v6 offset:2000
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v122, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v122, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v123, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v123, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v122, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v122, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v123, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v123, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v122, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v122, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v123, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v123, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v122, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v122, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v123, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v123, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:480
        ds_load_b128 v[20:23], v6 offset:992
        ds_load_b128 v[24:27], v6 offset:1504
        ds_load_b128 v[28:31], v6 offset:2016
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v124, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v124, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v125, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v125, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v124, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v124, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v125, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v125, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v124, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v124, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v125, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v125, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v124, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v124, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v125, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v125, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        ds_load_b128 v[16:19], v6 offset:496
        ds_load_b128 v[20:23], v6 offset:1008
        ds_load_b128 v[24:27], v6 offset:1520
        ds_load_b128 v[28:31], v6 offset:2032
        s_wait_dscnt 0x0
        v_fma_mix_f32 v12, v16, v126, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v17, v126, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v18, v127, v12 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v12, v19, v127, v12 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v20, v126, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v21, v126, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v22, v127, v13 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v13, v23, v127, v13 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v24, v126, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v25, v126, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v26, v127, v14 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v14, v27, v127, v14 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v28, v126, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v29, v126, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v30, v127, v15 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v15, v31, v127, v15 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_max_num_f32 v12, 0, v12
        v_max_num_f32 v13, 0, v13
        v_max_num_f32 v14, 0, v14
        v_max_num_f32 v15, 0, v15
        v_add_f32 v7, 0, v12
        v_add_f32 v7, v7, v13
        v_add_f32 v7, v7, v14
        v_add_f32 v7, v7, v15
        // scores[(first row + s31) * stride + block]
        s_add_u32 s35, s24, s31
        s_mul_i32 s35, s35, s14
        v_add_u32 v8, s35, v1
        v_lshlrev_b32 v8, 2, v8
        global_store_dword v8, v7, s[10:11]
.Lnext:
        s_mov_b32 exec_lo, s34
        s_add_u32 s31, s31, 1
        s_cmp_lt_u32 s31, s23
        s_cbranch_scc1 .Ltilerow
.Lscored:
        s_mov_b32 exec_lo, s30
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
