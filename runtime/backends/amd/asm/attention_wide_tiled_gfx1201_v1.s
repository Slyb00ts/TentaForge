// =============================================================================
// File: attention_wide_tiled_gfx1201_v1.s
// Description: Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys, where one workgroup answers a tile of consecutive prompt tokens of one head and the key and value cache is half precision. The cache is read once for the whole tile, each token of the tile is held to its own causal reach, and the rescale of the running softmax is deferred until a score arrives more than a fixed factor above the reference maximum.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_wide_tiled_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        // this seat's row of the block table, which every read below is placed by
        s_load_dwordx2 s[52:53], s[0:1], 0x40
        s_wait_kmcnt 0x0
        s_mov_b32 s26, ttmp9
        s_add_u32 s26, s17, s26
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s28, v2
        // this lane's eight elements of the head
        v_lshlrev_b32 v3, 3, v1
        // the tile of tokens this workgroup answers, and the head within it
        v_mov_b32 v4, s26
        v_cvt_f32_u32 v5, s13
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s13, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, s13
        v_mov_b32 v4, s13
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s21, v5
        v_readfirstlane_b32 s22, v6
        s_mul_i32 s23, s21, 4
        // the key head this query head shares
        v_mov_b32 v4, s22
        v_cvt_f32_u32 v5, s14
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s14, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, s14
        v_mov_b32 v4, s14
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s25, v5
        s_sub_u32 s24, s19, 1
        // Each token of the tile has its own reach and its own row. A tile that runs past the
        // end of the chunk is held to the last token there is, so nothing it reads or writes
        // leaves the buffers; the answer it computes there is simply not stored.
        s_add_u32 s49, s23, 0
        s_min_u32 s49, s49, s24
        s_add_u32 s40, s12, s49
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s22
        s_lshl_b32 s44, s50, 8
        s_add_u32 s49, s23, 1
        s_min_u32 s49, s49, s24
        s_add_u32 s41, s12, s49
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s22
        s_lshl_b32 s45, s50, 8
        s_add_u32 s49, s23, 2
        s_min_u32 s49, s49, s24
        s_add_u32 s42, s12, s49
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s22
        s_lshl_b32 s46, s50, 8
        s_add_u32 s49, s23, 3
        s_min_u32 s49, s49, s24
        s_add_u32 s43, s12, s49
        s_mul_i32 s50, s49, s13
        s_add_u32 s50, s50, s22
        s_lshl_b32 s47, s50, 8
        // the whole tile's reach, which is the last token's
        s_add_u32 s48, s43, 1
        // The query is staged where the accumulator will live, because the accumulator is not
        // yet anything and the query is single precision until it has been scaled.
        v_add_u32 v4, s44, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[40:43], v4, s[6:7]
        global_load_dwordx4 v[44:47], v4, s[6:7] offset:16
        v_add_u32 v4, s45, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[48:51], v4, s[6:7]
        global_load_dwordx4 v[52:55], v4, s[6:7] offset:16
        v_add_u32 v4, s46, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[56:59], v4, s[6:7]
        global_load_dwordx4 v[60:63], v4, s[6:7] offset:16
        v_add_u32 v4, s47, v3
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[64:67], v4, s[6:7]
        global_load_dwordx4 v[68:71], v4, s[6:7] offset:16
        // **The scale is folded into the query, and it carries `log2 e` with it.** The score
        // is then already in the units the hardware's exponential takes, so the loop pays
        // neither the scaling multiply nor the conversion — two instructions a token-position
        // pair, against thirty-two here, once. The query then narrows to the precision the
        // cache is held in, which is what lets the dot product take two elements at a time.
        s_wait_loadcnt 0x0
        v_mul_f32 v40, s16, v40
        v_mul_f32 v41, s16, v41
        v_mul_f32 v42, s16, v42
        v_mul_f32 v43, s16, v43
        v_mul_f32 v44, s16, v44
        v_mul_f32 v45, s16, v45
        v_mul_f32 v46, s16, v46
        v_mul_f32 v47, s16, v47
        v_cvt_f16_f32 v40, v40
        v_cvt_f16_f32 v41, v41
        v_cvt_f16_f32 v42, v42
        v_cvt_f16_f32 v43, v43
        v_cvt_f16_f32 v44, v44
        v_cvt_f16_f32 v45, v45
        v_cvt_f16_f32 v46, v46
        v_cvt_f16_f32 v47, v47
        v_pack_b32_f16 v8, v40, v41
        v_pack_b32_f16 v9, v42, v43
        v_pack_b32_f16 v10, v44, v45
        v_pack_b32_f16 v11, v46, v47
        v_mul_f32 v48, s16, v48
        v_mul_f32 v49, s16, v49
        v_mul_f32 v50, s16, v50
        v_mul_f32 v51, s16, v51
        v_mul_f32 v52, s16, v52
        v_mul_f32 v53, s16, v53
        v_mul_f32 v54, s16, v54
        v_mul_f32 v55, s16, v55
        v_cvt_f16_f32 v48, v48
        v_cvt_f16_f32 v49, v49
        v_cvt_f16_f32 v50, v50
        v_cvt_f16_f32 v51, v51
        v_cvt_f16_f32 v52, v52
        v_cvt_f16_f32 v53, v53
        v_cvt_f16_f32 v54, v54
        v_cvt_f16_f32 v55, v55
        v_pack_b32_f16 v12, v48, v49
        v_pack_b32_f16 v13, v50, v51
        v_pack_b32_f16 v14, v52, v53
        v_pack_b32_f16 v15, v54, v55
        v_mul_f32 v56, s16, v56
        v_mul_f32 v57, s16, v57
        v_mul_f32 v58, s16, v58
        v_mul_f32 v59, s16, v59
        v_mul_f32 v60, s16, v60
        v_mul_f32 v61, s16, v61
        v_mul_f32 v62, s16, v62
        v_mul_f32 v63, s16, v63
        v_cvt_f16_f32 v56, v56
        v_cvt_f16_f32 v57, v57
        v_cvt_f16_f32 v58, v58
        v_cvt_f16_f32 v59, v59
        v_cvt_f16_f32 v60, v60
        v_cvt_f16_f32 v61, v61
        v_cvt_f16_f32 v62, v62
        v_cvt_f16_f32 v63, v63
        v_pack_b32_f16 v16, v56, v57
        v_pack_b32_f16 v17, v58, v59
        v_pack_b32_f16 v18, v60, v61
        v_pack_b32_f16 v19, v62, v63
        v_mul_f32 v64, s16, v64
        v_mul_f32 v65, s16, v65
        v_mul_f32 v66, s16, v66
        v_mul_f32 v67, s16, v67
        v_mul_f32 v68, s16, v68
        v_mul_f32 v69, s16, v69
        v_mul_f32 v70, s16, v70
        v_mul_f32 v71, s16, v71
        v_cvt_f16_f32 v64, v64
        v_cvt_f16_f32 v65, v65
        v_cvt_f16_f32 v66, v66
        v_cvt_f16_f32 v67, v67
        v_cvt_f16_f32 v68, v68
        v_cvt_f16_f32 v69, v69
        v_cvt_f16_f32 v70, v70
        v_cvt_f16_f32 v71, v71
        v_pack_b32_f16 v20, v64, v65
        v_pack_b32_f16 v21, v66, v67
        v_pack_b32_f16 v22, v68, v69
        v_pack_b32_f16 v23, v70, v71
        // what this wave's address does not depend on: its key head and its lane's elements
        s_mul_i32 s26, s25, 256
        s_wait_alu 0xfffe
        v_add_u32 v5, s26, v3
        // a running maximum, a running total and an accumulator for each token of the tile
        v_mov_b32 v72, 0xff7fffff
        v_mov_b32 v76, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v73, 0xff7fffff
        v_mov_b32 v77, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v74, 0xff7fffff
        v_mov_b32 v78, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        v_mov_b32 v75, 0xff7fffff
        v_mov_b32 v79, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        s_mov_b32 s30, s28
        s_cmp_ge_u32 s30, s48
        s_cbranch_scc1 .Lmerge
.Lwide:
        s_wait_alu 0xfffe
        s_add_u32 s33, s30, 41
        s_cmp_gt_u32 s33, s48
        s_cbranch_scc1 .Lposition
        s_mov_b32 s54, s30
        s_lshr_b32 s55, s54, 4
        s_lshl_b32 s55, s55, 2
        s_load_dword s56, s[52:53], s55
        s_and_b32 s57, s54, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s56, s56, 4
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_wait_alu 0xfffe
        v_mov_b32 v6, s56
        v_mul_lo_u32 v6, s15, v6
        v_add_u32 v7, v5, v6
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[96:99], v7, s[8:9]
        global_load_dwordx4 v[100:103], v7, s[10:11]
        s_add_u32 s54, s30, 8
        s_lshr_b32 s55, s54, 4
        s_lshl_b32 s55, s55, 2
        s_load_dword s56, s[52:53], s55
        s_and_b32 s57, s54, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s56, s56, 4
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_wait_alu 0xfffe
        v_mov_b32 v6, s56
        v_mul_lo_u32 v6, s15, v6
        v_add_u32 v7, v5, v6
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[104:107], v7, s[8:9]
        global_load_dwordx4 v[108:111], v7, s[10:11]
        s_add_u32 s54, s30, 16
        s_lshr_b32 s55, s54, 4
        s_lshl_b32 s55, s55, 2
        s_load_dword s56, s[52:53], s55
        s_and_b32 s57, s54, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s56, s56, 4
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_wait_alu 0xfffe
        v_mov_b32 v6, s56
        v_mul_lo_u32 v6, s15, v6
        v_add_u32 v7, v5, v6
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[112:115], v7, s[8:9]
        global_load_dwordx4 v[116:119], v7, s[10:11]
        s_add_u32 s54, s30, 24
        s_lshr_b32 s55, s54, 4
        s_lshl_b32 s55, s55, 2
        s_load_dword s56, s[52:53], s55
        s_and_b32 s57, s54, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s56, s56, 4
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_wait_alu 0xfffe
        v_mov_b32 v6, s56
        v_mul_lo_u32 v6, s15, v6
        v_add_u32 v7, v5, v6
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[120:123], v7, s[8:9]
        global_load_dwordx4 v[124:127], v7, s[10:11]
        s_add_u32 s54, s30, 32
        s_lshr_b32 s55, s54, 4
        s_lshl_b32 s55, s55, 2
        s_load_dword s56, s[52:53], s55
        s_and_b32 s57, s54, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s56, s56, 4
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_wait_alu 0xfffe
        v_mov_b32 v6, s56
        v_mul_lo_u32 v6, s15, v6
        v_add_u32 v7, v5, v6
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[128:131], v7, s[8:9]
        global_load_dwordx4 v[132:135], v7, s[10:11]
        s_add_u32 s54, s30, 40
        s_lshr_b32 s55, s54, 4
        s_lshl_b32 s55, s55, 2
        s_load_dword s56, s[52:53], s55
        s_and_b32 s57, s54, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s56, s56, 4
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_wait_alu 0xfffe
        v_mov_b32 v6, s56
        v_mul_lo_u32 v6, s15, v6
        v_add_u32 v7, v5, v6
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[136:139], v7, s[8:9]
        global_load_dwordx4 v[140:143], v7, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 s34, s30
        v_dot2_f32_f16 v80, v8, v96, 0
        v_dot2_f32_f16 v80, v9, v97, v80
        v_dot2_f32_f16 v80, v10, v98, v80
        v_dot2_f32_f16 v80, v11, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_wait_alu 0xfffe
        s_cmp_le_u32 s34, s40
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_0_0
        v_sub_f32 v83, v72, v80
        v_exp_f32 v83, v83
        v_mov_b32 v72, v80
        s_nop 1
        v_mul_f32 v76, v76, v83
        v_mul_f32 v40, v40, v83
        v_mul_f32 v41, v41, v83
        v_mul_f32 v42, v42, v83
        v_mul_f32 v43, v43, v83
        v_mul_f32 v44, v44, v83
        v_mul_f32 v45, v45, v83
        v_mul_f32 v46, v46, v83
        v_mul_f32 v47, v47, v83
.Lheldturn_0_0:
        v_sub_f32 v84, v80, v72
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v76, v76, v84
        v_fma_mix_f32 v40, v84, v100, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v41, v84, v100, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v42, v84, v101, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v43, v84, v101, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v44, v84, v102, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v45, v84, v102, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v46, v84, v103, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v47, v84, v103, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v12, v96, 0
        v_dot2_f32_f16 v80, v13, v97, v80
        v_dot2_f32_f16 v80, v14, v98, v80
        v_dot2_f32_f16 v80, v15, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s41
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v73
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_0_1
        v_sub_f32 v83, v73, v80
        v_exp_f32 v83, v83
        v_mov_b32 v73, v80
        s_nop 1
        v_mul_f32 v77, v77, v83
        v_mul_f32 v48, v48, v83
        v_mul_f32 v49, v49, v83
        v_mul_f32 v50, v50, v83
        v_mul_f32 v51, v51, v83
        v_mul_f32 v52, v52, v83
        v_mul_f32 v53, v53, v83
        v_mul_f32 v54, v54, v83
        v_mul_f32 v55, v55, v83
.Lheldturn_0_1:
        v_sub_f32 v84, v80, v73
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v77, v77, v84
        v_fma_mix_f32 v48, v84, v100, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v49, v84, v100, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v50, v84, v101, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v51, v84, v101, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v52, v84, v102, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v53, v84, v102, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v54, v84, v103, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v55, v84, v103, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v16, v96, 0
        v_dot2_f32_f16 v80, v17, v97, v80
        v_dot2_f32_f16 v80, v18, v98, v80
        v_dot2_f32_f16 v80, v19, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s42
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v74
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_0_2
        v_sub_f32 v83, v74, v80
        v_exp_f32 v83, v83
        v_mov_b32 v74, v80
        s_nop 1
        v_mul_f32 v78, v78, v83
        v_mul_f32 v56, v56, v83
        v_mul_f32 v57, v57, v83
        v_mul_f32 v58, v58, v83
        v_mul_f32 v59, v59, v83
        v_mul_f32 v60, v60, v83
        v_mul_f32 v61, v61, v83
        v_mul_f32 v62, v62, v83
        v_mul_f32 v63, v63, v83
.Lheldturn_0_2:
        v_sub_f32 v84, v80, v74
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v78, v78, v84
        v_fma_mix_f32 v56, v84, v100, v56 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v57, v84, v100, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v58, v84, v101, v58 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v59, v84, v101, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v60, v84, v102, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v61, v84, v102, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v62, v84, v103, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v63, v84, v103, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v20, v96, 0
        v_dot2_f32_f16 v80, v21, v97, v80
        v_dot2_f32_f16 v80, v22, v98, v80
        v_dot2_f32_f16 v80, v23, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s43
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v75
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_0_3
        v_sub_f32 v83, v75, v80
        v_exp_f32 v83, v83
        v_mov_b32 v75, v80
        s_nop 1
        v_mul_f32 v79, v79, v83
        v_mul_f32 v64, v64, v83
        v_mul_f32 v65, v65, v83
        v_mul_f32 v66, v66, v83
        v_mul_f32 v67, v67, v83
        v_mul_f32 v68, v68, v83
        v_mul_f32 v69, v69, v83
        v_mul_f32 v70, v70, v83
        v_mul_f32 v71, v71, v83
.Lheldturn_0_3:
        v_sub_f32 v84, v80, v75
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v79, v79, v84
        v_fma_mix_f32 v64, v84, v100, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v84, v100, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v84, v101, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v84, v101, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v84, v102, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v84, v102, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v84, v103, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v84, v103, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s34, s30, 8
        v_dot2_f32_f16 v80, v8, v104, 0
        v_dot2_f32_f16 v80, v9, v105, v80
        v_dot2_f32_f16 v80, v10, v106, v80
        v_dot2_f32_f16 v80, v11, v107, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_wait_alu 0xfffe
        s_cmp_le_u32 s34, s40
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_1_0
        v_sub_f32 v83, v72, v80
        v_exp_f32 v83, v83
        v_mov_b32 v72, v80
        s_nop 1
        v_mul_f32 v76, v76, v83
        v_mul_f32 v40, v40, v83
        v_mul_f32 v41, v41, v83
        v_mul_f32 v42, v42, v83
        v_mul_f32 v43, v43, v83
        v_mul_f32 v44, v44, v83
        v_mul_f32 v45, v45, v83
        v_mul_f32 v46, v46, v83
        v_mul_f32 v47, v47, v83
.Lheldturn_1_0:
        v_sub_f32 v84, v80, v72
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v76, v76, v84
        v_fma_mix_f32 v40, v84, v108, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v41, v84, v108, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v42, v84, v109, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v43, v84, v109, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v44, v84, v110, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v45, v84, v110, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v46, v84, v111, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v47, v84, v111, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v12, v104, 0
        v_dot2_f32_f16 v80, v13, v105, v80
        v_dot2_f32_f16 v80, v14, v106, v80
        v_dot2_f32_f16 v80, v15, v107, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s41
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v73
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_1_1
        v_sub_f32 v83, v73, v80
        v_exp_f32 v83, v83
        v_mov_b32 v73, v80
        s_nop 1
        v_mul_f32 v77, v77, v83
        v_mul_f32 v48, v48, v83
        v_mul_f32 v49, v49, v83
        v_mul_f32 v50, v50, v83
        v_mul_f32 v51, v51, v83
        v_mul_f32 v52, v52, v83
        v_mul_f32 v53, v53, v83
        v_mul_f32 v54, v54, v83
        v_mul_f32 v55, v55, v83
.Lheldturn_1_1:
        v_sub_f32 v84, v80, v73
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v77, v77, v84
        v_fma_mix_f32 v48, v84, v108, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v49, v84, v108, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v50, v84, v109, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v51, v84, v109, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v52, v84, v110, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v53, v84, v110, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v54, v84, v111, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v55, v84, v111, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v16, v104, 0
        v_dot2_f32_f16 v80, v17, v105, v80
        v_dot2_f32_f16 v80, v18, v106, v80
        v_dot2_f32_f16 v80, v19, v107, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s42
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v74
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_1_2
        v_sub_f32 v83, v74, v80
        v_exp_f32 v83, v83
        v_mov_b32 v74, v80
        s_nop 1
        v_mul_f32 v78, v78, v83
        v_mul_f32 v56, v56, v83
        v_mul_f32 v57, v57, v83
        v_mul_f32 v58, v58, v83
        v_mul_f32 v59, v59, v83
        v_mul_f32 v60, v60, v83
        v_mul_f32 v61, v61, v83
        v_mul_f32 v62, v62, v83
        v_mul_f32 v63, v63, v83
.Lheldturn_1_2:
        v_sub_f32 v84, v80, v74
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v78, v78, v84
        v_fma_mix_f32 v56, v84, v108, v56 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v57, v84, v108, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v58, v84, v109, v58 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v59, v84, v109, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v60, v84, v110, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v61, v84, v110, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v62, v84, v111, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v63, v84, v111, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v20, v104, 0
        v_dot2_f32_f16 v80, v21, v105, v80
        v_dot2_f32_f16 v80, v22, v106, v80
        v_dot2_f32_f16 v80, v23, v107, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s43
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v75
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_1_3
        v_sub_f32 v83, v75, v80
        v_exp_f32 v83, v83
        v_mov_b32 v75, v80
        s_nop 1
        v_mul_f32 v79, v79, v83
        v_mul_f32 v64, v64, v83
        v_mul_f32 v65, v65, v83
        v_mul_f32 v66, v66, v83
        v_mul_f32 v67, v67, v83
        v_mul_f32 v68, v68, v83
        v_mul_f32 v69, v69, v83
        v_mul_f32 v70, v70, v83
        v_mul_f32 v71, v71, v83
.Lheldturn_1_3:
        v_sub_f32 v84, v80, v75
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v79, v79, v84
        v_fma_mix_f32 v64, v84, v108, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v84, v108, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v84, v109, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v84, v109, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v84, v110, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v84, v110, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v84, v111, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v84, v111, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s34, s30, 16
        v_dot2_f32_f16 v80, v8, v112, 0
        v_dot2_f32_f16 v80, v9, v113, v80
        v_dot2_f32_f16 v80, v10, v114, v80
        v_dot2_f32_f16 v80, v11, v115, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_wait_alu 0xfffe
        s_cmp_le_u32 s34, s40
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_2_0
        v_sub_f32 v83, v72, v80
        v_exp_f32 v83, v83
        v_mov_b32 v72, v80
        s_nop 1
        v_mul_f32 v76, v76, v83
        v_mul_f32 v40, v40, v83
        v_mul_f32 v41, v41, v83
        v_mul_f32 v42, v42, v83
        v_mul_f32 v43, v43, v83
        v_mul_f32 v44, v44, v83
        v_mul_f32 v45, v45, v83
        v_mul_f32 v46, v46, v83
        v_mul_f32 v47, v47, v83
.Lheldturn_2_0:
        v_sub_f32 v84, v80, v72
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v76, v76, v84
        v_fma_mix_f32 v40, v84, v116, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v41, v84, v116, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v42, v84, v117, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v43, v84, v117, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v44, v84, v118, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v45, v84, v118, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v46, v84, v119, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v47, v84, v119, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v12, v112, 0
        v_dot2_f32_f16 v80, v13, v113, v80
        v_dot2_f32_f16 v80, v14, v114, v80
        v_dot2_f32_f16 v80, v15, v115, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s41
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v73
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_2_1
        v_sub_f32 v83, v73, v80
        v_exp_f32 v83, v83
        v_mov_b32 v73, v80
        s_nop 1
        v_mul_f32 v77, v77, v83
        v_mul_f32 v48, v48, v83
        v_mul_f32 v49, v49, v83
        v_mul_f32 v50, v50, v83
        v_mul_f32 v51, v51, v83
        v_mul_f32 v52, v52, v83
        v_mul_f32 v53, v53, v83
        v_mul_f32 v54, v54, v83
        v_mul_f32 v55, v55, v83
.Lheldturn_2_1:
        v_sub_f32 v84, v80, v73
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v77, v77, v84
        v_fma_mix_f32 v48, v84, v116, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v49, v84, v116, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v50, v84, v117, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v51, v84, v117, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v52, v84, v118, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v53, v84, v118, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v54, v84, v119, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v55, v84, v119, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v16, v112, 0
        v_dot2_f32_f16 v80, v17, v113, v80
        v_dot2_f32_f16 v80, v18, v114, v80
        v_dot2_f32_f16 v80, v19, v115, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s42
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v74
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_2_2
        v_sub_f32 v83, v74, v80
        v_exp_f32 v83, v83
        v_mov_b32 v74, v80
        s_nop 1
        v_mul_f32 v78, v78, v83
        v_mul_f32 v56, v56, v83
        v_mul_f32 v57, v57, v83
        v_mul_f32 v58, v58, v83
        v_mul_f32 v59, v59, v83
        v_mul_f32 v60, v60, v83
        v_mul_f32 v61, v61, v83
        v_mul_f32 v62, v62, v83
        v_mul_f32 v63, v63, v83
.Lheldturn_2_2:
        v_sub_f32 v84, v80, v74
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v78, v78, v84
        v_fma_mix_f32 v56, v84, v116, v56 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v57, v84, v116, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v58, v84, v117, v58 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v59, v84, v117, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v60, v84, v118, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v61, v84, v118, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v62, v84, v119, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v63, v84, v119, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v20, v112, 0
        v_dot2_f32_f16 v80, v21, v113, v80
        v_dot2_f32_f16 v80, v22, v114, v80
        v_dot2_f32_f16 v80, v23, v115, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s43
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v75
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_2_3
        v_sub_f32 v83, v75, v80
        v_exp_f32 v83, v83
        v_mov_b32 v75, v80
        s_nop 1
        v_mul_f32 v79, v79, v83
        v_mul_f32 v64, v64, v83
        v_mul_f32 v65, v65, v83
        v_mul_f32 v66, v66, v83
        v_mul_f32 v67, v67, v83
        v_mul_f32 v68, v68, v83
        v_mul_f32 v69, v69, v83
        v_mul_f32 v70, v70, v83
        v_mul_f32 v71, v71, v83
.Lheldturn_2_3:
        v_sub_f32 v84, v80, v75
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v79, v79, v84
        v_fma_mix_f32 v64, v84, v116, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v84, v116, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v84, v117, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v84, v117, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v84, v118, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v84, v118, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v84, v119, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v84, v119, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s34, s30, 24
        v_dot2_f32_f16 v80, v8, v120, 0
        v_dot2_f32_f16 v80, v9, v121, v80
        v_dot2_f32_f16 v80, v10, v122, v80
        v_dot2_f32_f16 v80, v11, v123, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_wait_alu 0xfffe
        s_cmp_le_u32 s34, s40
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_3_0
        v_sub_f32 v83, v72, v80
        v_exp_f32 v83, v83
        v_mov_b32 v72, v80
        s_nop 1
        v_mul_f32 v76, v76, v83
        v_mul_f32 v40, v40, v83
        v_mul_f32 v41, v41, v83
        v_mul_f32 v42, v42, v83
        v_mul_f32 v43, v43, v83
        v_mul_f32 v44, v44, v83
        v_mul_f32 v45, v45, v83
        v_mul_f32 v46, v46, v83
        v_mul_f32 v47, v47, v83
.Lheldturn_3_0:
        v_sub_f32 v84, v80, v72
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v76, v76, v84
        v_fma_mix_f32 v40, v84, v124, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v41, v84, v124, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v42, v84, v125, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v43, v84, v125, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v44, v84, v126, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v45, v84, v126, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v46, v84, v127, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v47, v84, v127, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v12, v120, 0
        v_dot2_f32_f16 v80, v13, v121, v80
        v_dot2_f32_f16 v80, v14, v122, v80
        v_dot2_f32_f16 v80, v15, v123, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s41
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v73
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_3_1
        v_sub_f32 v83, v73, v80
        v_exp_f32 v83, v83
        v_mov_b32 v73, v80
        s_nop 1
        v_mul_f32 v77, v77, v83
        v_mul_f32 v48, v48, v83
        v_mul_f32 v49, v49, v83
        v_mul_f32 v50, v50, v83
        v_mul_f32 v51, v51, v83
        v_mul_f32 v52, v52, v83
        v_mul_f32 v53, v53, v83
        v_mul_f32 v54, v54, v83
        v_mul_f32 v55, v55, v83
.Lheldturn_3_1:
        v_sub_f32 v84, v80, v73
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v77, v77, v84
        v_fma_mix_f32 v48, v84, v124, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v49, v84, v124, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v50, v84, v125, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v51, v84, v125, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v52, v84, v126, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v53, v84, v126, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v54, v84, v127, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v55, v84, v127, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v16, v120, 0
        v_dot2_f32_f16 v80, v17, v121, v80
        v_dot2_f32_f16 v80, v18, v122, v80
        v_dot2_f32_f16 v80, v19, v123, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s42
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v74
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_3_2
        v_sub_f32 v83, v74, v80
        v_exp_f32 v83, v83
        v_mov_b32 v74, v80
        s_nop 1
        v_mul_f32 v78, v78, v83
        v_mul_f32 v56, v56, v83
        v_mul_f32 v57, v57, v83
        v_mul_f32 v58, v58, v83
        v_mul_f32 v59, v59, v83
        v_mul_f32 v60, v60, v83
        v_mul_f32 v61, v61, v83
        v_mul_f32 v62, v62, v83
        v_mul_f32 v63, v63, v83
.Lheldturn_3_2:
        v_sub_f32 v84, v80, v74
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v78, v78, v84
        v_fma_mix_f32 v56, v84, v124, v56 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v57, v84, v124, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v58, v84, v125, v58 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v59, v84, v125, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v60, v84, v126, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v61, v84, v126, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v62, v84, v127, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v63, v84, v127, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v20, v120, 0
        v_dot2_f32_f16 v80, v21, v121, v80
        v_dot2_f32_f16 v80, v22, v122, v80
        v_dot2_f32_f16 v80, v23, v123, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s43
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v75
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_3_3
        v_sub_f32 v83, v75, v80
        v_exp_f32 v83, v83
        v_mov_b32 v75, v80
        s_nop 1
        v_mul_f32 v79, v79, v83
        v_mul_f32 v64, v64, v83
        v_mul_f32 v65, v65, v83
        v_mul_f32 v66, v66, v83
        v_mul_f32 v67, v67, v83
        v_mul_f32 v68, v68, v83
        v_mul_f32 v69, v69, v83
        v_mul_f32 v70, v70, v83
        v_mul_f32 v71, v71, v83
.Lheldturn_3_3:
        v_sub_f32 v84, v80, v75
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v79, v79, v84
        v_fma_mix_f32 v64, v84, v124, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v84, v124, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v84, v125, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v84, v125, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v84, v126, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v84, v126, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v84, v127, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v84, v127, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s34, s30, 32
        v_dot2_f32_f16 v80, v8, v128, 0
        v_dot2_f32_f16 v80, v9, v129, v80
        v_dot2_f32_f16 v80, v10, v130, v80
        v_dot2_f32_f16 v80, v11, v131, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_wait_alu 0xfffe
        s_cmp_le_u32 s34, s40
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_4_0
        v_sub_f32 v83, v72, v80
        v_exp_f32 v83, v83
        v_mov_b32 v72, v80
        s_nop 1
        v_mul_f32 v76, v76, v83
        v_mul_f32 v40, v40, v83
        v_mul_f32 v41, v41, v83
        v_mul_f32 v42, v42, v83
        v_mul_f32 v43, v43, v83
        v_mul_f32 v44, v44, v83
        v_mul_f32 v45, v45, v83
        v_mul_f32 v46, v46, v83
        v_mul_f32 v47, v47, v83
.Lheldturn_4_0:
        v_sub_f32 v84, v80, v72
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v76, v76, v84
        v_fma_mix_f32 v40, v84, v132, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v41, v84, v132, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v42, v84, v133, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v43, v84, v133, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v44, v84, v134, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v45, v84, v134, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v46, v84, v135, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v47, v84, v135, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v12, v128, 0
        v_dot2_f32_f16 v80, v13, v129, v80
        v_dot2_f32_f16 v80, v14, v130, v80
        v_dot2_f32_f16 v80, v15, v131, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s41
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v73
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_4_1
        v_sub_f32 v83, v73, v80
        v_exp_f32 v83, v83
        v_mov_b32 v73, v80
        s_nop 1
        v_mul_f32 v77, v77, v83
        v_mul_f32 v48, v48, v83
        v_mul_f32 v49, v49, v83
        v_mul_f32 v50, v50, v83
        v_mul_f32 v51, v51, v83
        v_mul_f32 v52, v52, v83
        v_mul_f32 v53, v53, v83
        v_mul_f32 v54, v54, v83
        v_mul_f32 v55, v55, v83
.Lheldturn_4_1:
        v_sub_f32 v84, v80, v73
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v77, v77, v84
        v_fma_mix_f32 v48, v84, v132, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v49, v84, v132, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v50, v84, v133, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v51, v84, v133, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v52, v84, v134, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v53, v84, v134, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v54, v84, v135, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v55, v84, v135, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v16, v128, 0
        v_dot2_f32_f16 v80, v17, v129, v80
        v_dot2_f32_f16 v80, v18, v130, v80
        v_dot2_f32_f16 v80, v19, v131, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s42
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v74
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_4_2
        v_sub_f32 v83, v74, v80
        v_exp_f32 v83, v83
        v_mov_b32 v74, v80
        s_nop 1
        v_mul_f32 v78, v78, v83
        v_mul_f32 v56, v56, v83
        v_mul_f32 v57, v57, v83
        v_mul_f32 v58, v58, v83
        v_mul_f32 v59, v59, v83
        v_mul_f32 v60, v60, v83
        v_mul_f32 v61, v61, v83
        v_mul_f32 v62, v62, v83
        v_mul_f32 v63, v63, v83
.Lheldturn_4_2:
        v_sub_f32 v84, v80, v74
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v78, v78, v84
        v_fma_mix_f32 v56, v84, v132, v56 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v57, v84, v132, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v58, v84, v133, v58 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v59, v84, v133, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v60, v84, v134, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v61, v84, v134, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v62, v84, v135, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v63, v84, v135, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v20, v128, 0
        v_dot2_f32_f16 v80, v21, v129, v80
        v_dot2_f32_f16 v80, v22, v130, v80
        v_dot2_f32_f16 v80, v23, v131, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s43
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v75
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_4_3
        v_sub_f32 v83, v75, v80
        v_exp_f32 v83, v83
        v_mov_b32 v75, v80
        s_nop 1
        v_mul_f32 v79, v79, v83
        v_mul_f32 v64, v64, v83
        v_mul_f32 v65, v65, v83
        v_mul_f32 v66, v66, v83
        v_mul_f32 v67, v67, v83
        v_mul_f32 v68, v68, v83
        v_mul_f32 v69, v69, v83
        v_mul_f32 v70, v70, v83
        v_mul_f32 v71, v71, v83
.Lheldturn_4_3:
        v_sub_f32 v84, v80, v75
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v79, v79, v84
        v_fma_mix_f32 v64, v84, v132, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v84, v132, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v84, v133, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v84, v133, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v84, v134, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v84, v134, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v84, v135, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v84, v135, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s34, s30, 40
        v_dot2_f32_f16 v80, v8, v136, 0
        v_dot2_f32_f16 v80, v9, v137, v80
        v_dot2_f32_f16 v80, v10, v138, v80
        v_dot2_f32_f16 v80, v11, v139, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_wait_alu 0xfffe
        s_cmp_le_u32 s34, s40
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_5_0
        v_sub_f32 v83, v72, v80
        v_exp_f32 v83, v83
        v_mov_b32 v72, v80
        s_nop 1
        v_mul_f32 v76, v76, v83
        v_mul_f32 v40, v40, v83
        v_mul_f32 v41, v41, v83
        v_mul_f32 v42, v42, v83
        v_mul_f32 v43, v43, v83
        v_mul_f32 v44, v44, v83
        v_mul_f32 v45, v45, v83
        v_mul_f32 v46, v46, v83
        v_mul_f32 v47, v47, v83
.Lheldturn_5_0:
        v_sub_f32 v84, v80, v72
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v76, v76, v84
        v_fma_mix_f32 v40, v84, v140, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v41, v84, v140, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v42, v84, v141, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v43, v84, v141, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v44, v84, v142, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v45, v84, v142, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v46, v84, v143, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v47, v84, v143, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v12, v136, 0
        v_dot2_f32_f16 v80, v13, v137, v80
        v_dot2_f32_f16 v80, v14, v138, v80
        v_dot2_f32_f16 v80, v15, v139, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s41
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v73
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_5_1
        v_sub_f32 v83, v73, v80
        v_exp_f32 v83, v83
        v_mov_b32 v73, v80
        s_nop 1
        v_mul_f32 v77, v77, v83
        v_mul_f32 v48, v48, v83
        v_mul_f32 v49, v49, v83
        v_mul_f32 v50, v50, v83
        v_mul_f32 v51, v51, v83
        v_mul_f32 v52, v52, v83
        v_mul_f32 v53, v53, v83
        v_mul_f32 v54, v54, v83
        v_mul_f32 v55, v55, v83
.Lheldturn_5_1:
        v_sub_f32 v84, v80, v73
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v77, v77, v84
        v_fma_mix_f32 v48, v84, v140, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v49, v84, v140, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v50, v84, v141, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v51, v84, v141, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v52, v84, v142, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v53, v84, v142, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v54, v84, v143, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v55, v84, v143, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v16, v136, 0
        v_dot2_f32_f16 v80, v17, v137, v80
        v_dot2_f32_f16 v80, v18, v138, v80
        v_dot2_f32_f16 v80, v19, v139, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s42
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v74
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_5_2
        v_sub_f32 v83, v74, v80
        v_exp_f32 v83, v83
        v_mov_b32 v74, v80
        s_nop 1
        v_mul_f32 v78, v78, v83
        v_mul_f32 v56, v56, v83
        v_mul_f32 v57, v57, v83
        v_mul_f32 v58, v58, v83
        v_mul_f32 v59, v59, v83
        v_mul_f32 v60, v60, v83
        v_mul_f32 v61, v61, v83
        v_mul_f32 v62, v62, v83
        v_mul_f32 v63, v63, v83
.Lheldturn_5_2:
        v_sub_f32 v84, v80, v74
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v78, v78, v84
        v_fma_mix_f32 v56, v84, v140, v56 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v57, v84, v140, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v58, v84, v141, v58 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v59, v84, v141, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v60, v84, v142, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v61, v84, v142, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v62, v84, v143, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v63, v84, v143, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v20, v136, 0
        v_dot2_f32_f16 v80, v21, v137, v80
        v_dot2_f32_f16 v80, v22, v138, v80
        v_dot2_f32_f16 v80, v23, v139, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s43
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v75
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldturn_5_3
        v_sub_f32 v83, v75, v80
        v_exp_f32 v83, v83
        v_mov_b32 v75, v80
        s_nop 1
        v_mul_f32 v79, v79, v83
        v_mul_f32 v64, v64, v83
        v_mul_f32 v65, v65, v83
        v_mul_f32 v66, v66, v83
        v_mul_f32 v67, v67, v83
        v_mul_f32 v68, v68, v83
        v_mul_f32 v69, v69, v83
        v_mul_f32 v70, v70, v83
        v_mul_f32 v71, v71, v83
.Lheldturn_5_3:
        v_sub_f32 v84, v80, v75
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v79, v79, v84
        v_fma_mix_f32 v64, v84, v140, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v84, v140, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v84, v141, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v84, v141, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v84, v142, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v84, v142, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v84, v143, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v84, v143, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s30, s30, 48
        s_branch .Lwide
        // what the cache has left over when it is not a whole turn
.Lposition:
        s_cmp_ge_u32 s30, s48
        s_cbranch_scc1 .Lmerge
        s_mov_b32 s54, s30
        s_lshr_b32 s55, s54, 4
        s_lshl_b32 s55, s55, 2
        s_load_dword s56, s[52:53], s55
        s_and_b32 s57, s54, 15
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s56, s56, 4
        s_wait_alu 0xfffe
        s_add_u32 s56, s56, s57
        s_wait_alu 0xfffe
        v_mov_b32 v6, s56
        v_mul_lo_u32 v6, s15, v6
        v_add_u32 v7, v5, v6
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[96:99], v7, s[8:9]
        global_load_dwordx4 v[100:103], v7, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 s34, s30
        v_dot2_f32_f16 v80, v8, v96, 0
        v_dot2_f32_f16 v80, v9, v97, v80
        v_dot2_f32_f16 v80, v10, v98, v80
        v_dot2_f32_f16 v80, v11, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_wait_alu 0xfffe
        s_cmp_le_u32 s34, s40
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldtail_0_0
        v_sub_f32 v83, v72, v80
        v_exp_f32 v83, v83
        v_mov_b32 v72, v80
        s_nop 1
        v_mul_f32 v76, v76, v83
        v_mul_f32 v40, v40, v83
        v_mul_f32 v41, v41, v83
        v_mul_f32 v42, v42, v83
        v_mul_f32 v43, v43, v83
        v_mul_f32 v44, v44, v83
        v_mul_f32 v45, v45, v83
        v_mul_f32 v46, v46, v83
        v_mul_f32 v47, v47, v83
.Lheldtail_0_0:
        v_sub_f32 v84, v80, v72
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v76, v76, v84
        v_fma_mix_f32 v40, v84, v100, v40 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v41, v84, v100, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v42, v84, v101, v42 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v43, v84, v101, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v44, v84, v102, v44 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v45, v84, v102, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v46, v84, v103, v46 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v47, v84, v103, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v12, v96, 0
        v_dot2_f32_f16 v80, v13, v97, v80
        v_dot2_f32_f16 v80, v14, v98, v80
        v_dot2_f32_f16 v80, v15, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s41
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v73
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldtail_0_1
        v_sub_f32 v83, v73, v80
        v_exp_f32 v83, v83
        v_mov_b32 v73, v80
        s_nop 1
        v_mul_f32 v77, v77, v83
        v_mul_f32 v48, v48, v83
        v_mul_f32 v49, v49, v83
        v_mul_f32 v50, v50, v83
        v_mul_f32 v51, v51, v83
        v_mul_f32 v52, v52, v83
        v_mul_f32 v53, v53, v83
        v_mul_f32 v54, v54, v83
        v_mul_f32 v55, v55, v83
.Lheldtail_0_1:
        v_sub_f32 v84, v80, v73
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v77, v77, v84
        v_fma_mix_f32 v48, v84, v100, v48 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v49, v84, v100, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v50, v84, v101, v50 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v51, v84, v101, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v52, v84, v102, v52 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v53, v84, v102, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v54, v84, v103, v54 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v55, v84, v103, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v16, v96, 0
        v_dot2_f32_f16 v80, v17, v97, v80
        v_dot2_f32_f16 v80, v18, v98, v80
        v_dot2_f32_f16 v80, v19, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s42
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v74
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldtail_0_2
        v_sub_f32 v83, v74, v80
        v_exp_f32 v83, v83
        v_mov_b32 v74, v80
        s_nop 1
        v_mul_f32 v78, v78, v83
        v_mul_f32 v56, v56, v83
        v_mul_f32 v57, v57, v83
        v_mul_f32 v58, v58, v83
        v_mul_f32 v59, v59, v83
        v_mul_f32 v60, v60, v83
        v_mul_f32 v61, v61, v83
        v_mul_f32 v62, v62, v83
        v_mul_f32 v63, v63, v83
.Lheldtail_0_2:
        v_sub_f32 v84, v80, v74
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v78, v78, v84
        v_fma_mix_f32 v56, v84, v100, v56 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v57, v84, v100, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v58, v84, v101, v58 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v59, v84, v101, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v60, v84, v102, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v61, v84, v102, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v62, v84, v103, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v63, v84, v103, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_dot2_f32_f16 v80, v20, v96, 0
        v_dot2_f32_f16 v80, v21, v97, v80
        v_dot2_f32_f16 v80, v22, v98, v80
        v_dot2_f32_f16 v80, v23, v99, v80
        s_nop 1
        v_add_f32 v80, v80, v80 row_shr:1 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:2 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:4 bound_ctrl:0
        v_add_f32 v80, v80, v80 row_shr:8 bound_ctrl:0
        v_readlane_b32 s31, v80, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v81, s31
        v_add_f32 v80, v80, v81
        v_readlane_b32 s31, v80, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v80, s31
        s_cmp_le_u32 s34, s43
        s_cselect_b32 s35, -1, 0
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v80, 0xff7fffff, v80, s35
        v_add_f32 v82, 0x41000000, v75
        v_cmp_gt_f32 vcc_lo, v80, v82
        s_cbranch_vccz .Lheldtail_0_3
        v_sub_f32 v83, v75, v80
        v_exp_f32 v83, v83
        v_mov_b32 v75, v80
        s_nop 1
        v_mul_f32 v79, v79, v83
        v_mul_f32 v64, v64, v83
        v_mul_f32 v65, v65, v83
        v_mul_f32 v66, v66, v83
        v_mul_f32 v67, v67, v83
        v_mul_f32 v68, v68, v83
        v_mul_f32 v69, v69, v83
        v_mul_f32 v70, v70, v83
        v_mul_f32 v71, v71, v83
.Lheldtail_0_3:
        v_sub_f32 v84, v80, v75
        v_exp_f32 v84, v84
        s_nop 1
        v_cndmask_b32_e64 v84, 0, v84, s35
        v_add_f32 v79, v79, v84
        v_fma_mix_f32 v64, v84, v100, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v84, v100, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v84, v101, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v84, v101, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v84, v102, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v84, v102, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v84, v103, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v84, v103, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s30, s30, 8
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s30, s48
        s_cbranch_scc1 .Lposition
.Lmerge:
        // The merge across waves runs once per token of the tile, over the same local memory
        // with a barrier between, because giving each token its own would cost four times the
        // allocation and the occupancy that buys.
        v_lshlrev_b32 v15, 5, v1
        v_lshlrev_b32 v9, 10, v2
        v_add_u32 v8, v15, v9
        v_lshlrev_b32 v9, 2, v2
        v_mov_b32 v10, 0
        ds_store_b128 v8, v[40:43]
        ds_store_b128 v8, v[44:47] offset:16
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v9, v72 offset:8192
        ds_store_b32 v9, v76 offset:8224
        s_mov_b32 exec_lo, s32
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the eight partial softmaxes combined against one maximum
        v_mov_b32 v11, 0xff800000
        ds_load_b32 v12, v10 offset:8192
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8196
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8200
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8204
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8208
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8212
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8216
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8220
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        v_mov_b32 v13, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        ds_load_b32 v12, v10 offset:8192
        ds_load_b32 v14, v10 offset:8224
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:0
        ds_load_b128 v[28:31], v15 offset:16
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8196
        ds_load_b32 v14, v10 offset:8228
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:1024
        ds_load_b128 v[28:31], v15 offset:1040
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8200
        ds_load_b32 v14, v10 offset:8232
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:2048
        ds_load_b128 v[28:31], v15 offset:2064
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8204
        ds_load_b32 v14, v10 offset:8236
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:3072
        ds_load_b128 v[28:31], v15 offset:3088
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8208
        ds_load_b32 v14, v10 offset:8240
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:4096
        ds_load_b128 v[28:31], v15 offset:4112
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8212
        ds_load_b32 v14, v10 offset:8244
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:5120
        ds_load_b128 v[28:31], v15 offset:5136
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8216
        ds_load_b32 v14, v10 offset:8248
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:6144
        ds_load_b128 v[28:31], v15 offset:6160
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8220
        ds_load_b32 v14, v10 offset:8252
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:7168
        ds_load_b128 v[28:31], v15 offset:7184
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        v_rcp_f32 v13, v13
        s_nop 1
        v_mul_f32 v16, v13, v16
        v_mul_f32 v17, v13, v17
        v_mul_f32 v18, v13, v18
        v_mul_f32 v19, v13, v19
        v_mul_f32 v20, v13, v20
        v_mul_f32 v21, v13, v21
        v_mul_f32 v22, v13, v22
        v_mul_f32 v23, v13, v23
        // a tile can reach past the last token of the chunk, and that answer is not stored
        s_add_u32 s49, s23, 0
        s_cmp_lt_u32 s49, s19
        s_cbranch_scc0 .Lskip0
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_and_saveexec_b32 s32, vcc_lo
        v_add_u32 v32, s44, v3
        v_lshlrev_b32 v32, 2, v32
        global_store_dwordx4 v32, v[16:19], s[4:5]
        global_store_dwordx4 v32, v[20:23], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s32
.Lskip0:
        // the token before this one has finished reading
        s_barrier_signal -1
        s_barrier_wait -1
        ds_store_b128 v8, v[48:51]
        ds_store_b128 v8, v[52:55] offset:16
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v9, v73 offset:8192
        ds_store_b32 v9, v77 offset:8224
        s_mov_b32 exec_lo, s32
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the eight partial softmaxes combined against one maximum
        v_mov_b32 v11, 0xff800000
        ds_load_b32 v12, v10 offset:8192
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8196
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8200
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8204
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8208
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8212
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8216
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8220
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        v_mov_b32 v13, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        ds_load_b32 v12, v10 offset:8192
        ds_load_b32 v14, v10 offset:8224
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:0
        ds_load_b128 v[28:31], v15 offset:16
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8196
        ds_load_b32 v14, v10 offset:8228
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:1024
        ds_load_b128 v[28:31], v15 offset:1040
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8200
        ds_load_b32 v14, v10 offset:8232
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:2048
        ds_load_b128 v[28:31], v15 offset:2064
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8204
        ds_load_b32 v14, v10 offset:8236
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:3072
        ds_load_b128 v[28:31], v15 offset:3088
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8208
        ds_load_b32 v14, v10 offset:8240
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:4096
        ds_load_b128 v[28:31], v15 offset:4112
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8212
        ds_load_b32 v14, v10 offset:8244
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:5120
        ds_load_b128 v[28:31], v15 offset:5136
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8216
        ds_load_b32 v14, v10 offset:8248
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:6144
        ds_load_b128 v[28:31], v15 offset:6160
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8220
        ds_load_b32 v14, v10 offset:8252
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:7168
        ds_load_b128 v[28:31], v15 offset:7184
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        v_rcp_f32 v13, v13
        s_nop 1
        v_mul_f32 v16, v13, v16
        v_mul_f32 v17, v13, v17
        v_mul_f32 v18, v13, v18
        v_mul_f32 v19, v13, v19
        v_mul_f32 v20, v13, v20
        v_mul_f32 v21, v13, v21
        v_mul_f32 v22, v13, v22
        v_mul_f32 v23, v13, v23
        // a tile can reach past the last token of the chunk, and that answer is not stored
        s_add_u32 s49, s23, 1
        s_cmp_lt_u32 s49, s19
        s_cbranch_scc0 .Lskip1
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_and_saveexec_b32 s32, vcc_lo
        v_add_u32 v32, s45, v3
        v_lshlrev_b32 v32, 2, v32
        global_store_dwordx4 v32, v[16:19], s[4:5]
        global_store_dwordx4 v32, v[20:23], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s32
.Lskip1:
        // the token before this one has finished reading
        s_barrier_signal -1
        s_barrier_wait -1
        ds_store_b128 v8, v[56:59]
        ds_store_b128 v8, v[60:63] offset:16
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v9, v74 offset:8192
        ds_store_b32 v9, v78 offset:8224
        s_mov_b32 exec_lo, s32
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the eight partial softmaxes combined against one maximum
        v_mov_b32 v11, 0xff800000
        ds_load_b32 v12, v10 offset:8192
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8196
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8200
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8204
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8208
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8212
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8216
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8220
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        v_mov_b32 v13, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        ds_load_b32 v12, v10 offset:8192
        ds_load_b32 v14, v10 offset:8224
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:0
        ds_load_b128 v[28:31], v15 offset:16
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8196
        ds_load_b32 v14, v10 offset:8228
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:1024
        ds_load_b128 v[28:31], v15 offset:1040
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8200
        ds_load_b32 v14, v10 offset:8232
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:2048
        ds_load_b128 v[28:31], v15 offset:2064
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8204
        ds_load_b32 v14, v10 offset:8236
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:3072
        ds_load_b128 v[28:31], v15 offset:3088
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8208
        ds_load_b32 v14, v10 offset:8240
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:4096
        ds_load_b128 v[28:31], v15 offset:4112
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8212
        ds_load_b32 v14, v10 offset:8244
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:5120
        ds_load_b128 v[28:31], v15 offset:5136
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8216
        ds_load_b32 v14, v10 offset:8248
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:6144
        ds_load_b128 v[28:31], v15 offset:6160
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8220
        ds_load_b32 v14, v10 offset:8252
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:7168
        ds_load_b128 v[28:31], v15 offset:7184
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        v_rcp_f32 v13, v13
        s_nop 1
        v_mul_f32 v16, v13, v16
        v_mul_f32 v17, v13, v17
        v_mul_f32 v18, v13, v18
        v_mul_f32 v19, v13, v19
        v_mul_f32 v20, v13, v20
        v_mul_f32 v21, v13, v21
        v_mul_f32 v22, v13, v22
        v_mul_f32 v23, v13, v23
        // a tile can reach past the last token of the chunk, and that answer is not stored
        s_add_u32 s49, s23, 2
        s_cmp_lt_u32 s49, s19
        s_cbranch_scc0 .Lskip2
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_and_saveexec_b32 s32, vcc_lo
        v_add_u32 v32, s46, v3
        v_lshlrev_b32 v32, 2, v32
        global_store_dwordx4 v32, v[16:19], s[4:5]
        global_store_dwordx4 v32, v[20:23], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s32
.Lskip2:
        // the token before this one has finished reading
        s_barrier_signal -1
        s_barrier_wait -1
        ds_store_b128 v8, v[64:67]
        ds_store_b128 v8, v[68:71] offset:16
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v9, v75 offset:8192
        ds_store_b32 v9, v79 offset:8224
        s_mov_b32 exec_lo, s32
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the eight partial softmaxes combined against one maximum
        v_mov_b32 v11, 0xff800000
        ds_load_b32 v12, v10 offset:8192
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8196
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8200
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8204
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8208
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8212
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8216
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        ds_load_b32 v12, v10 offset:8220
        s_wait_dscnt 0x0
        v_max_f32 v11, v11, v12
        v_mov_b32 v13, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        ds_load_b32 v12, v10 offset:8192
        ds_load_b32 v14, v10 offset:8224
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:0
        ds_load_b128 v[28:31], v15 offset:16
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8196
        ds_load_b32 v14, v10 offset:8228
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:1024
        ds_load_b128 v[28:31], v15 offset:1040
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8200
        ds_load_b32 v14, v10 offset:8232
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:2048
        ds_load_b128 v[28:31], v15 offset:2064
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8204
        ds_load_b32 v14, v10 offset:8236
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:3072
        ds_load_b128 v[28:31], v15 offset:3088
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8208
        ds_load_b32 v14, v10 offset:8240
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:4096
        ds_load_b128 v[28:31], v15 offset:4112
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8212
        ds_load_b32 v14, v10 offset:8244
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:5120
        ds_load_b128 v[28:31], v15 offset:5136
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8216
        ds_load_b32 v14, v10 offset:8248
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:6144
        ds_load_b128 v[28:31], v15 offset:6160
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        ds_load_b32 v12, v10 offset:8220
        ds_load_b32 v14, v10 offset:8252
        s_wait_dscnt 0x0
        v_sub_f32 v12, v12, v11
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v13, v12, v14
        ds_load_b128 v[24:27], v15 offset:7168
        ds_load_b128 v[28:31], v15 offset:7184
        s_wait_dscnt 0x0
        v_fmac_f32 v16, v12, v24
        v_fmac_f32 v17, v12, v25
        v_fmac_f32 v18, v12, v26
        v_fmac_f32 v19, v12, v27
        v_fmac_f32 v20, v12, v28
        v_fmac_f32 v21, v12, v29
        v_fmac_f32 v22, v12, v30
        v_fmac_f32 v23, v12, v31
        v_rcp_f32 v13, v13
        s_nop 1
        v_mul_f32 v16, v13, v16
        v_mul_f32 v17, v13, v17
        v_mul_f32 v18, v13, v18
        v_mul_f32 v19, v13, v19
        v_mul_f32 v20, v13, v20
        v_mul_f32 v21, v13, v21
        v_mul_f32 v22, v13, v22
        v_mul_f32 v23, v13, v23
        // a tile can reach past the last token of the chunk, and that answer is not stored
        s_add_u32 s49, s23, 3
        s_cmp_lt_u32 s49, s19
        s_cbranch_scc0 .Lskip3
        v_cmp_eq_u32 vcc_lo, 0, v2
        s_and_saveexec_b32 s32, vcc_lo
        v_add_u32 v32, s47, v3
        v_lshlrev_b32 v32, 2, v32
        global_store_dwordx4 v32, v[16:19], s[4:5]
        global_store_dwordx4 v32, v[20:23], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s32
.Lskip3:
        s_endpgm
