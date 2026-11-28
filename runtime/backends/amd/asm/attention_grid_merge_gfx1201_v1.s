// =============================================================================
// File: attention_grid_merge_gfx1201_v1.s
// Description: Project-owned gfx1201 merge of a tensor-parallel grid's sequence slices (ADR-0049 S24-8): one wave a row and head folds that head's partial softmax records of every slice in slice order - the largest maximum, each slice's total and accumulator weighed by two to the power of its maximum's distance from it, one reciprocal - and stores the attended row compact over the heads the card projects.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_grid_merge_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] attended rows, s[8:23] the sources, s24 slices, s25 rows, s26 heads,
        // s27 the factor of a difference of maxima
        s_load_dwordx2 s[4:5], s[0:1], 0x0
        s_load_dwordx16 s[8:23], s[0:1], 0x8
        s_load_dwordx4 s[24:27], s[0:1], 0x48
        s_wait_kmcnt 0x0
        // the record this wave folds: head * rows + row, in every source alike
        s_mov_b32 s28, ttmp9
        v_mov_b32 v4, s28
        v_cvt_f32_u32 v5, s25
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s25, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, s25
        v_mov_b32 v4, s25
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s29, v5
        v_readfirstlane_b32 s30, v6
        s_mul_i32 s31, s28, 1040
        // this lane's eight elements, and the record's maximum and total
        v_and_b32 v1, 31, v0
        v_lshlrev_b32 v2, 5, v1
        v_add_u32 v3, s31, v2
        v_mov_b32 v4, s31
        v_add_u32 v4, 1024, v4
        // the largest maximum of the slices
        v_mov_b32 v10, 0xff800000
        s_cmp_le_u32 s24, 0
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[8:9]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
        s_cmp_le_u32 s24, 1
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[10:11]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
        s_cmp_le_u32 s24, 2
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[12:13]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
        s_cmp_le_u32 s24, 3
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[14:15]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
        s_cmp_le_u32 s24, 4
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[16:17]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
        s_cmp_le_u32 s24, 5
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[18:19]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
        s_cmp_le_u32 s24, 6
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[20:21]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
        s_cmp_le_u32 s24, 7
        s_cbranch_scc1 .Lmaximum
        global_load_dwordx2 v[12:13], v4, s[22:23]
        s_wait_loadcnt 0x0
        v_max_f32 v10, v10, v12
.Lmaximum:
        // **A slice can be empty**, and then it holds minus infinity or the largest finite negative;
        // clamped as the wide fold clamps, every real maximum is untouched.
        v_max_f32 v10, v10, 0xff7fffff
        v_mov_b32 v11, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        s_cmp_le_u32 s24, 0
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[8:9]
        global_load_dwordx4 v[24:27], v3, s[8:9]
        global_load_dwordx4 v[28:31], v3, s[8:9] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
        s_cmp_le_u32 s24, 1
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[10:11]
        global_load_dwordx4 v[24:27], v3, s[10:11]
        global_load_dwordx4 v[28:31], v3, s[10:11] offset:16
        s_wait_loadcnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
        s_cmp_le_u32 s24, 2
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[12:13]
        global_load_dwordx4 v[24:27], v3, s[12:13]
        global_load_dwordx4 v[28:31], v3, s[12:13] offset:16
        s_wait_loadcnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
        s_cmp_le_u32 s24, 3
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[14:15]
        global_load_dwordx4 v[24:27], v3, s[14:15]
        global_load_dwordx4 v[28:31], v3, s[14:15] offset:16
        s_wait_loadcnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
        s_cmp_le_u32 s24, 4
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[16:17]
        global_load_dwordx4 v[24:27], v3, s[16:17]
        global_load_dwordx4 v[28:31], v3, s[16:17] offset:16
        s_wait_loadcnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
        s_cmp_le_u32 s24, 5
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[18:19]
        global_load_dwordx4 v[24:27], v3, s[18:19]
        global_load_dwordx4 v[28:31], v3, s[18:19] offset:16
        s_wait_loadcnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
        s_cmp_le_u32 s24, 6
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[20:21]
        global_load_dwordx4 v[24:27], v3, s[20:21]
        global_load_dwordx4 v[28:31], v3, s[20:21] offset:16
        s_wait_loadcnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
        s_cmp_le_u32 s24, 7
        s_cbranch_scc1 .Lfolded
        global_load_dwordx2 v[12:13], v4, s[22:23]
        global_load_dwordx4 v[24:27], v3, s[22:23]
        global_load_dwordx4 v[28:31], v3, s[22:23] offset:16
        s_wait_loadcnt 0x0
        v_sub_f32 v14, v12, v10
        v_mul_f32 v14, s27, v14
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v11, v14, v13
        v_fmac_f32 v16, v14, v24
        v_fmac_f32 v17, v14, v25
        v_fmac_f32 v18, v14, v26
        v_fmac_f32 v19, v14, v27
        v_fmac_f32 v20, v14, v28
        v_fmac_f32 v21, v14, v29
        v_fmac_f32 v22, v14, v30
        v_fmac_f32 v23, v14, v31
.Lfolded:
        v_rcp_f32 v11, v11
        s_nop 1
        v_mul_f32 v16, v11, v16
        v_mul_f32 v17, v11, v17
        v_mul_f32 v18, v11, v18
        v_mul_f32 v19, v11, v19
        v_mul_f32 v20, v11, v20
        v_mul_f32 v21, v11, v21
        v_mul_f32 v22, v11, v22
        v_mul_f32 v23, v11, v23
        // the attended row: (row * heads + head) * 256 elements
        s_mul_i32 s32, s30, s26
        s_add_u32 s32, s32, s29
        s_lshl_b32 s32, s32, 10
        v_add_u32 v5, s32, v2
        global_store_dwordx4 v5, v[16:19], s[4:5]
        global_store_dwordx4 v5, v[20:23], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
