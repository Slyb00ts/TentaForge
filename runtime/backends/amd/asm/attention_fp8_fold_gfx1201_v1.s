// =============================================================================
// File: attention_fp8_fold_gfx1201_v1.s
// Description: Prototype gfx1201 fold of the FP8 cache attention's slices (TF-P02-095 S14): one workgroup a query and a thread a dimension; the half-precision records of the slices its row reaches are weighted by their totals, folded in slice order and normalised.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_fp8_fold_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx2 s[8:9], s[0:1], 0x10
        s_load_dword s10, s[0:1], 0x18
        s_load_dword s11, s[0:1], 0x1c
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_load_dword s25, s[0:1], 0x28
        s_load_dwordx4 s[60:63], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // a step of several seats is one dispatch over its row table: the row's attended row,
        // first position, first query and slice shift are row zero's plus its entry, and the group
        // is the head
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s14, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s14, ttmp9, s62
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
        s_add_u32 s8, s8, s64
        s_addc_u32 s9, s9, s65
        s_add_u32 s10, s10, s78
        s_add_u32 s13, s13, s86
        s_add_u32 s25, s25, s88
.Lunfolded:
        // the query: its row of the run and its head
        v_mov_b32 v4, s14
        v_cvt_f32_u32 v5, s11
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s11, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, s11
        v_mov_b32 v4, s11
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s15, v5
        v_readfirstlane_b32 s16, v6
        // the slices its row reaches: (first + row + slice) >> shift
        s_lshl_b32 s26, 1, s25
        s_add_u32 s17, s10, s15
        s_add_u32 s17, s17, s26
        s_lshr_b32 s17, s17, s25
        // the query's place in the partials, and the stride from one slice to the next
        s_add_u32 s18, s13, s14
        s_lshl_b32 s19, s12, 3
        s_lshl_b32 s20, s12, 9
        // the largest maximum, in slice order
        s_lshl_b32 s21, s18, 3
        v_mov_b32 v1, s21
        v_mov_b32 v2, 0xff800000
        s_mov_b32 s22, 0
        // 8 slices at a time while 8 remain: every load issued, then each slice folded
        // in ascending order once its own loads have landed
.Lmax_ahead:
        s_add_u32 s28, s22, 8
        s_cmp_gt_u32 s28, s17
        s_cbranch_scc1 .Lmax
        v_mov_b32 v12, v1
        v_add_u32 v13, s19, v12
        v_add_u32 v14, s19, v13
        v_add_u32 v15, s19, v14
        v_add_u32 v16, s19, v15
        v_add_u32 v17, s19, v16
        v_add_u32 v18, s19, v17
        v_add_u32 v19, s19, v18
        v_add_u32 v20, s19, v19
        global_load_dword v21, v12, s[6:7]
        global_load_dword v22, v13, s[6:7]
        global_load_dword v23, v14, s[6:7]
        global_load_dword v24, v15, s[6:7]
        global_load_dword v25, v16, s[6:7]
        global_load_dword v26, v17, s[6:7]
        global_load_dword v27, v18, s[6:7]
        global_load_dword v28, v19, s[6:7]
        s_wait_loadcnt 0x7
        v_max_f32 v2, v2, v21
        s_wait_loadcnt 0x6
        v_max_f32 v2, v2, v22
        s_wait_loadcnt 0x5
        v_max_f32 v2, v2, v23
        s_wait_loadcnt 0x4
        v_max_f32 v2, v2, v24
        s_wait_loadcnt 0x3
        v_max_f32 v2, v2, v25
        s_wait_loadcnt 0x2
        v_max_f32 v2, v2, v26
        s_wait_loadcnt 0x1
        v_max_f32 v2, v2, v27
        s_wait_loadcnt 0x0
        v_max_f32 v2, v2, v28
        v_mov_b32 v1, v20
        s_mov_b32 s22, s28
        s_branch .Lmax_ahead
        // the rest one at a time, in the first slot
.Lmax:
        s_cmp_ge_u32 s22, s17
        s_cbranch_scc1 .Lmax_done
        global_load_dword v21, v1, s[6:7]
        s_wait_loadcnt 0x0
        v_max_f32 v2, v2, v21
        v_add_u32 v1, s19, v1
        s_add_u32 s22, s22, 1
        s_branch .Lmax
.Lmax_done:
        // each slice's weight times its total, and its record, summed in slice order
        v_mov_b32 v1, s21
        s_lshl_b32 s23, s18, 9
        v_lshlrev_b32 v4, 1, v0
        v_add_u32 v4, s23, v4
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0
        s_mov_b32 s22, 0
        // 8 slices at a time while 8 remain: every load issued, then each slice folded
        // in ascending order once its own loads have landed
.Lfold_ahead:
        s_wait_alu 0xfffe
        s_add_u32 s28, s22, 8
        s_cmp_gt_u32 s28, s17
        s_cbranch_scc1 .Lfold
        v_mov_b32 v12, v1
        v_add_u32 v13, s19, v12
        v_add_u32 v14, s19, v13
        v_add_u32 v15, s19, v14
        v_add_u32 v16, s19, v15
        v_add_u32 v17, s19, v16
        v_add_u32 v18, s19, v17
        v_add_u32 v19, s19, v18
        v_add_u32 v20, s19, v19
        v_mov_b32 v21, v4
        v_add_u32 v22, s20, v21
        v_add_u32 v23, s20, v22
        v_add_u32 v24, s20, v23
        v_add_u32 v25, s20, v24
        v_add_u32 v26, s20, v25
        v_add_u32 v27, s20, v26
        v_add_u32 v28, s20, v27
        v_add_u32 v29, s20, v28
        global_load_dwordx2 v[30:31], v12, s[6:7]
        global_load_u16 v46, v21, s[4:5]
        global_load_dwordx2 v[32:33], v13, s[6:7]
        global_load_u16 v47, v22, s[4:5]
        global_load_dwordx2 v[34:35], v14, s[6:7]
        global_load_u16 v48, v23, s[4:5]
        global_load_dwordx2 v[36:37], v15, s[6:7]
        global_load_u16 v49, v24, s[4:5]
        global_load_dwordx2 v[38:39], v16, s[6:7]
        global_load_u16 v50, v25, s[4:5]
        global_load_dwordx2 v[40:41], v17, s[6:7]
        global_load_u16 v51, v26, s[4:5]
        global_load_dwordx2 v[42:43], v18, s[6:7]
        global_load_u16 v52, v27, s[4:5]
        global_load_dwordx2 v[44:45], v19, s[6:7]
        global_load_u16 v53, v28, s[4:5]
        s_wait_loadcnt 0xe
        v_sub_f32 v11, v30, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v31
        v_cvt_f32_f16 v46, v46
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v46
        s_wait_loadcnt 0xc
        v_sub_f32 v11, v32, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v33
        v_cvt_f32_f16 v47, v47
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v47
        s_wait_loadcnt 0xa
        v_sub_f32 v11, v34, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v35
        v_cvt_f32_f16 v48, v48
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v48
        s_wait_loadcnt 0x8
        v_sub_f32 v11, v36, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v37
        v_cvt_f32_f16 v49, v49
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v49
        s_wait_loadcnt 0x6
        v_sub_f32 v11, v38, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v39
        v_cvt_f32_f16 v50, v50
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v50
        s_wait_loadcnt 0x4
        v_sub_f32 v11, v40, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v41
        v_cvt_f32_f16 v51, v51
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v51
        s_wait_loadcnt 0x2
        v_sub_f32 v11, v42, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v43
        v_cvt_f32_f16 v52, v52
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v52
        s_wait_loadcnt 0x0
        v_sub_f32 v11, v44, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v45
        v_cvt_f32_f16 v53, v53
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v53
        v_mov_b32 v1, v20
        v_mov_b32 v4, v29
        s_mov_b32 s22, s28
        s_branch .Lfold_ahead
        // the rest one at a time, in the first slot
.Lfold:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s17
        s_cbranch_scc1 .Lfold_done
        global_load_dwordx2 v[30:31], v1, s[6:7]
        global_load_u16 v46, v4, s[4:5]
        s_wait_loadcnt 0x0
        v_sub_f32 v11, v30, v2
        v_mul_f32 v11, 0x3fb8aa3b, v11
        v_exp_f32 v11, v11
        s_nop 1
        v_mul_f32 v11, v11, v31
        v_cvt_f32_f16 v46, v46
        v_add_f32 v5, v5, v11
        v_fmac_f32 v6, v11, v46
        v_add_u32 v1, s19, v1
        v_add_u32 v4, s20, v4
        s_add_u32 s22, s22, 1
        s_branch .Lfold
.Lfold_done:
        v_rcp_f32 v5, v5
        s_nop 1
        v_mul_f32 v6, v6, v5
        // the answer: row times the row of heads, plus the head, plus the dimension
        s_mul_i32 s24, s15, s11
        s_add_u32 s24, s24, s16
        s_lshl_b32 s24, s24, 10
        v_lshlrev_b32 v7, 2, v0
        v_add_u32 v7, s24, v7
        global_store_dword v7, v6, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
