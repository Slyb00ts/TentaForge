// =============================================================================
// File: graph_maxpool_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph MaxPool-11, NCHW f32: one output a thread, the window scanned row-major with padding skipped, the maximum kept by compare-and-select (NaN sticky, first of equal values wins), single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_maxpool_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s8 count, s9 H, s10 W, s11 Ho, s12 Wo
        // s13/s14 Wo's divisor, s15/s16 Ho's divisor, s17 kh, s18 kw, s19 sh
        // s20 sw, s21 pt, s22 pl, s23 the average's divisor (zero: MaxPool)
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s24, ttmp9, 8
        v_add_u32 v1, s24, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s25, vcc_lo
        s_cbranch_execz .Ldone
        // v2 = i / Wo, v3 = ow; v4 = plane, v5 = oh
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s13
        v_lshrrev_b32 v2, s14, v2
        v_mul_lo_u32 v3, v2, s12
        v_sub_u32 v3, v1, v3
        v_lshlrev_b32 v4, 1, v2
        v_mul_hi_u32 v4, v4, s15
        v_lshrrev_b32 v4, s16, v4
        v_mul_lo_u32 v5, v4, s11
        v_sub_u32 v5, v2, v5
        // the window's first row and column, signed: o * stride - pad
        v_mul_lo_u32 v6, v5, s19
        v_subrev_nc_u32 v6, s21, v6
        v_mul_lo_u32 v7, v3, s20
        v_subrev_nc_u32 v7, s22, v7
        // v8 = the plane's first element
        s_mul_i32 s26, s9, s10
        v_mul_lo_u32 v8, v4, s26
        // m = -inf (MaxPool) or the sum = +0 (AveragePool)
        v_mov_b32 v9, 0xff800000
        s_cmp_lg_u32 s23, 0
        s_cbranch_scc0 .Lstart
        v_mov_b32 v9, 0
.Lstart:
        s_mov_b32 s27, 0
.Lrow:
        // a row in the padding is skipped: the unsigned compare also catches a negative row
        s_wait_alu 0xfffe
        v_add_nc_u32 v10, s27, v6
        v_cmp_gt_u32 vcc_lo, s9, v10
        s_and_saveexec_b32 s28, vcc_lo
        s_cbranch_execz .Lrow_next
        v_mul_lo_u32 v11, v10, s10
        v_add_nc_u32 v11, v11, v8
        s_mov_b32 s29, 0
.Lcolumn:
        s_wait_alu 0xfffe
        v_add_nc_u32 v12, s29, v7
        v_cmp_gt_u32 vcc_lo, s10, v12
        s_and_saveexec_b32 s30, vcc_lo
        s_cbranch_execz .Lcolumn_next
        v_add_nc_u32 v13, v11, v12
        v_lshlrev_b32 v13, 2, v13
        global_load_dword v14, v13, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_lg_u32 s23, 0
        s_cbranch_scc1 .Laverage
        // m = v > m ? v : m; then m = isnan(v) ? v : m
        v_cmp_gt_f32 vcc_lo, v14, v9
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v14, vcc_lo
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v9, v9, v14, vcc_lo
        s_branch .Lcolumn_next
.Laverage:
        // AveragePool: sum = sum + v, rounded
        v_add_f32 v9, v9, v14
.Lcolumn_next:
        s_mov_b32 exec_lo, s30
        s_add_co_u32 s29, s29, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s29, s18
        s_cbranch_scc1 .Lcolumn
.Lrow_next:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s28
        s_add_co_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s17
        s_cbranch_scc1 .Lrow
        // AveragePool: the mean, one correctly rounded division by f32(kh * kw)
        s_cmp_lg_u32 s23, 0
        s_cbranch_scc0 .Lstore
        v_mov_b32 v15, s23
        v_div_scale_f32 v16, null, v15, v15, v9
        v_rcp_f32 v17, v16
        v_xor_b32 v16, 0x80000000, v16
        v_fma_f32 v18, v16, v17, 1.0
        v_fmac_f32 v17, v18, v17
        v_div_scale_f32 v18, vcc_lo, v9, v15, v9
        v_mul_f32 v19, v18, v17
        v_fma_f32 v20, v16, v19, v18
        v_fmac_f32 v19, v20, v17
        v_fmac_f32 v18, v16, v19
        s_wait_alu 0xfffd
        v_div_fmas_f32 v16, v18, v17, v19
        v_div_fixup_f32 v9, v16, v15, v9
.Lstore:
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v9, s[4:5]
.Ldone:
        s_endpgm
