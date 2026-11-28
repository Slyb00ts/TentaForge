// =============================================================================
// File: graph_conv_transpose_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph ConvTranspose-11 with kernel equal to stride, one group and no padding, NCHW f32: one output a thread, one term an input channel accumulated from +0 in ascending order as acc + f32(x * w), then the bias, single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_transpose_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] x, s[8:9] w, s[10:11] bias, s12 count, s13 flags, s14 C
        // s15 H*W, s16 M*kh*kw, s17 C*H*W, s18 W, s19/s20 Wo's divisor, s21 Wo
        // s22/s23 Ho's divisor, s24 Ho, s25/s26 M's, s27 M, s28/s29 kh's, s30 kh
        // s31/s32 kw's divisor, s33 kw
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s36, ttmp9, 8
        v_add_u32 v1, s36, v0
        v_cmp_gt_u32 vcc_lo, s12, v1
        s_and_saveexec_b32 s37, vcc_lo
        s_cbranch_execz .Ldone
        // i = ((n * M + m) * Ho + oh) * Wo + ow
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s19
        v_lshrrev_b32 v2, s20, v2
        v_mul_lo_u32 v3, v2, s21
        v_sub_nc_u32 v3, v1, v3
        v_lshlrev_b32 v4, 1, v2
        v_mul_hi_u32 v4, v4, s22
        v_lshrrev_b32 v4, s23, v4
        v_mul_lo_u32 v5, v4, s24
        v_sub_nc_u32 v5, v2, v5
        v_lshlrev_b32 v6, 1, v4
        v_mul_hi_u32 v6, v6, s25
        v_lshrrev_b32 v6, s26, v6
        v_mul_lo_u32 v7, v6, s27
        v_sub_nc_u32 v7, v4, v7
        // ih = oh / kh, th = oh mod kh; iw = ow / kw, tw = ow mod kw
        v_lshlrev_b32 v8, 1, v5
        v_mul_hi_u32 v8, v8, s28
        v_lshrrev_b32 v8, s29, v8
        v_mul_lo_u32 v9, v8, s30
        v_sub_nc_u32 v9, v5, v9
        v_lshlrev_b32 v10, 1, v3
        v_mul_hi_u32 v10, v10, s31
        v_lshrrev_b32 v10, s32, v10
        v_mul_lo_u32 v11, v10, s33
        v_sub_nc_u32 v11, v3, v11
        // v12 = x[n, 0, ih, iw] = n * C*H*W + ih * W + iw, as bytes
        v_mul_lo_u32 v12, v6, s17
        v_mul_lo_u32 v13, v8, s18
        v_add_nc_u32 v12, v12, v13
        v_add_nc_u32 v12, v12, v10
        v_lshlrev_b32 v12, 2, v12
        // v13 = w[0, m, th, tw] = (m * kh + th) * kw + tw, as bytes
        v_mul_lo_u32 v13, v7, s30
        v_add_nc_u32 v13, v13, v9
        v_mul_lo_u32 v13, v13, s33
        v_add_nc_u32 v13, v13, v11
        v_lshlrev_b32 v13, 2, v13
        // the channel strides in bytes
        s_lshl_b32 s38, s15, 2
        s_lshl_b32 s39, s16, 2
        // acc = +0; c ascending
        v_mov_b32 v14, 0
        s_mov_b32 s40, s14
.Lbatch:
        s_cmp_lt_u32 s40, 4
        s_cbranch_scc1 .Ltail
        global_load_dword v15, v12, s[6:7]
        global_load_dword v16, v13, s[8:9]
        v_add_nc_u32 v12, s38, v12
        v_add_nc_u32 v13, s39, v13
        global_load_dword v17, v12, s[6:7]
        global_load_dword v18, v13, s[8:9]
        v_add_nc_u32 v12, s38, v12
        v_add_nc_u32 v13, s39, v13
        global_load_dword v19, v12, s[6:7]
        global_load_dword v20, v13, s[8:9]
        v_add_nc_u32 v12, s38, v12
        v_add_nc_u32 v13, s39, v13
        global_load_dword v21, v12, s[6:7]
        global_load_dword v22, v13, s[8:9]
        v_add_nc_u32 v12, s38, v12
        v_add_nc_u32 v13, s39, v13
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v15, v15, v16
        v_add_f32 v14, v14, v15
        v_mul_f32 v17, v17, v18
        v_add_f32 v14, v14, v17
        v_mul_f32 v19, v19, v20
        v_add_f32 v14, v14, v19
        v_mul_f32 v21, v21, v22
        v_add_f32 v14, v14, v21
        s_sub_u32 s40, s40, 4
        s_branch .Lbatch
.Ltail:
        s_cmp_eq_u32 s40, 0
        s_cbranch_scc1 .Lbias
        global_load_dword v15, v12, s[6:7]
        global_load_dword v16, v13, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v15, v15, v16
        v_add_f32 v14, v14, v15
        v_add_nc_u32 v12, s38, v12
        v_add_nc_u32 v13, s39, v13
        s_sub_u32 s40, s40, 1
        s_branch .Ltail
.Lbias:
        s_and_b32 s41, s13, 1
        s_cmp_eq_u32 s41, 0
        s_cbranch_scc1 .Lstore
        v_lshlrev_b32 v15, 2, v7
        global_load_dword v16, v15, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v14, v14, v16
.Lstore:
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v14, s[4:5]
.Ldone:
        s_endpgm
