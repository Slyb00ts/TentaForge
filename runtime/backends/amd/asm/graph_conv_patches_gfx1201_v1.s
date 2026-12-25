// =============================================================================
// File: graph_conv_patches_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph patch matrix of a group-one Conv-11, NCHW f32: lanes are output pixels, one input channel a workgroup row, the kernel rows and columns ascending at their dilated positions, each tap's input value (or +0 in the padding) stored to its patch row (c * kh + i) * kw + j; no arithmetic on the values.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_patches_gfx1201_v1.s
// =============================================================================

        .text
        // the Conv's 144-byte block, the channel tiles set to C (see graph_conv.rs)
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x80
        s_load_dwordx2 s[100:101], s[0:1], 0x88
        s_wait_kmcnt 0x0
        // the workgroup's block, input channel and batch (one group)
        s_lshl_b32 s38, ttmp9, 1
        s_mul_hi_u32 s38, s38, s29
        s_lshr_b32 s38, s38, s30
        s_mul_i32 s39, s38, s28
        s_sub_u32 s39, ttmp9, s39
        s_lshl_b32 s40, s38, 1
        s_mul_hi_u32 s40, s40, s32
        s_lshr_b32 s40, s40, s33
        s_mul_i32 s41, s40, s31
        s_sub_u32 s41, s38, s41
        s_lshl_b32 s42, s40, 1
        s_mul_hi_u32 s42, s42, s35
        s_lshr_b32 s42, s42, s36
        // s47 = (n * C + c): x moves to that input plane
        s_mul_i32 s47, s13, s14
        s_mul_i32 s45, s42, s12
        s_add_u32 s45, s45, s41
        s_mul_i32 s48, s45, s47
        s_lshl_b32 s48, s48, 2
        s_add_u32 s6, s6, s48
        s_addc_u32 s7, s7, 0
        // dst moves to patch row (n * C + c) * kh * kw; a row further is s55 bytes
        s_mul_i32 s53, s24, s25
        s_mul_i32 s49, s18, s19
        s_mul_i32 s48, s45, s49
        s_mul_i32 s48, s48, s53
        s_lshl_b32 s48, s48, 2
        s_add_u32 s4, s4, s48
        s_addc_u32 s5, s5, 0
        s_lshl_b32 s55, s53, 2
        // the pixel this lane writes, and its bound
        s_lshl_b32 s59, s39, 8
        v_add_nc_u32 v1, s59, v0
        v_cmp_gt_u32 vcc_lo, s53, v1
        s_and_saveexec_b32 s98, vcc_lo
        s_cbranch_execz .Ldone
        // oh = pixel / Wo, ow = pixel - oh * Wo; the window starts at o * stride - pad
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s26
        v_lshrrev_b32 v2, s27, v2
        v_mul_lo_u32 v3, v2, s25
        v_sub_nc_u32 v3, v1, v3
        v_mul_lo_u32 v4, v2, s20
        v_subrev_nc_u32 v4, s22, v4
        v_mul_lo_u32 v5, v3, s21
        v_subrev_nc_u32 v5, s23, v5
        v_lshlrev_b32 v27, 2, v1
        // kernel rows, kernel columns ascending: one patch row a tap
        s_mov_b32 s93, 0
.Lrow:
        s_mul_i32 s102, s93, s100
        s_wait_alu 0xfffe
        v_add_nc_u32 v22, s102, v4
        v_cmp_gt_u32_e64 s95, s13, v22
        v_mul_lo_u32 v23, v22, s14
        s_mov_b32 s94, 0
.Lcolumn:
        s_mul_i32 s103, s94, s101
        s_wait_alu 0xfffe
        v_add_nc_u32 v24, s103, v5
        v_cmp_gt_u32 vcc_lo, s14, v24
        s_and_b32 s97, vcc_lo, s95
        v_mov_b32 v26, 0
        s_and_saveexec_b32 s96, s97
        s_cbranch_execz .Ltapped
        v_add_nc_u32 v25, v23, v24
        v_lshlrev_b32 v25, 2, v25
        global_load_dword v26, v25, s[6:7]
.Ltapped:
        s_mov_b32 exec_lo, s96
        s_wait_loadcnt 0x0
        global_store_dword v27, v26, s[4:5]
        s_add_u32 s4, s4, s55
        s_addc_u32 s5, s5, 0
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s19
        s_cbranch_scc1 .Lcolumn
        s_add_u32 s93, s93, 1
        s_cmp_lt_u32 s93, s18
        s_cbranch_scc1 .Lrow
.Ldone:
        s_endpgm
