// =============================================================================
// File: graph_resize_linear_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Resize-11 (linear, half_pixel): four taps a result element through the host's row and column tap tables, the two rows summed first, each product and each sum one binary32 operation (no fused multiply-add).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_resize_linear_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s[8:9] taps, s10 count, s11 width
        // s12 width magic, s13 width shift, s14 height, s15 height magic, s16 height shift, s17 plane, s18 columns
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s20, ttmp9, 8
        v_add_u32 v1, s20, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s21, vcc_lo
        s_cbranch_execz .Ldone
        // v2 = the element's row of all rows, v3 = its column
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s12
        v_lshrrev_b32 v2, s13, v2
        v_mul_lo_u32 v3, v2, s11
        v_sub_u32 v3, v1, v3
        // v4 = its plane, v5 = its row of the plane
        v_lshlrev_b32 v4, 1, v2
        v_mul_hi_u32 v4, v4, s15
        v_lshrrev_b32 v4, s16, v4
        v_mul_lo_u32 v5, v4, s14
        v_sub_u32 v5, v2, v5
        // v4 = the plane's first input element
        v_mul_lo_u32 v4, v4, s17
        // the row's entry and the column's: two offsets and two weights each
        v_lshlrev_b32 v5, 4, v5
        v_lshlrev_b32 v3, 4, v3
        v_add_u32 v3, s18, v3
        global_load_dword v6, v5, s[8:9]
        global_load_dword v7, v5, s[8:9] offset:4
        global_load_dword v8, v5, s[8:9] offset:8
        global_load_dword v9, v5, s[8:9] offset:12
        global_load_dword v10, v3, s[8:9]
        global_load_dword v11, v3, s[8:9] offset:4
        global_load_dword v12, v3, s[8:9] offset:8
        global_load_dword v13, v3, s[8:9] offset:12
        s_wait_loadcnt 0x0
        // v6 and v7 the two rows' first elements; v14 a00, v15 a01, v16 a10, v17 a11
        v_add_u32 v6, v6, v4
        v_add_u32 v7, v7, v4
        v_add_u32 v14, v6, v10
        v_lshlrev_b32 v14, 2, v14
        global_load_dword v14, v14, s[6:7]
        v_add_u32 v15, v6, v11
        v_lshlrev_b32 v15, 2, v15
        global_load_dword v15, v15, s[6:7]
        v_add_u32 v16, v7, v10
        v_lshlrev_b32 v16, 2, v16
        global_load_dword v16, v16, s[6:7]
        v_add_u32 v17, v7, v11
        v_lshlrev_b32 v17, 2, v17
        global_load_dword v17, v17, s[6:7]
        s_wait_loadcnt 0x0
        // the upper row, the lower row, then theirs: v8 wy0, v9 wy1, v12 wx0, v13 wx1
        v_mul_f32 v14, v14, v12
        v_mul_f32 v15, v15, v13
        v_add_f32 v14, v14, v15
        v_mul_f32 v16, v16, v12
        v_mul_f32 v17, v17, v13
        v_add_f32 v16, v16, v17
        v_mul_f32 v14, v14, v8
        v_mul_f32 v16, v16, v9
        v_add_f32 v14, v14, v16
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v14, s[4:5]
.Ldone:
        s_endpgm
