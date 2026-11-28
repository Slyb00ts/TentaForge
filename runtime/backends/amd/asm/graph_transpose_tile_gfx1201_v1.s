// =============================================================================
// File: graph_transpose_tile_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Transpose of the last two axes, [B, R, C] into [B, C, R], as a tiled copy: a 32 x 32 tile a workgroup of 256 lanes, rows read coalesced into local memory padded to 33 words a row, columns written coalesced as the result's rows; every element moved bit for bit.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_transpose_tile_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s8 R, s9 C, s10 column tiles and s[11:12] its divisor, s13 row tiles and s[14:15] its divisor
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx8 s[8:15], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // the workgroup's column tile s27, row tile s19 and batch s18
        s_lshl_b32 s26, ttmp9, 1
        s_mul_hi_u32 s26, s26, s11
        s_lshr_b32 s26, s26, s12
        s_mul_i32 s27, s26, s10
        s_sub_u32 s27, ttmp9, s27
        s_lshl_b32 s18, s26, 1
        s_mul_hi_u32 s18, s18, s14
        s_lshr_b32 s18, s18, s15
        s_mul_i32 s19, s18, s13
        s_sub_u32 s19, s26, s19
        // s20 = r0, s21 = c0, s23 = the batch's first element b * R * C
        s_mul_i32 s20, s19, 32
        s_mul_i32 s21, s27, 32
        s_mul_i32 s22, s8, s9
        s_mul_i32 s23, s18, s22
        // v1 = tx (lane & 31), v2 = ty (lane >> 5)
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        // the tile's rows: row r0 + ty + 8k, column c0 + tx, read where inside
        v_add_nc_u32 v3, s21, v1
        v_cmp_gt_u32_e64 s24, s9, v3
        v_add_nc_u32 v4, 0, v2
        v_add_nc_u32 v4, s20, v4
        v_cmp_gt_u32_e64 vcc_lo, s8, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s9
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v10, v5, s[6:7]
        s_mov_b32 exec_lo, s25
        v_add_nc_u32 v4, 8, v2
        v_add_nc_u32 v4, s20, v4
        v_cmp_gt_u32_e64 vcc_lo, s8, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s9
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v11, v5, s[6:7]
        s_mov_b32 exec_lo, s25
        v_add_nc_u32 v4, 16, v2
        v_add_nc_u32 v4, s20, v4
        v_cmp_gt_u32_e64 vcc_lo, s8, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s9
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v12, v5, s[6:7]
        s_mov_b32 exec_lo, s25
        v_add_nc_u32 v4, 24, v2
        v_add_nc_u32 v4, s20, v4
        v_cmp_gt_u32_e64 vcc_lo, s8, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s9
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v13, v5, s[6:7]
        s_mov_b32 exec_lo, s25
        // into local memory: element (ty + 8k, tx) at ((ty + 8k) * 33 + tx) * 4
        v_mul_u32_u24 v6, 33, v2
        v_add_nc_u32 v6, v6, v1
        v_lshlrev_b32 v6, 2, v6
        s_wait_loadcnt 0x0
        ds_store_b32 v6, v10 offset:0
        ds_store_b32 v6, v11 offset:1056
        ds_store_b32 v6, v12 offset:2112
        ds_store_b32 v6, v13 offset:3168
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the tile's columns: input column c0 + ty + 8k is the result's row, its rows r0 + tx the columns
        v_mul_u32_u24 v7, 33, v1
        v_add_nc_u32 v7, v7, v2
        v_lshlrev_b32 v7, 2, v7
        ds_load_b32 v14, v7 offset:0
        ds_load_b32 v15, v7 offset:32
        ds_load_b32 v16, v7 offset:64
        ds_load_b32 v17, v7 offset:96
        v_add_nc_u32 v3, s20, v1
        v_cmp_gt_u32_e64 s24, s8, v3
        s_wait_dscnt 0x0
        v_add_nc_u32 v4, 0, v2
        v_add_nc_u32 v4, s21, v4
        v_cmp_gt_u32_e64 vcc_lo, s9, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s8
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v14, s[4:5]
        s_mov_b32 exec_lo, s25
        v_add_nc_u32 v4, 8, v2
        v_add_nc_u32 v4, s21, v4
        v_cmp_gt_u32_e64 vcc_lo, s9, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s8
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v15, s[4:5]
        s_mov_b32 exec_lo, s25
        v_add_nc_u32 v4, 16, v2
        v_add_nc_u32 v4, s21, v4
        v_cmp_gt_u32_e64 vcc_lo, s9, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s8
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v16, s[4:5]
        s_mov_b32 exec_lo, s25
        v_add_nc_u32 v4, 24, v2
        v_add_nc_u32 v4, s21, v4
        v_cmp_gt_u32_e64 vcc_lo, s9, v4
        s_and_b32 vcc_lo, vcc_lo, s24
        s_and_saveexec_b32 s25, vcc_lo
        v_mul_lo_u32 v5, v4, s8
        v_add3_u32 v5, v5, v3, s23
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v17, s[4:5]
        s_mov_b32 exec_lo, s25
        s_endpgm
