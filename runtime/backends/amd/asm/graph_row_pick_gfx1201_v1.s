// =============================================================================
// File: graph_row_pick_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph ArgMax-11 and ReduceMax-11 over the last axis, f32: one wave a row, each lane keeps the first largest of its elements (a NaN never wins), the lanes folded in order with ties to the lowest index; the token as int64 or the value as f32 by a mode word.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_row_pick_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] src, s8 rows, s9 n, s10 mode
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // s12 = this wave's row: the workgroup's first row, then the wave
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s12, v1
        s_lshl_b32 s13, ttmp9, 3
        s_add_u32 s12, s12, s13
        s_cmp_ge_u32 s12, s8
        s_cbranch_scc1 .Ldone
        // v1 = the lane; s[16:17] the row's source
        v_and_b32 v1, 31, v0
        s_mul_i32 s14, s12, s9
        s_lshl_b32 s14, s14, 2
        s_add_u32 s16, s6, s14
        s_addc_u32 s17, s7, 0
        // v3 = the lane's largest, from -inf; v2 = its index, 0xffffffff while none is held
        v_mov_b32 v3, 0xff800000
        v_mov_b32 v2, -1
        s_mov_b32 s20, 0
.Lscan:
        v_add_nc_u32 v4, s20, v1
        v_cmp_gt_u32 vcc_lo, s9, v4
        s_and_saveexec_b32 s21, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dword v5, v4, s[16:17]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_lshrrev_b32 v6, 2, v4
        // replace when greater, or when nothing is held and it is not below (ordered: a NaN is neither)
        v_cmp_gt_f32 vcc_lo, v5, v3
        v_cmp_eq_u32_e64 s26, -1, v2
        v_cmp_ge_f32_e64 s27, v5, v3
        s_and_b32 s26, s26, s27
        s_wait_alu 0xfffe
        s_or_b32 s26, s26, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32 v3, v3, v5, s26
        v_cndmask_b32 v2, v2, v6, s26
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s21
        s_add_u32 s20, s20, 32
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s20, s9
        s_cbranch_scc1 .Lscan
        // the lanes folded in order: s22 = the value, s23 = the index
        v_readlane_b32 s22, v3, 0
        v_readlane_b32 s23, v2, 0
        s_mov_b32 s24, 1
.Lfold:
        v_readlane_b32 s25, v3, s24
        v_readlane_b32 s28, v2, s24
        s_wait_alu 0xf1ff
        v_cmp_gt_f32_e64 s26, s25, s22
        v_cmp_eq_f32_e64 s27, s25, s22
        s_cmp_lg_u32 s26, 0
        s_cselect_b32 s29, 1, 0
        s_cmp_lg_u32 s27, 0
        s_cselect_b32 s30, 1, 0
        s_cmp_lt_u32 s28, s23
        s_cselect_b32 s31, 1, 0
        s_and_b32 s30, s30, s31
        s_or_b32 s29, s29, s30
        s_cmp_lg_u32 s29, 0
        s_cselect_b32 s22, s25, s22
        s_cselect_b32 s23, s28, s23
        s_add_u32 s24, s24, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s24, 32
        s_cbranch_scc1 .Lfold
        // the result of row s12: the value (4 bytes) or the token as int64 (8 bytes)
        s_cmp_eq_u32 s10, 0
        s_cbranch_scc1 .Ltoken
        s_lshl_b32 s14, s12, 2
        v_mov_b32 v7, s14
        v_mov_b32 v8, s22
        global_store_dword v7, v8, s[4:5]
        s_branch .Ldone
.Ltoken:
        s_lshl_b32 s14, s12, 3
        v_mov_b32 v7, s14
        v_mov_b32 v8, s23
        v_mov_b32 v9, 0
        // two dword stores: a port may start at any multiple of four bytes
        global_store_dword v7, v8, s[4:5]
        global_store_dword v7, v9, s[4:5] offset:4
.Ldone:
        s_endpgm
