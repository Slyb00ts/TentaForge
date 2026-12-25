// =============================================================================
// File: graph_embedding_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph embedding lookup (Gather-11 on axis 0, profile version 7): int64 indices, a negative one counted once from the end, one outside the table a row of +0.0, one f32 element copied a thread.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_embedding_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] table, s[8:9] ids, s10 count, s11 row
        // s12/s13 row's multiplier and shift, s14 rows
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s16, ttmp9, 8
        v_add_u32 v1, s16, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s17, vcc_lo
        s_cbranch_execz .Ldone
        // v2 = k, the index; v3 = c, the column
        v_lshlrev_b32 v2, 1, v1
        v_mul_hi_u32 v2, v2, s12
        v_lshrrev_b32 v2, s13, v2
        v_mul_lo_u32 v3, v2, s11
        v_sub_nc_u32 v3, v1, v3
        // v[4:5] = the int64 index
        v_lshlrev_b32 v4, 3, v2
        global_load_dwordx2 v[4:5], v4, s[8:9]
        s_wait_loadcnt 0x0
        // a negative index counts once from the end: id + rows, 64 bits
        v_cmp_gt_i32_e64 s18, 0, v5
        v_add_co_u32 v6, vcc_lo, v4, s14
        v_add_co_ci_u32_e32 v7, vcc_lo, 0, v5, vcc_lo
        v_cndmask_b32_e64 v4, v4, v6, s18
        v_cndmask_b32_e64 v5, v5, v7, s18
        // s18 = the lanes whose index is in [0, rows)
        v_cmp_eq_u32_e64 s18, 0, v5
        v_cmp_gt_u32_e32 vcc_lo, s14, v4
        s_and_b32 s18, s18, vcc_lo
        // the element id * row + c, read at offset zero outside the table and replaced by +0.0
        v_mul_lo_u32 v6, v4, s11
        v_add_nc_u32 v6, v6, v3
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v6, 0, v6, s18
        v_lshlrev_b32 v6, 2, v6
        global_load_dword v7, v6, s[6:7]
        s_wait_loadcnt 0x0
        v_cndmask_b32_e64 v7, 0, v7, s18
        v_lshlrev_b32 v1, 2, v1
        global_store_dword v1, v7, s[4:5]
.Ldone:
        s_endpgm
