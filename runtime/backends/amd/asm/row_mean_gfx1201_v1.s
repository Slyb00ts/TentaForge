// =============================================================================
// File: row_mean_gfx1201_v1.s
// Description: Project-owned gfx1201 column-wise mean of a run of rows: one thread a column sums the run in row order and multiplies by one over its length, which the host passes. Two hundred and fifty-six columns a workgroup.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj row_mean_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s12, ttmp9, 8
        v_add_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Ldone
        v_mov_b32 v2, 0
        v_lshlrev_b32 v3, 2, v1
        s_lshl_b32 s14, s8, 2
        s_mov_b32 s15, 0
.Lrow:
        global_load_dword v4, v3, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v2, v2, v4
        v_add_u32 v3, s14, v3
        s_add_u32 s15, s15, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s15, s9
        s_cbranch_scc1 .Lrow
        v_mul_f32 v2, s10, v2
        v_lshlrev_b32 v3, 2, v1
        global_store_dword v3, v2, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s13
        s_endpgm
