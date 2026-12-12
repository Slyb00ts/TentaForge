// =============================================================================
// File: copy_columns_gfx1201_v1.s
// Description: Project-owned gfx1201 column copy: a workgroup a row, a thread a dwordx4 quad of the row's window, the source and destination rows at strides of their own, so a tensor group's card takes its heads' columns of a whole row compact.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj copy_columns_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] destination, s[6:7] source, s8 quads a row, s9 source row bytes, s10 destination row bytes
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        // the workgroup identifier this dispatch put in ttmp9: the row
        s_mov_b32 s12, ttmp9
        v_cmp_gt_u32 vcc_lo, s8, v0
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Ldone
        s_mul_i32 s14, s12, s9
        s_mul_i32 s15, s12, s10
        v_lshlrev_b32 v1, 4, v0
        v_add_u32 v2, s14, v1
        v_add_u32 v3, s15, v1
        global_load_dwordx4 v[4:7], v2, s[6:7]
        s_wait_loadcnt 0x0
        global_store_dwordx4 v3, v[4:7], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
