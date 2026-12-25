// =============================================================================
// File: dspine_resolve_gfx1201_v1.s
// Description: Project-owned gfx1201 DSpine candidate resolve: one wave a row, a lane each of the row's sixteen chosen positions among its slices' candidates, written as the head's row (slice * slice length + the slice's own row).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj dspine_resolve_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] rows out, s[6:7] positions, s[8:9] slice-local rows, s10 per row, s11 slice length
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        s_mov_b32 s12, ttmp9
        // lanes 0..15, a candidate each
        v_cmp_gt_u32 vcc_lo, 16, v0
        s_and_saveexec_b32 s13, vcc_lo
        s_lshl_b32 s14, s12, 4
        v_add_u32 v1, s14, v0
        v_lshlrev_b32 v1, 2, v1
        global_load_dword v2, v1, s[6:7]
        s_wait_loadcnt 0x0
        // the slice-local row at row * per_row + p
        s_mul_i32 s15, s12, s10
        s_wait_alu 0xfffe
        v_add_u32 v3, s15, v2
        v_lshlrev_b32 v3, 2, v3
        global_load_dword v4, v3, s[8:9]
        // its slice's first row: (p / 16) * slice length
        v_lshrrev_b32 v5, 4, v2
        v_mul_lo_u32 v5, v5, s11
        s_wait_loadcnt 0x0
        v_add_u32 v4, v5, v4
        global_store_dword v1, v4, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
