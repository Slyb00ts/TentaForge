// =============================================================================
// File: w4a8_tile_x_gfx1201_v1.s
// Description: Project-owned gfx1201 W4A8 operand layout (ADR-0050 amendment of 2026-11-12, TF-P02-138 F3a): each pair's Q8B32 codes and scales, gathered through the row list, into tiles of 64 pairs in the matrix-unit operand order (a lane's sixteen bytes a token tile, both depth steps); a copy, no arithmetic.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_tile_x_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] row list, s[6:7] row codes, s[8:9] row scales, s[10:11] layout codes,
        // s[12:13] layout scales, s14 K, s15 B, s16 its magic, s17 threads
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_lshl_b32 s20, ttmp9, 8
        v_add_nc_u32 v1, s20, v0
        v_cmp_gt_u32 vcc_lo, s17, v1
        s_and_saveexec_b32 s21, vcc_lo
        s_cbranch_execz .Ltx_end
        // p = id / B, b = id % B
        v_mul_hi_u32 v2, v1, s16
        v_mul_lo_u32 v3, v2, s15
        v_sub_nc_u32 v3, v1, v3
        v_cmp_le_u32 vcc_lo, s15, v3
        v_cndmask_b32_e64 v4, 0, 1, vcc_lo
        v_add_nc_u32 v2, v2, v4
        v_cndmask_b32_e64 v4, 0, s15, vcc_lo
        v_sub_nc_u32 v3, v3, v4
        v_lshlrev_b32 v4, 2, v2
        global_load_dword v5, v4, s[4:5]
        s_wait_loadcnt 0x0
        // the row's codes of block b and its scale
        v_mul_lo_u32 v6, v5, s14
        v_lshl_add_u32 v6, v3, 5, v6
        global_load_dwordx4 v[8:11], v6, s[6:7]
        global_load_dwordx4 v[12:15], v6, s[6:7] offset:16
        v_mul_lo_u32 v7, v5, s15
        v_add_nc_u32 v7, v7, v3
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v16, v7, s[8:9]
        // t B + b, row and tt of the pair
        v_lshrrev_b32 v17, 6, v2
        v_mul_lo_u32 v17, v17, s15
        v_add_nc_u32 v17, v17, v3
        v_and_b32 v18, 15, v2
        v_bfe_u32 v19, v2, 4, 2
        s_wait_loadcnt 0x0
        // scale word ((t B + b) 16 + row) 4 + tt
        v_lshl_add_u32 v20, v17, 4, v18
        v_lshl_add_u32 v20, v20, 2, v19
        v_lshlrev_b32 v20, 2, v20
        global_store_dword v20, v16, s[12:13]
        // codes ((t B + b) 32 + 16 h + row) 64 + 16 tt + 8 s
        v_lshl_add_u32 v21, v17, 5, v18
        v_lshlrev_b32 v21, 6, v21
        v_lshl_add_u32 v21, v19, 4, v21
        global_store_dwordx2 v21, v[8:9], s[10:11] offset:0
        global_store_dwordx2 v21, v[10:11], s[10:11] offset:1024
        global_store_dwordx2 v21, v[12:13], s[10:11] offset:8
        global_store_dwordx2 v21, v[14:15], s[10:11] offset:1032
.Ltx_end:
        s_endpgm
