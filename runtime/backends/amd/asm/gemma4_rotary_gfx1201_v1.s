// =============================================================================
// File: gemma4_rotary_gfx1201_v1.s
// Description: Project-owned gfx1201 rotary of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): in place, one lane a pair (i, i + half) of a head, a' = a*c - b*s and b' = b*c + a*s in binary32 with every product and sum rounded once, the cosines and sines read from the host's angle table of the row (tenta_schedule::rotary); the CPU oracle's rotate_halves bit for bit, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_rotary_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] rows, s[6:7] angles, s8 pairs, s9 log2(heads * half), s10 log2(half)
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_lshl_b32 s12, ttmp9, 8
        v_add_nc_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s8, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Lr_end
        // v2 row, v3 the pair's place in its row, v4 head, v5 pair
        v_lshrrev_b32 v2, s9, v1
        s_lshl_b32 s14, 1, s9
        s_sub_u32 s14, s14, 1
        v_and_b32 v3, s14, v1
        v_lshrrev_b32 v4, s10, v3
        s_lshl_b32 s15, 1, s10
        s_sub_u32 s16, s15, 1
        v_and_b32 v5, s16, v3
        // v6: element a = (row << (log2(heads*half) + 1)) + (head << (log2(half) + 1)) + pair, in bytes
        s_add_u32 s17, s9, 1
        s_add_u32 s18, s10, 1
        v_lshlrev_b32 v6, s17, v2
        v_lshlrev_b32 v7, s18, v4
        v_add3_u32 v6, v6, v7, v5
        v_lshlrev_b32 v6, 2, v6
        s_lshl_b32 s19, s15, 2
        v_add_nc_u32 v7, s19, v6
        // v8: the cosine = (row << (log2(half) + 1)) + pair, in bytes; the sine half a row further
        v_lshlrev_b32 v8, s18, v2
        v_add_nc_u32 v8, v8, v5
        v_lshlrev_b32 v8, 2, v8
        v_add_nc_u32 v9, s19, v8
        global_load_dword v10, v6, s[4:5]
        global_load_dword v11, v7, s[4:5]
        global_load_dword v12, v8, s[6:7]
        global_load_dword v13, v9, s[6:7]
        s_wait_loadcnt 0x0
        // a' = a*c - b*s; b' = b*c + a*s
        v_mul_f32 v14, v10, v12
        v_mul_f32 v15, v11, v13
        v_sub_f32 v14, v14, v15
        v_mul_f32 v16, v11, v12
        v_mul_f32 v17, v10, v13
        v_add_f32 v16, v16, v17
        global_store_dword v6, v14, s[4:5]
        global_store_dword v7, v16, s[4:5]
.Lr_end:
        s_endpgm
