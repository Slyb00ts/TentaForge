// =============================================================================
// File: moe_gather_half_gfx1201_v1.s
// Description: Project-owned gfx1201 conversion of the rows a pass's expert tiles name into the lane-major half-precision tile the matrix products read (ADR-0066): PrefillHalf's program, each thread's token row read from the tile's slot (the pair shifted to its source row), a padding slot written as a zero row; every half is the round-to-nearest-even conversion PrefillHalf writes.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj moe_gather_half_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_load_dword s9, s[0:1], 0x14
        s_load_dword s10, s[0:1], 0x18
        s_load_dword s12, s[0:1], 0x1c
        s_load_dwordx2 s[14:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x28
        s_wait_kmcnt 0x0
        s_lshl_b32 s13, 1, s12
        s_add_u32 s13, s13, -1
        v_mov_b32 v40, ttmp9
        v_lshrrev_b32 v41, s12, v40
        v_and_b32 v42, s13, v40
        v_mul_lo_u32 v43, s9, v42
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        // this thread's row: the tile's slot, shifted to the source row; s17 = the lanes whose
        // slot holds a pair
        v_lshl_add_u32 v5, v41, 4, v3
        v_lshlrev_b32 v5, 2, v5
        global_load_dword v9, v5, s[14:15]
        s_wait_loadcnt 0x0
        v_cmp_ne_u32_e64 s17, -1, v9
        v_lshrrev_b32 v9, s16, v9
        v_cndmask_b32_e64 v9, 0, v9, s17
        v_mul_lo_u32 v5, s8, v9
        v_lshlrev_b32 v6, 4, v2
        v_add_u32 v5, v6, v5
        v_lshlrev_b32 v6, 3, v4
        v_add_u32 v5, v6, v5
        v_lshlrev_b32 v5, 2, v5
        v_lshlrev_b32 v6, 9, v43
        v_add_u32 v5, v6, v5
        v_mul_lo_u32 v7, s10, v41
        v_lshlrev_b32 v8, 9, v2
        v_add_u32 v7, v8, v7
        v_lshlrev_b32 v8, 4, v1
        v_add_u32 v7, v8, v7
        v_lshlrev_b32 v8, 12, v43
        v_add_u32 v7, v8, v7
        s_mov_b32 s11, 0
.Lstep:
        global_load_dwordx4 v[10:13], v5, s[6:7]
        global_load_dwordx4 v[14:17], v5, s[6:7] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // PrefillHalf's order within a lane: 0, 2, 1, 3, 4, 6, 5, 7
        v_cvt_f16_f32 v18, v10
        v_cvt_f16_f32 v19, v12
        v_cvt_f16_f32 v20, v11
        v_cvt_f16_f32 v21, v13
        v_cvt_f16_f32 v22, v14
        v_cvt_f16_f32 v23, v16
        v_cvt_f16_f32 v24, v15
        v_cvt_f16_f32 v25, v17
        v_pack_b32_f16 v26, v18, v19
        v_pack_b32_f16 v27, v20, v21
        v_pack_b32_f16 v28, v22, v23
        v_pack_b32_f16 v29, v24, v25
        // a padding row is zero
        v_cndmask_b32_e64 v26, 0, v26, s17
        v_cndmask_b32_e64 v27, 0, v27, s17
        v_cndmask_b32_e64 v28, 0, v28, s17
        v_cndmask_b32_e64 v29, 0, v29, s17
        global_store_dwordx4 v7, v[26:29], s[4:5]
        v_add_u32 v5, 0x200, v5
        v_add_u32 v7, 0x1000, v7
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s11, s9
        s_cbranch_scc1 .Lstep
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
