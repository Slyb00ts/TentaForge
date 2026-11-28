// =============================================================================
// File: half_flat_gfx1201_v1.s
// Description: gfx1201 conversion of one token into the half-precision vector the single-token matrix products read. Each thread owns the eight values one lane reads for half a contraction step, so the store is sixteen contiguous bytes and the token is held once rather than once per column of a tile.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj half_flat_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_wait_kmcnt 0x0
        v_lshl_add_u32 v1, ttmp9, 8, v0
        v_lshlrev_b32 v2, 3, v1
        // The width need not divide the workgroup, so the tail is masked rather than
        // rounded up into whatever follows the buffer.
        v_cmp_gt_u32 vcc_lo, s8, v2
        s_and_b32 exec_lo, exec_lo, vcc_lo
        s_cbranch_execz .Ldone
        v_lshlrev_b32 v3, 2, v2
        v_lshlrev_b32 v4, 1, v2
        global_load_dwordx4 v[10:13], v3, s[6:7]
        global_load_dwordx4 v[14:17], v3, s[6:7] offset:16
        s_wait_loadcnt 0x0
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
        global_store_dwordx4 v4, v[26:29], s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_endpgm
