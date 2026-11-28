// =============================================================================
// File: wmma_probe_gfx1201_v1.s
// Description: Single-wave gfx1201 probe executing one v_wmma_i32_16x16x16_iu8 over lane-major operand buffers, used to establish the hardware matrix layout empirically.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj wmma_probe_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v22, v0
        v_lshlrev_b32 v20, 3, v22
        global_load_dwordx2 v[8:9], v20, s[6:7]
        global_load_dwordx2 v[10:11], v20, s[8:9]
        v_mov_b32 v0, 0
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        v_mov_b32 v3, 0
        v_mov_b32 v4, 0
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        s_waitcnt vmcnt(0)
        v_wmma_i32_16x16x16_iu8 v[0:7], v[8:9], v[10:11], v[0:7]
        v_lshlrev_b32 v21, 5, v22
        global_store_dwordx4 v21, v[0:3], s[4:5]
        global_store_dwordx4 v21, v[4:7], s[4:5] offset:16
        s_waitcnt vmcnt(0)
        s_endpgm
