// =============================================================================
// File: prefill_half_gfx1201_v1.s
// Description: Project-owned gfx1201 conversion of an activation matrix into the lane-major half-precision tile both matrix kernels read. A workgroup covers one group of sixteen tokens over one slice of the contraction; each thread owns the sixteen bytes one lane reads for one contraction step, so every store is 512 contiguous bytes. The slice exists because the grid was the group count alone: a batched decode step of a few requests is one group, which is one workgroup on a sixty-four compute-unit board, and `TF-P02-053` measured that at `0.63 ms` of an `11.70 ms` step for work of a few microseconds.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj prefill_half_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dword s8, s[0:1], 0x10
        s_load_dword s9, s[0:1], 0x14
        s_load_dword s10, s[0:1], 0x18
        s_load_dword s12, s[0:1], 0x1c
        s_waitcnt lgkmcnt(0)
        // **The identifier carries the token group above the contraction slice.** The caller says how
        // many slices with a shift, and `s9` is what one of them walks, so the two multiply back to
        // the whole contraction however the grid is cut.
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
        v_lshl_add_u32 v5, v41, 4, v3
        v_mul_lo_u32 v5, s8, v5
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
        s_waitcnt vmcnt(0)
        // Within a lane the eight values are stored as 0, 2, 1, 3, 4, 6, 5, 7: the order a single
        // mask over a packed-nibble word produces, which is what the matrix kernels consume.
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
        global_store_dwordx4 v7, v[26:29], s[4:5]
        v_add_u32 v5, 0x200, v5
        v_add_u32 v7, 0x1000, v7
        s_wait_alu 0xfffe
        s_add_u32 s11, s11, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s11, s9
        s_cbranch_scc1 .Lstep
        s_waitcnt vmcnt(0)
        s_endpgm
