// =============================================================================
// File: silu_half_gfx1201_v1.s
// Description: Project-owned gfx1201 gated activation that writes the lane-major half-precision tile the matrix kernels read, instead of a single-precision vector a separate pass then converts. A workgroup covers one group of sixteen tokens over one slice of the feed-forward width, and each thread owns the sixteen bytes one lane reads, so the store is 512 contiguous bytes and the conversion pass disappears. The slice exists because the grid was the group count alone: a batched decode step of a few requests is one group, which is one workgroup on a sixty-four compute-unit board walking fourteen thousand columns.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj silu_half_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x20
        s_load_dword s13, s[0:1], 0x24
        s_load_dword s14, s[0:1], 0x28
        s_load_dword s15, s[0:1], 0x2c
        s_load_dword s17, s[0:1], 0x30
        s_waitcnt lgkmcnt(0)
        // The identifier carries the token group above the slice of the width, and `s13` is what one
        // slice walks, so the two multiply back to the whole width however the grid is cut.
        s_lshl_b32 s18, 1, s17
        s_add_u32 s18, s18, -1
        v_mov_b32 v40, ttmp9
        v_lshrrev_b32 v41, s17, v40
        v_and_b32 v42, s18, v40
        v_mul_lo_u32 v43, s13, v42
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_lshl_add_u32 v5, v41, 4, v3
        v_mul_lo_u32 v5, s12, v5
        v_lshlrev_b32 v6, 4, v2
        v_add_u32 v5, v6, v5
        v_lshlrev_b32 v6, 3, v4
        v_add_u32 v5, v6, v5
        v_lshlrev_b32 v5, 2, v5
        v_lshlrev_b32 v6, 9, v43
        v_add_u32 v5, v6, v5
        v_mul_lo_u32 v7, s14, v41
        v_lshlrev_b32 v8, 9, v2
        v_add_u32 v7, v8, v7
        v_lshlrev_b32 v8, 4, v1
        v_add_u32 v7, v8, v7
        v_lshlrev_b32 v8, 12, v43
        v_add_u32 v7, v8, v7
        s_mov_b32 s16, 0
.Lstep:
        global_load_dwordx4 v[10:13], v5, s[6:7]
        global_load_dwordx4 v[14:17], v5, s[6:7] offset:16
        global_load_dwordx4 v[30:33], v5, s[8:9]
        global_load_dwordx4 v[34:37], v5, s[8:9] offset:16
        s_waitcnt vmcnt(0)
        // the gate through its own logistic, times the up projection, in one run so the
        // exponentials sit together
        v_mul_f32 v18, v10, s10
        v_mul_f32 v19, v11, s10
        v_mul_f32 v20, v12, s10
        v_mul_f32 v21, v13, s10
        v_mul_f32 v22, v14, s10
        v_mul_f32 v23, v15, s10
        v_mul_f32 v24, v16, s10
        v_mul_f32 v25, v17, s10
        v_exp_f32 v18, v18
        v_exp_f32 v19, v19
        v_exp_f32 v20, v20
        v_exp_f32 v21, v21
        v_exp_f32 v22, v22
        v_exp_f32 v23, v23
        v_exp_f32 v24, v24
        v_exp_f32 v25, v25
        v_add_f32 v18, s11, v18
        v_add_f32 v19, s11, v19
        v_add_f32 v20, s11, v20
        v_add_f32 v21, s11, v21
        v_add_f32 v22, s11, v22
        v_add_f32 v23, s11, v23
        v_add_f32 v24, s11, v24
        v_add_f32 v25, s11, v25
        v_rcp_f32 v18, v18
        v_rcp_f32 v19, v19
        v_rcp_f32 v20, v20
        v_rcp_f32 v21, v21
        v_rcp_f32 v22, v22
        v_rcp_f32 v23, v23
        v_rcp_f32 v24, v24
        v_rcp_f32 v25, v25
        v_mul_f32 v10, v10, v30
        v_mul_f32 v11, v11, v31
        v_mul_f32 v12, v12, v32
        v_mul_f32 v13, v13, v33
        v_mul_f32 v14, v14, v34
        v_mul_f32 v15, v15, v35
        v_mul_f32 v16, v16, v36
        v_mul_f32 v17, v17, v37
        v_mul_f32 v10, v10, v18
        v_mul_f32 v11, v11, v19
        v_mul_f32 v12, v12, v20
        v_mul_f32 v13, v13, v21
        v_mul_f32 v14, v14, v22
        v_mul_f32 v15, v15, v23
        v_mul_f32 v16, v16, v24
        v_mul_f32 v17, v17, v25
        // stored as 0, 2, 1, 3, 4, 6, 5, 7: the order a single mask over a packed-nibble word
        // produces, which is what the matrix kernels consume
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
        s_add_u32 s16, s16, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s13
        s_cbranch_scc1 .Lstep
        s_waitcnt vmcnt(0)
        s_endpgm
