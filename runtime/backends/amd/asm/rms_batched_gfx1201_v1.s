// =============================================================================
// File: rms_batched_gfx1201_v1.s
// Description: Project-owned gfx1201 batched RMS normalization with the residual add and the half-precision tiling both folded in. One workgroup of 512 threads per token over a 4096-wide hidden state, reducing through DPP and a single barrier; a thread owns eight consecutive columns, which is one lane-major tile slot, so the matrix kernels' operand is written here rather than by a pass of its own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj rms_batched_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] normalized f32, s[6:7] state, s[8:9] weight, s[10:11] residual,
        // s12 1/columns, s13 epsilon, s16 residual scale, s[18:19] the tiled half-precision operand.
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x28
        s_load_dwordx2 s[18:19], s[0:1], 0x30
        s_waitcnt lgkmcnt(0)
        // **Eight consecutive columns to a thread, not eight strided by five hundred and twelve.**
        // The strided form read and wrote in single dwords and, more to the point, spread a thread's
        // eight values across eight tile slots. Consecutive means two loads of sixteen bytes, two
        // stores of sixteen, and one store of the tile: a thread's eight values *are* a slot.
        v_lshlrev_b32 v2, 5, v0
        v_lshl_add_u32 v1, ttmp9, 14, v2
        global_load_dwordx4 v[4:7], v1, s[6:7]
        global_load_dwordx4 v[8:11], v1, s[6:7] offset:16
        // **The residual, added here rather than in a dispatch of its own.** A step of this model is
        // several hundred packets and a packet that carries the barrier bit waits for every wave of
        // the one before it to retire; `TF-P02-053` priced that bit at `4.14 ms` of a `13.03 ms`
        // batched step. The add read the state, wrote it, and this kernel then read it again — two
        // passes and two packets for one sum. `s16` is `1.0` where a residual is owed and `0.0` for
        // the one normalization of a plan that has none, so no buffer of zeroes is needed.
        global_load_dwordx4 v[12:15], v1, s[10:11]
        global_load_dwordx4 v[16:19], v1, s[10:11] offset:16
        s_waitcnt vmcnt(0)
        v_fmac_f32 v4, s16, v12
        v_fmac_f32 v5, s16, v13
        v_fmac_f32 v6, s16, v14
        v_fmac_f32 v7, s16, v15
        v_fmac_f32 v8, s16, v16
        v_fmac_f32 v9, s16, v17
        v_fmac_f32 v10, s16, v18
        v_fmac_f32 v11, s16, v19
        global_store_dwordx4 v1, v[4:7], s[6:7]
        global_store_dwordx4 v1, v[8:11], s[6:7] offset:16
        v_mul_f32 v3, v4, v4
        v_fma_f32 v3, v5, v5, v3
        v_fma_f32 v3, v6, v6, v3
        v_fma_f32 v3, v7, v7, v3
        v_fma_f32 v3, v8, v8, v3
        v_fma_f32 v3, v9, v9, v3
        v_fma_f32 v3, v10, v10, v3
        v_fma_f32 v3, v11, v11, v3
        v_add_f32 v3, v3, v3 row_shr:1 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:2 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:4 bound_ctrl:0
        v_add_f32 v3, v3, v3 row_shr:8 bound_ctrl:0
        v_readlane_b32 s14, v3, 15
        v_mov_b32 v49, s14
        v_add_f32 v3, v3, v49
        v_lshrrev_b32 v50, 5, v0
        v_and_b32 v51, 31, v0
        v_lshlrev_b32 v52, 2, v50
        v_cmp_eq_u32_e32 vcc_lo, 31, v51
        s_and_saveexec_b32 s20, vcc_lo
        ds_store_b32 v52, v3
        s_mov_b32 exec_lo, s20
        s_waitcnt lgkmcnt(0)
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_and_b32 v53, 15, v51
        v_lshlrev_b32 v53, 2, v53
        ds_load_b32 v54, v53
        s_waitcnt lgkmcnt(0)
        v_add_f32 v54, v54, v54 row_shr:1 bound_ctrl:0
        v_add_f32 v54, v54, v54 row_shr:2 bound_ctrl:0
        v_add_f32 v54, v54, v54 row_shr:4 bound_ctrl:0
        v_add_f32 v54, v54, v54 row_shr:8 bound_ctrl:0
        v_readlane_b32 s15, v54, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v55, s15
        v_mul_f32 v55, s12, v55
        v_add_f32 v55, s13, v55
        v_rsq_f32 v55, v55
        // The state was read once, summed and stored; it is still in `v4`..`v11`, so the reads that
        // used to stand here read a line this workgroup had just written.
        global_load_dwordx4 v[20:23], v2, s[8:9]
        global_load_dwordx4 v[24:27], v2, s[8:9] offset:16
        s_waitcnt vmcnt(0)
        v_mul_f32 v28, v4, v55
        v_mul_f32 v28, v28, v20
        v_mul_f32 v29, v5, v55
        v_mul_f32 v29, v29, v21
        v_mul_f32 v30, v6, v55
        v_mul_f32 v30, v30, v22
        v_mul_f32 v31, v7, v55
        v_mul_f32 v31, v31, v23
        v_mul_f32 v32, v8, v55
        v_mul_f32 v32, v32, v24
        v_mul_f32 v33, v9, v55
        v_mul_f32 v33, v33, v25
        v_mul_f32 v34, v10, v55
        v_mul_f32 v34, v34, v26
        v_mul_f32 v35, v11, v55
        v_mul_f32 v35, v35, v27
        global_store_dwordx4 v1, v[28:31], s[4:5]
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:16
        // **The lane-major tile, written from the values that are already here.**
        //
        // A tile holds sixteen tokens; this workgroup is one of them, so its slot inside the group
        // is the token index and the group is the token above it. A thread's eight columns give
        // `c/128`, `(c%128)/16` and `(c%16)/8` directly from its own identifier, which is the same
        // decomposition `prefill_half_gfx1201_v1.s` makes from a lane — the two write one layout and
        // it is derived the same way in both.
        v_lshrrev_b32 v56, 4, v0
        v_lshlrev_b32 v56, 12, v56
        v_lshrrev_b32 v57, 1, v0
        v_and_b32 v57, 7, v57
        v_lshlrev_b32 v57, 9, v57
        v_add_u32 v56, v57, v56
        v_and_b32 v57, 1, v0
        v_lshlrev_b32 v57, 8, v57
        v_add_u32 v56, v57, v56
        v_mov_b32 v59, ttmp9
        v_lshrrev_b32 v58, 4, v59
        v_lshlrev_b32 v58, 17, v58
        v_add_u32 v56, v58, v56
        v_and_b32 v58, 15, v59
        v_lshlrev_b32 v58, 4, v58
        v_add_u32 v56, v58, v56
        // Within a lane the eight values are stored as 0, 2, 1, 3, 4, 6, 5, 7: the order a single
        // mask over a packed-nibble word produces, which is what the matrix kernels consume.
        v_cvt_f16_f32 v36, v28
        v_cvt_f16_f32 v37, v30
        v_cvt_f16_f32 v38, v29
        v_cvt_f16_f32 v39, v31
        v_cvt_f16_f32 v40, v32
        v_cvt_f16_f32 v41, v34
        v_cvt_f16_f32 v42, v33
        v_cvt_f16_f32 v43, v35
        v_pack_b32_f16 v44, v36, v37
        v_pack_b32_f16 v45, v38, v39
        v_pack_b32_f16 v46, v40, v41
        v_pack_b32_f16 v47, v42, v43
        global_store_dwordx4 v56, v[44:47], s[18:19]
        s_waitcnt vmcnt(0)
        s_endpgm
