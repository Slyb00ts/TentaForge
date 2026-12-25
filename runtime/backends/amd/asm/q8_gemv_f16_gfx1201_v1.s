// =============================================================================
// File: q8_gemv_f16_gfx1201_v1.s
// Description: gfx1201 Q8_0 matrix-vector product for a single token. Sixteen lanes cover one row's step with one sixteen-byte load each, two rows of the group at a time and two of those pairs a wave, a biased byte in the mantissa of a half reads back as 1152 + q exactly, and the partial sums are reduced across the lanes once at the end.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q8_gemv_f16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x30
        // the normalization this product runs at the end of itself: the weight vector, then
        // epsilon and one over the width, where the half form goes, the counter the
        // workgroups announce themselves through and how many of them there are
        s_load_dwordx2 s[28:29], s[0:1], 0x38
        s_load_dwordx2 s[30:31], s[0:1], 0x40
        s_load_dwordx2 s[34:35], s[0:1], 0x48
        s_load_dwordx2 s[36:37], s[0:1], 0x50
        s_load_dword s38, s[0:1], 0x58
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        // Four rows a wave: two pairs, and a pair is the two halves of the wave. Fewer waves
        // over the same plane is fewer launches and one read of the token for twice the
        // weight, and the second pair sits a fixed offset inside the group's own run.
        s_mul_i32 s14, ttmp9, 32
        v_mul_u32_u24 v5, 2, v2
        v_add_u32 v5, v4, v5
        s_mul_i32 s15, s10, 8704
        v_mov_b32 v6, s15
        v_mul_lo_u32 v6, ttmp9, v6
        v_mul_u32_u24 v39, 272, v5
        v_add_u32 v6, v39, v6
        v_add_u32 v5, s14, v5
        // the scale of this lane's sub-block, then its sixteen bytes of the run
        v_and_b32 v7, 14, v3
        v_add_u32 v7, v6, v7
        v_lshlrev_b32 v39, 4, v3
        v_add_u32 v6, 16, v6
        v_add_u32 v6, v39, v6
        // the token, in the order a single mask over a packed word produces
        v_lshlrev_b32 v38, 5, v3
        v_mov_b32 v12, 0x64006400
        v_mov_b32 v13, 0xe480e480
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        // Two steps a turn, both in flight before either is waited on. What is left over
        // when the count is odd runs once at the end.
        s_lshr_b32 s18, s10, 1
        s_mov_b32 s16, 0
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc1 .Ltail
.Lpair:
        global_load_ushort v56, v7, s[6:7] offset:0
        global_load_dwordx4 v[40:43], v6, s[6:7] offset:0
        global_load_ushort v57, v7, s[6:7] offset:544
        global_load_dwordx4 v[44:47], v6, s[6:7] offset:544
        global_load_dwordx4 v[22:25], v38, s[8:9]
        global_load_dwordx4 v[26:29], v38, s[8:9] offset:16
        v_add_u32 v6, 8704, v6
        v_add_u32 v7, 8704, v7
        v_add_u32 v38, 512, v38
        global_load_ushort v58, v7, s[6:7] offset:0
        global_load_dwordx4 v[48:51], v6, s[6:7] offset:0
        global_load_ushort v59, v7, s[6:7] offset:544
        global_load_dwordx4 v[52:55], v6, s[6:7] offset:544
        global_load_dwordx4 v[30:33], v38, s[8:9]
        global_load_dwordx4 v[34:37], v38, s[8:9] offset:16
        v_add_u32 v6, 8704, v6
        v_add_u32 v7, 8704, v7
        v_add_u32 v38, 512, v38
        s_wait_loadcnt 0x4
        // A biased byte placed in the mantissa field of a half with exponent seed
        // 0x6400 reads back as 1024 + b exactly, and the bias itself is 128, so one
        // subtraction of 1152 leaves the stored value. One mask reaches bytes zero and
        // two of a word, so what this produces is the order the token is stored in.
        v_and_or_b32 v14, v40, 0x00ff00ff, v12
        v_lshrrev_b32 v15, 8, v40
        v_and_or_b32 v15, v15, 0x00ff00ff, v12
        v_and_or_b32 v16, v41, 0x00ff00ff, v12
        v_lshrrev_b32 v17, 8, v41
        v_and_or_b32 v17, v17, 0x00ff00ff, v12
        v_and_or_b32 v18, v42, 0x00ff00ff, v12
        v_lshrrev_b32 v19, 8, v42
        v_and_or_b32 v19, v19, 0x00ff00ff, v12
        v_and_or_b32 v20, v43, 0x00ff00ff, v12
        v_lshrrev_b32 v21, 8, v43
        v_and_or_b32 v21, v21, 0x00ff00ff, v12
        v_pk_add_f16 v14, v14, v13
        v_pk_add_f16 v15, v15, v13
        v_pk_add_f16 v16, v16, v13
        v_pk_add_f16 v17, v17, v13
        v_pk_add_f16 v18, v18, v13
        v_pk_add_f16 v19, v19, v13
        v_pk_add_f16 v20, v20, v13
        v_pk_add_f16 v21, v21, v13
        v_mov_b32 v10, 0
        v_dot2_f32_f16 v10, v14, v22, v10
        v_dot2_f32_f16 v10, v15, v23, v10
        v_dot2_f32_f16 v10, v16, v24, v10
        v_dot2_f32_f16 v10, v17, v25, v10
        v_dot2_f32_f16 v10, v18, v26, v10
        v_dot2_f32_f16 v10, v19, v27, v10
        v_dot2_f32_f16 v10, v20, v28, v10
        v_dot2_f32_f16 v10, v21, v29, v10
        // this lane's sixteen elements sit in one sub-block, so one scale covers them
        v_cvt_f32_f16 v56, v56
        v_fmac_f32 v8, v10, v56
        v_and_or_b32 v14, v44, 0x00ff00ff, v12
        v_lshrrev_b32 v15, 8, v44
        v_and_or_b32 v15, v15, 0x00ff00ff, v12
        v_and_or_b32 v16, v45, 0x00ff00ff, v12
        v_lshrrev_b32 v17, 8, v45
        v_and_or_b32 v17, v17, 0x00ff00ff, v12
        v_and_or_b32 v18, v46, 0x00ff00ff, v12
        v_lshrrev_b32 v19, 8, v46
        v_and_or_b32 v19, v19, 0x00ff00ff, v12
        v_and_or_b32 v20, v47, 0x00ff00ff, v12
        v_lshrrev_b32 v21, 8, v47
        v_and_or_b32 v21, v21, 0x00ff00ff, v12
        v_pk_add_f16 v14, v14, v13
        v_pk_add_f16 v15, v15, v13
        v_pk_add_f16 v16, v16, v13
        v_pk_add_f16 v17, v17, v13
        v_pk_add_f16 v18, v18, v13
        v_pk_add_f16 v19, v19, v13
        v_pk_add_f16 v20, v20, v13
        v_pk_add_f16 v21, v21, v13
        v_mov_b32 v11, 0
        v_dot2_f32_f16 v11, v14, v22, v11
        v_dot2_f32_f16 v11, v15, v23, v11
        v_dot2_f32_f16 v11, v16, v24, v11
        v_dot2_f32_f16 v11, v17, v25, v11
        v_dot2_f32_f16 v11, v18, v26, v11
        v_dot2_f32_f16 v11, v19, v27, v11
        v_dot2_f32_f16 v11, v20, v28, v11
        v_dot2_f32_f16 v11, v21, v29, v11
        // this lane's sixteen elements sit in one sub-block, so one scale covers them
        v_cvt_f32_f16 v57, v57
        v_fmac_f32 v9, v11, v57
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // A biased byte placed in the mantissa field of a half with exponent seed
        // 0x6400 reads back as 1024 + b exactly, and the bias itself is 128, so one
        // subtraction of 1152 leaves the stored value. One mask reaches bytes zero and
        // two of a word, so what this produces is the order the token is stored in.
        v_and_or_b32 v14, v48, 0x00ff00ff, v12
        v_lshrrev_b32 v15, 8, v48
        v_and_or_b32 v15, v15, 0x00ff00ff, v12
        v_and_or_b32 v16, v49, 0x00ff00ff, v12
        v_lshrrev_b32 v17, 8, v49
        v_and_or_b32 v17, v17, 0x00ff00ff, v12
        v_and_or_b32 v18, v50, 0x00ff00ff, v12
        v_lshrrev_b32 v19, 8, v50
        v_and_or_b32 v19, v19, 0x00ff00ff, v12
        v_and_or_b32 v20, v51, 0x00ff00ff, v12
        v_lshrrev_b32 v21, 8, v51
        v_and_or_b32 v21, v21, 0x00ff00ff, v12
        v_pk_add_f16 v14, v14, v13
        v_pk_add_f16 v15, v15, v13
        v_pk_add_f16 v16, v16, v13
        v_pk_add_f16 v17, v17, v13
        v_pk_add_f16 v18, v18, v13
        v_pk_add_f16 v19, v19, v13
        v_pk_add_f16 v20, v20, v13
        v_pk_add_f16 v21, v21, v13
        v_mov_b32 v10, 0
        v_dot2_f32_f16 v10, v14, v30, v10
        v_dot2_f32_f16 v10, v15, v31, v10
        v_dot2_f32_f16 v10, v16, v32, v10
        v_dot2_f32_f16 v10, v17, v33, v10
        v_dot2_f32_f16 v10, v18, v34, v10
        v_dot2_f32_f16 v10, v19, v35, v10
        v_dot2_f32_f16 v10, v20, v36, v10
        v_dot2_f32_f16 v10, v21, v37, v10
        // this lane's sixteen elements sit in one sub-block, so one scale covers them
        v_cvt_f32_f16 v58, v58
        v_fmac_f32 v8, v10, v58
        v_and_or_b32 v14, v52, 0x00ff00ff, v12
        v_lshrrev_b32 v15, 8, v52
        v_and_or_b32 v15, v15, 0x00ff00ff, v12
        v_and_or_b32 v16, v53, 0x00ff00ff, v12
        v_lshrrev_b32 v17, 8, v53
        v_and_or_b32 v17, v17, 0x00ff00ff, v12
        v_and_or_b32 v18, v54, 0x00ff00ff, v12
        v_lshrrev_b32 v19, 8, v54
        v_and_or_b32 v19, v19, 0x00ff00ff, v12
        v_and_or_b32 v20, v55, 0x00ff00ff, v12
        v_lshrrev_b32 v21, 8, v55
        v_and_or_b32 v21, v21, 0x00ff00ff, v12
        v_pk_add_f16 v14, v14, v13
        v_pk_add_f16 v15, v15, v13
        v_pk_add_f16 v16, v16, v13
        v_pk_add_f16 v17, v17, v13
        v_pk_add_f16 v18, v18, v13
        v_pk_add_f16 v19, v19, v13
        v_pk_add_f16 v20, v20, v13
        v_pk_add_f16 v21, v21, v13
        v_mov_b32 v11, 0
        v_dot2_f32_f16 v11, v14, v30, v11
        v_dot2_f32_f16 v11, v15, v31, v11
        v_dot2_f32_f16 v11, v16, v32, v11
        v_dot2_f32_f16 v11, v17, v33, v11
        v_dot2_f32_f16 v11, v18, v34, v11
        v_dot2_f32_f16 v11, v19, v35, v11
        v_dot2_f32_f16 v11, v20, v36, v11
        v_dot2_f32_f16 v11, v21, v37, v11
        // this lane's sixteen elements sit in one sub-block, so one scale covers them
        v_cvt_f32_f16 v59, v59
        v_fmac_f32 v9, v11, v59
        s_add_u32 s16, s16, 1
        s_cmp_lt_u32 s16, s18
        s_cbranch_scc1 .Lpair
.Ltail:
        s_and_b32 s19, s10, 1
        s_cmp_eq_u32 s19, 0
        s_cbranch_scc1 .Ldone
        global_load_ushort v56, v7, s[6:7] offset:0
        global_load_dwordx4 v[40:43], v6, s[6:7] offset:0
        global_load_ushort v57, v7, s[6:7] offset:544
        global_load_dwordx4 v[44:47], v6, s[6:7] offset:544
        global_load_dwordx4 v[22:25], v38, s[8:9]
        global_load_dwordx4 v[26:29], v38, s[8:9] offset:16
        v_add_u32 v6, 8704, v6
        v_add_u32 v7, 8704, v7
        v_add_u32 v38, 512, v38
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // A biased byte placed in the mantissa field of a half with exponent seed
        // 0x6400 reads back as 1024 + b exactly, and the bias itself is 128, so one
        // subtraction of 1152 leaves the stored value. One mask reaches bytes zero and
        // two of a word, so what this produces is the order the token is stored in.
        v_and_or_b32 v14, v40, 0x00ff00ff, v12
        v_lshrrev_b32 v15, 8, v40
        v_and_or_b32 v15, v15, 0x00ff00ff, v12
        v_and_or_b32 v16, v41, 0x00ff00ff, v12
        v_lshrrev_b32 v17, 8, v41
        v_and_or_b32 v17, v17, 0x00ff00ff, v12
        v_and_or_b32 v18, v42, 0x00ff00ff, v12
        v_lshrrev_b32 v19, 8, v42
        v_and_or_b32 v19, v19, 0x00ff00ff, v12
        v_and_or_b32 v20, v43, 0x00ff00ff, v12
        v_lshrrev_b32 v21, 8, v43
        v_and_or_b32 v21, v21, 0x00ff00ff, v12
        v_pk_add_f16 v14, v14, v13
        v_pk_add_f16 v15, v15, v13
        v_pk_add_f16 v16, v16, v13
        v_pk_add_f16 v17, v17, v13
        v_pk_add_f16 v18, v18, v13
        v_pk_add_f16 v19, v19, v13
        v_pk_add_f16 v20, v20, v13
        v_pk_add_f16 v21, v21, v13
        v_mov_b32 v10, 0
        v_dot2_f32_f16 v10, v14, v22, v10
        v_dot2_f32_f16 v10, v15, v23, v10
        v_dot2_f32_f16 v10, v16, v24, v10
        v_dot2_f32_f16 v10, v17, v25, v10
        v_dot2_f32_f16 v10, v18, v26, v10
        v_dot2_f32_f16 v10, v19, v27, v10
        v_dot2_f32_f16 v10, v20, v28, v10
        v_dot2_f32_f16 v10, v21, v29, v10
        // this lane's sixteen elements sit in one sub-block, so one scale covers them
        v_cvt_f32_f16 v56, v56
        v_fmac_f32 v8, v10, v56
        v_and_or_b32 v14, v44, 0x00ff00ff, v12
        v_lshrrev_b32 v15, 8, v44
        v_and_or_b32 v15, v15, 0x00ff00ff, v12
        v_and_or_b32 v16, v45, 0x00ff00ff, v12
        v_lshrrev_b32 v17, 8, v45
        v_and_or_b32 v17, v17, 0x00ff00ff, v12
        v_and_or_b32 v18, v46, 0x00ff00ff, v12
        v_lshrrev_b32 v19, 8, v46
        v_and_or_b32 v19, v19, 0x00ff00ff, v12
        v_and_or_b32 v20, v47, 0x00ff00ff, v12
        v_lshrrev_b32 v21, 8, v47
        v_and_or_b32 v21, v21, 0x00ff00ff, v12
        v_pk_add_f16 v14, v14, v13
        v_pk_add_f16 v15, v15, v13
        v_pk_add_f16 v16, v16, v13
        v_pk_add_f16 v17, v17, v13
        v_pk_add_f16 v18, v18, v13
        v_pk_add_f16 v19, v19, v13
        v_pk_add_f16 v20, v20, v13
        v_pk_add_f16 v21, v21, v13
        v_mov_b32 v11, 0
        v_dot2_f32_f16 v11, v14, v22, v11
        v_dot2_f32_f16 v11, v15, v23, v11
        v_dot2_f32_f16 v11, v16, v24, v11
        v_dot2_f32_f16 v11, v17, v25, v11
        v_dot2_f32_f16 v11, v18, v26, v11
        v_dot2_f32_f16 v11, v19, v27, v11
        v_dot2_f32_f16 v11, v20, v28, v11
        v_dot2_f32_f16 v11, v21, v29, v11
        // this lane's sixteen elements sit in one sub-block, so one scale covers them
        v_cvt_f32_f16 v57, v57
        v_fmac_f32 v9, v11, v57
.Ldone:
        v_add_f32_dpp v8, v8, v8 row_shl:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_shl:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_shl:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_shl:1 row_mask:0xf bank_mask:0xf
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v5, 2, v5
        // A residual add is a pass over the same row this store is already touching, so
        // when the caller asks for one it happens here rather than in a dispatch of its own.
        s_cmp_eq_u32 s12, 0
        s_cbranch_scc1 .Lstore0
        global_load_dword v14, v5, s[4:5] offset:0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v8, v14, v8
.Lstore0:
        global_store_dword v5, v8, s[4:5] offset:0
        // every wave of this workgroup has stored its rows before anything else happens
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // Nothing more to do unless the caller asks for the normalization: it passes the
        // weight vector, and a product whose row nobody normalizes passes zero.
        s_mov_b32 exec_lo, -1
        s_cmp_eq_u64 s[28:29], 0
        s_cbranch_scc1 .Lnonorm
        // every wave of the workgroup is past its stores before the workgroup announces it
        s_barrier_signal -1
        s_barrier_wait -1
        // One lane announces the workgroup and learns whether it closed the row. The answer
        // lives in that one lane, so it goes through local memory to the rest of them.
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_mov_b32 s39, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_mov_b32 v1, 0
        v_mov_b32 v2, 1
        global_atomic_add_u32 v3, v1, v2, s[36:37] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_u32 v3, 1, v3
        v_mov_b32 v5, 0
        v_mov_b32 v6, 1
        v_cmp_eq_u32 vcc_lo, s38, v3
        v_cndmask_b32 v5, v5, v6, vcc_lo
        v_mov_b32 v7, 32
        ds_store_b32 v7, v5
        s_mov_b32 exec_lo, s39
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v7, 32
        ds_load_b32 v5, v7
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s41, v5
        s_cmp_eq_u32 s41, 0
        s_cbranch_scc1 .Lnonorm
        // The row is complete and this workgroup is the only one still running on it. What
        // the others wrote reached the level-two cache before their atomic did, so these
        // loads take it from there rather than from a line this workgroup already holds.
        s_mov_b32 s24, s11
        v_lshlrev_b32 v1, 2, v0
        v_mov_b32 v2, 0
        s_mov_b32 s16, 0
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_mov_b32 s22, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        // Pass one: the sum of squares, four elements to a thread, four whole passes over the
        // row in flight at once. This runs at the tail of the product with nothing left to
        // cover its memory latency, so five loads one after another are five round trips —
        // and the registers the contraction used are all dead by now, so the banks are free.
        // The order each thread accumulates in does not change, so neither does the answer.
.Lnormsumwide:
        s_wait_alu 0xfffe
        s_add_u32 s19, s16, 4096
        s_cmp_gt_u32 s19, s24
        s_cbranch_scc1 .Lnormsum
        v_add_u32 v4, s16, v1
        v_add_u32 v4, 0, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[32:35], v4, s[4:5] scope:SCOPE_DEV
        v_add_u32 v4, s16, v1
        v_add_u32 v4, 1024, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[36:39], v4, s[4:5] scope:SCOPE_DEV
        v_add_u32 v4, s16, v1
        v_add_u32 v4, 2048, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[40:43], v4, s[4:5] scope:SCOPE_DEV
        v_add_u32 v4, s16, v1
        v_add_u32 v4, 3072, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[44:47], v4, s[4:5] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v2, v32, v32
        v_fmac_f32 v2, v33, v33
        v_fmac_f32 v2, v34, v34
        v_fmac_f32 v2, v35, v35
        v_fmac_f32 v2, v36, v36
        v_fmac_f32 v2, v37, v37
        v_fmac_f32 v2, v38, v38
        v_fmac_f32 v2, v39, v39
        v_fmac_f32 v2, v40, v40
        v_fmac_f32 v2, v41, v41
        v_fmac_f32 v2, v42, v42
        v_fmac_f32 v2, v43, v43
        v_fmac_f32 v2, v44, v44
        v_fmac_f32 v2, v45, v45
        v_fmac_f32 v2, v46, v46
        v_fmac_f32 v2, v47, v47
        s_add_u32 s16, s16, 4096
        s_branch .Lnormsumwide
        // what the row has left over after those
.Lnormsum:
        s_cmp_ge_u32 s16, s24
        s_cbranch_scc1 .Lnormsumdone
        v_add_u32 v3, s16, v1
        v_cmp_lt_u32 vcc_lo, v3, s24
        s_and_saveexec_b32 s17, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        global_load_dwordx4 v[16:19], v4, s[4:5] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_fmac_f32 v2, v16, v16
        v_fmac_f32 v2, v17, v17
        v_fmac_f32 v2, v18, v18
        v_fmac_f32 v2, v19, v19
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_add_u32 s16, s16, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s24
        s_cbranch_scc1 .Lnormsum
.Lnormsumdone:
        // across the wave, then across the workgroup
        v_add_f32 v2, v2, v2 row_shr:1 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:2 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:4 bound_ctrl:0
        v_add_f32 v2, v2, v2 row_shr:8 bound_ctrl:0
        v_readlane_b32 s18, v2, 15
        v_mov_b32 v6, s18
        v_add_f32 v2, v2, v6
        v_readlane_b32 s18, v2, 31
        v_lshrrev_b32 v7, 5, v0
        v_and_b32 v8, 31, v0
        v_lshlrev_b32 v9, 2, v7
        s_wait_alu 0xf1ff
        v_mov_b32 v10, s18
        v_cmp_eq_u32 vcc_lo, 0, v8
        s_and_saveexec_b32 s17, vcc_lo
        ds_store_b32 v9, v10
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_mov_b32 exec_lo, s22
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        ds_load_b32 v13, v11 offset:0
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:4
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:8
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:12
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:16
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:20
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:24
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        ds_load_b32 v13, v11 offset:28
        s_wait_dscnt 0x0
        v_add_f32 v12, v12, v13
        v_mul_f32 v12, s31, v12
        v_add_f32 v12, s30, v12
        v_sqrt_f32 v12, v12
        v_rcp_f32 v14, v12
        // pass two: scale, weight, and the swizzled half-precision pair the next product reads
        v_cmp_gt_u32 vcc_lo, 256, v0
        s_and_b32 exec_lo, s22, vcc_lo
        s_mov_b32 s16, 0
        // the same four passes in flight on the way back out, the row beside its weight
.Lnormscalewide:
        s_wait_alu 0xfffe
        s_add_u32 s19, s16, 4096
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s19, s24
        s_cbranch_scc1 .Lnormscale
        v_add_u32 v3, s16, v1
        v_add_u32 v3, 0, v3
        v_lshlrev_b32 v4, 2, v3
        global_load_dwordx4 v[32:35], v4, s[4:5] scope:SCOPE_DEV
        global_load_dwordx4 v[48:51], v4, s[28:29]
        v_add_u32 v3, s16, v1
        v_add_u32 v3, 1024, v3
        v_lshlrev_b32 v4, 2, v3
        global_load_dwordx4 v[36:39], v4, s[4:5] scope:SCOPE_DEV
        global_load_dwordx4 v[52:55], v4, s[28:29]
        v_add_u32 v3, s16, v1
        v_add_u32 v3, 2048, v3
        v_lshlrev_b32 v4, 2, v3
        global_load_dwordx4 v[40:43], v4, s[4:5] scope:SCOPE_DEV
        global_load_dwordx4 v[56:59], v4, s[28:29]
        v_add_u32 v3, s16, v1
        v_add_u32 v3, 3072, v3
        v_lshlrev_b32 v4, 2, v3
        global_load_dwordx4 v[44:47], v4, s[4:5] scope:SCOPE_DEV
        global_load_dwordx4 v[60:63], v4, s[28:29]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v32, v14, v32
        v_mul_f32 v32, v48, v32
        v_mul_f32 v33, v14, v33
        v_mul_f32 v33, v49, v33
        v_mul_f32 v34, v14, v34
        v_mul_f32 v34, v50, v34
        v_mul_f32 v35, v14, v35
        v_mul_f32 v35, v51, v35
        v_cvt_f16_f32 v25, v32
        v_cvt_f16_f32 v26, v34
        v_cvt_f16_f32 v27, v33
        v_cvt_f16_f32 v28, v35
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        v_add_u32 v31, s16, v1
        v_add_u32 v31, 0, v31
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[34:35]
        v_mul_f32 v36, v14, v36
        v_mul_f32 v36, v52, v36
        v_mul_f32 v37, v14, v37
        v_mul_f32 v37, v53, v37
        v_mul_f32 v38, v14, v38
        v_mul_f32 v38, v54, v38
        v_mul_f32 v39, v14, v39
        v_mul_f32 v39, v55, v39
        v_cvt_f16_f32 v25, v36
        v_cvt_f16_f32 v26, v38
        v_cvt_f16_f32 v27, v37
        v_cvt_f16_f32 v28, v39
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        v_add_u32 v31, s16, v1
        v_add_u32 v31, 1024, v31
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[34:35]
        v_mul_f32 v40, v14, v40
        v_mul_f32 v40, v56, v40
        v_mul_f32 v41, v14, v41
        v_mul_f32 v41, v57, v41
        v_mul_f32 v42, v14, v42
        v_mul_f32 v42, v58, v42
        v_mul_f32 v43, v14, v43
        v_mul_f32 v43, v59, v43
        v_cvt_f16_f32 v25, v40
        v_cvt_f16_f32 v26, v42
        v_cvt_f16_f32 v27, v41
        v_cvt_f16_f32 v28, v43
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        v_add_u32 v31, s16, v1
        v_add_u32 v31, 2048, v31
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[34:35]
        v_mul_f32 v44, v14, v44
        v_mul_f32 v44, v60, v44
        v_mul_f32 v45, v14, v45
        v_mul_f32 v45, v61, v45
        v_mul_f32 v46, v14, v46
        v_mul_f32 v46, v62, v46
        v_mul_f32 v47, v14, v47
        v_mul_f32 v47, v63, v47
        v_cvt_f16_f32 v25, v44
        v_cvt_f16_f32 v26, v46
        v_cvt_f16_f32 v27, v45
        v_cvt_f16_f32 v28, v47
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        v_add_u32 v31, s16, v1
        v_add_u32 v31, 3072, v31
        v_lshlrev_b32 v31, 1, v31
        global_store_dwordx2 v31, v[29:30], s[34:35]
        s_add_u32 s16, s16, 4096
        s_branch .Lnormscalewide
.Lnormscale:
        s_cmp_ge_u32 s16, s24
        s_cbranch_scc1 .Lnormscaledone
        v_add_u32 v3, s16, v1
        v_cmp_lt_u32 vcc_lo, v3, s24
        s_and_saveexec_b32 s17, vcc_lo
        v_lshlrev_b32 v4, 2, v3
        global_load_dwordx4 v[16:19], v4, s[4:5] scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v4, s[28:29]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v16, v14, v16
        v_mul_f32 v16, v20, v16
        v_mul_f32 v17, v14, v17
        v_mul_f32 v17, v21, v17
        v_mul_f32 v18, v14, v18
        v_mul_f32 v18, v22, v18
        v_mul_f32 v19, v14, v19
        v_mul_f32 v19, v23, v19
        v_cvt_f16_f32 v25, v16
        v_cvt_f16_f32 v26, v18
        v_cvt_f16_f32 v27, v17
        v_cvt_f16_f32 v28, v19
        v_pack_b32_f16 v29, v25, v26
        v_pack_b32_f16 v30, v27, v28
        v_lshlrev_b32 v31, 1, v3
        global_store_dwordx2 v31, v[29:30], s[34:35]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s17
        s_add_u32 s16, s16, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s24
        s_cbranch_scc1 .Lnormscale
.Lnormscaledone:
        s_mov_b32 exec_lo, s22
        // The counter goes back to zero for the next token: every other workgroup of this
        // row has already passed it, so there is nobody left to race with.
        v_cmp_eq_u32 vcc_lo, 0, v0
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        global_store_dword v1, v2, s[36:37] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lnonorm:
        s_endpgm
