// =============================================================================
// File: f32_argmax_pick_gfx1201_v1.s
// Description: Project-owned gfx1201 greedy pick over a row of logits: the argmax program's selection word, and a sixteen-byte record of the token, the count of elements above negative infinity and the value (ADR-0063).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f32_argmax_pick_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] where the chosen index goes, s[6:7] the logits, s8 how many there are
        // s[10:11] the record, moved to s[20:21] before s10 counts the turns
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        // s[24:25] the share buffer, s26 the workgroups, s27 the elements of a share
        s_load_dwordx4 s[24:27], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_mov_b64 s[20:21], s[10:11]
        // s28 says the fold below is the last workgroup's fold of the shares
        s_mov_b32 s28, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0xff800000
        v_mov_b32 v2, 0xff800000
        v_mov_b32 v3, 0xffffffff
        // this thread's four consecutive elements inside a pass
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s10, 0
        // a workgroup of several scans its own share: from ttmp9 * s27 to its end or the row's
        s_cmp_le_u32 s26, 1
        s_cbranch_scc1 .Lturn
        s_mul_i32 s10, ttmp9, s27
        s_add_u32 s12, s10, s27
        s_min_u32 s8, s8, s12
        // Eight passes a turn, all in flight before any is waited on. What the row has left
        // over when it is not a whole turn goes through the masked body below.
.Lturn:
        s_wait_alu 0xfffe
        s_add_u32 s12, s10, 32768
        s_cmp_gt_u32 s12, s8
        s_cbranch_scc1 .Lpass
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 0, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 4096, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[20:23], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 8192, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[24:27], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 12288, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[28:31], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 16384, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[32:35], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 20480, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[36:39], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 24576, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[40:43], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 28672, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[44:47], v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 0, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v16
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v16
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v16, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v17
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v17
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v17, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v18
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v18
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v18, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v19
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v19
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v19, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 4096, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v20
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v20
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v20, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v21
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v21
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v21, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v22
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v22
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v22, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v23
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v23
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v23, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 8192, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v24
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v24
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v24, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v25
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v25
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v25, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v26
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v26
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v26, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v27
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v27
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v27, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 12288, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v28
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v28
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v28, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v29
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v29
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v29, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v30
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v30
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v30, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v31
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v31
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v31, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 16384, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v32
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v32
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v32, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v33
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v33
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v33, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v34
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v34
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v34, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v35
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v35
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v35, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 20480, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v36
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v36
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v36, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v37
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v37
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v37, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v38
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v38
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v38, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v39
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v39
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v39, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 24576, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v40
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v40
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v40, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v41
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v41
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v41, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v42
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v42
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v42, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v43
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v43
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v43, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 28672, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v44
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v44
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v44, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v45
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v45
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v45, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v46
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v46
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v46, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v47
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v47
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v47, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        s_add_u32 s10, s10, 32768
        s_branch .Lturn
        // whole passes one at a time: a share is a few passes, never a whole turn
.Lpass:
        s_wait_alu 0xfffe
        s_add_u32 s12, s10, 4096
        s_cmp_gt_u32 s12, s8
        s_cbranch_scc1 .Ltail
        v_add_u32 v5, s10, v1
        v_lshlrev_b32 v4, 2, v5
        global_load_dwordx4 v[16:19], v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v16
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v16
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v16, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 1, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v17
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v17
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v17, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 2, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v18
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v18
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v18, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        v_add_u32 v6, 3, v5
        v_cmp_lt_f32_e32 vcc_lo, v2, v19
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v19
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v6
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v19, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        s_add_u32 s10, s10, 4096
        s_branch .Lpass
        // one element a thread, and only where the row still has one
.Ltail:
        s_cmp_ge_u32 s10, s8
        s_cbranch_scc1 .Lwave
        v_add_u32 v5, s10, v0
        v_cmp_lt_u32 vcc_lo, v5, s8
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v5
        global_load_dword v7, v4, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v7
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v7
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v5
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v7, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_cmp_lt_f32_e32 vcc_lo, v49, v7
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v50, 0, 1, vcc_lo
        v_add_u32 v48, v48, v50
        s_mov_b32 exec_lo, s14
        s_add_u32 s10, s10, 1024
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s10, s8
        s_cbranch_scc1 .Ltail
        // across the lanes of the wave, over the whole permutation network
.Lwave:
        v_mov_b32 v14, v2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v15, v3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v15
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v14, s16
        v_cndmask_b32_e64 v3, v3, v15, s16
        v_mov_b32 v14, v48 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_u32 v48, v48, v14
        v_mov_b32 v14, v2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v15, v3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v15
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v14, s16
        v_cndmask_b32_e64 v3, v3, v15, s16
        v_mov_b32 v14, v48 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_u32 v48, v48, v14
        v_mov_b32 v14, v2 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v15, v3 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v15
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v14, s16
        v_cndmask_b32_e64 v3, v3, v15, s16
        v_mov_b32 v14, v48 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_u32 v48, v48, v14
        v_mov_b32 v14, v2 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v15, v3 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v15
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v14, s16
        v_cndmask_b32_e64 v3, v3, v15, s16
        v_mov_b32 v14, v48 row_mirror row_mask:0xf bank_mask:0xf
        v_add_u32 v48, v48, v14
        v_permlanex16_b32 v14, v2, 0, 0
        v_permlanex16_b32 v15, v3, 0, 0
        v_cmp_lt_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v14
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v15
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v14, s16
        v_cndmask_b32_e64 v3, v3, v15, s16
        v_permlanex16_b32 v14, v48, 0, 0
        v_add_u32 v48, v48, v14
        // then across the waves, each leaving its pair in local memory
        v_lshrrev_b32 v8, 5, v0
        v_and_b32 v9, 31, v0
        v_lshlrev_b32 v10, 3, v8
        v_cmp_eq_u32_e32 vcc_lo, 0, v9
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_store_b64 v10, v[2:3]
        // and its count after the eight pairs
        v_lshlrev_b32 v10, 2, v8
        ds_store_b32 v10, v48 offset:256
        s_mov_b32 exec_lo, s14
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v2, 0xff800000
        v_mov_b32 v3, 0xffffffff
        v_mov_b32 v11, 0
        ds_load_b64 v[12:13], v11 offset:0
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:8
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:16
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:24
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:32
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:40
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:48
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:56
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:64
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:72
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:80
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:88
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:96
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:104
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:112
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:120
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:128
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:136
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:144
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:152
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:160
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:168
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:176
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:184
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:192
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:200
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:208
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:216
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:224
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:232
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:240
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        ds_load_b64 v[12:13], v11 offset:248
        s_wait_dscnt 0x0
        v_cmp_lt_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s16, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v2, v12
        s_mov_b32 s17, vcc_lo
        v_cmp_gt_u32_e32 vcc_lo, v3, v13
        s_wait_alu 0xfffe
        s_and_b32 s17, s17, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s16, s16, s17
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v12, s16
        v_cndmask_b32_e64 v3, v3, v13, s16
        v_mov_b32 v48, 0
        ds_load_b32 v12, v11 offset:256
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:260
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:264
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:268
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:272
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:276
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:280
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:284
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:288
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:292
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:296
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:300
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:304
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:308
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:312
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:316
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:320
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:324
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:328
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:332
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:336
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:340
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:344
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:348
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:352
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:356
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:360
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:364
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:368
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:372
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:376
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        ds_load_b32 v12, v11 offset:380
        s_wait_dscnt 0x0
        v_add_u32 v48, v48, v12
        s_cmp_eq_u32 s28, 1
        s_cbranch_scc1 .Lwrite
        s_cmp_le_u32 s26, 1
        s_cbranch_scc1 .Lwrite
        // one lane leaves the share (token, count, value) and announces the workgroup
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_mov_b32 v52, v3
        v_mov_b32 v53, v48
        v_mov_b32 v54, v2
        v_mov_b32 v55, 0
        s_lshl_b32 s12, ttmp9, 4
        s_wait_alu 0xfffe
        s_add_u32 s12, s12, 64
        s_wait_alu 0xfffe
        v_mov_b32 v4, s12
        global_store_dwordx4 v4, v[52:55], s[24:25] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v4, 0
        v_mov_b32 v5, 1
        global_atomic_add_u32 v6, v4, v5, s[24:25] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_u32 v6, 1, v6
        v_cmp_eq_u32 vcc_lo, s26, v6
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v5, 0, 1, vcc_lo
        v_mov_b32 v7, 384
        ds_store_b32 v7, v5
        s_mov_b32 exec_lo, s14
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v7, 384
        ds_load_b32 v5, v7
        s_wait_dscnt 0x0
        v_readfirstlane_b32 s12, v5
        s_cmp_eq_u32 s12, 0
        s_cbranch_scc1 .Lleave
        // The last: every share reached the level-two cache before its atomic did, so these loads
        // take them from there. A thread a share; the threads past the shares hold nothing.
        v_mov_b32 v2, 0xff800000
        v_mov_b32 v3, 0xffffffff
        v_mov_b32 v48, 0
        v_cmp_gt_u32_e32 vcc_lo, s26, v0
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v4, 4, v0
        v_add_u32 v4, 64, v4
        global_load_dwordx4 v[12:15], v4, s[24:25] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mov_b32 v3, v12
        v_mov_b32 v48, v13
        v_mov_b32 v2, v14
        s_mov_b32 exec_lo, s14
        // the counter back to zero for the next pick: every other workgroup is past it
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_mov_b32 v4, 0
        global_store_dword v4, v4, s[24:25] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s14
        s_mov_b32 s28, 1
        // the 32 waves' pairs were read before the flag's barrier, so the fold may write them again
        s_branch .Lwave
.Lleave:
        s_endpgm
.Lwrite:
        // one thread writes the index it settled on
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s14, vcc_lo
        v_mov_b32 v4, 0
        global_store_dword v4, v3, s[4:5]
        // and the record: the token, the count, the value, a zero word
        v_mov_b32 v52, v3
        v_mov_b32 v53, v48
        v_mov_b32 v54, v2
        v_mov_b32 v55, 0
        global_store_dwordx4 v4, v[52:55], s[20:21]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s14
        s_endpgm
