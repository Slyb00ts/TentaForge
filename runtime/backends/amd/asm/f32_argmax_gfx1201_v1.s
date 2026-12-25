// =============================================================================
// File: f32_argmax_gfx1201_v1.s
// Description: Project-owned gfx1201 greedy selection over a row of logits: one workgroup of eight waves, four elements a thread a pass and eight passes in flight, the largest value and the lowest index among equals.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f32_argmax_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] where the chosen index goes, s[6:7] the logits, s8 how many there are
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        v_mov_b32 v2, 0xff800000
        v_mov_b32 v3, 0xffffffff
        // this thread's four consecutive elements inside a pass
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s10, 0
        // Eight passes a turn, all in flight before any is waited on. What the row has left
        // over when it is not a whole turn goes through the masked body below.
.Lturn:
        s_wait_alu 0xfffe
        s_add_u32 s12, s10, 8192
        s_cmp_gt_u32 s12, s8
        s_cbranch_scc1 .Ltail
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 0, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 1024, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[20:23], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 2048, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[24:27], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 3072, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[28:31], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 4096, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[32:35], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 5120, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[36:39], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 6144, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[40:43], v4, s[6:7]
        v_add_u32 v4, s10, v1
        v_add_u32 v4, 7168, v4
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
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 1024, v5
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
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 2048, v5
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
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 3072, v5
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
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 4096, v5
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
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 5120, v5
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
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 6144, v5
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
        v_add_u32 v5, s10, v1
        v_add_u32 v5, 7168, v5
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
        s_add_u32 s10, s10, 8192
        s_branch .Lturn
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
        s_mov_b32 exec_lo, s14
        s_add_u32 s10, s10, 256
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
        // then across the waves, each leaving its pair in local memory
        v_lshrrev_b32 v8, 5, v0
        v_and_b32 v9, 31, v0
        v_lshlrev_b32 v10, 3, v8
        v_cmp_eq_u32_e32 vcc_lo, 0, v9
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_store_b64 v10, v[2:3]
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
        // one thread writes the index it settled on
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s14, vcc_lo
        v_mov_b32 v4, 0
        global_store_dword v4, v3, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s14
        s_endpgm
