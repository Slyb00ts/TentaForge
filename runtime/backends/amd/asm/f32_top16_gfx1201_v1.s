// =============================================================================
// File: f32_top16_gfx1201_v1.s
// Description: Project-owned gfx1201 top sixteen of a row of logits: one workgroup of eight waves a row, sixteen rounds each the largest value after the previous round's answer, the lower index first among equals.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj f32_top16_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] indices out, s[6:7] values out, s[8:9] logits, s10 count, s11 stride
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // this workgroup's row: the logits at row * stride, the answers at row * 16
        s_mov_b32 s28, ttmp9
        s_mul_i32 s12, s28, s11
        s_mul_hi_u32 s13, s28, s11
        s_lshl_b64 s[12:13], s[12:13], 2
        s_add_u32 s8, s8, s12
        s_addc_u32 s9, s9, s13
        s_mul_i32 s12, s28, 64
        s_add_u32 s4, s4, s12
        s_addc_u32 s5, s5, 0
        s_add_u32 s6, s6, s12
        s_addc_u32 s7, s7, 0
        // before the first round everything comes after the answer: +infinity, index -1
        v_mov_b32 v50, 0x7f800000
        v_mov_b32 v51, 0xffffffff
        // this thread's four consecutive elements inside a pass
        v_lshlrev_b32 v1, 2, v0
        s_mov_b32 s20, 0
        s_mov_b32 s21, 0
        s_cmp_gt_u32 s10, 8192
        s_cbranch_scc1 .Lround
        // the resident form: the whole row in the bank, the lanes past it not a number
        s_mov_b32 s21, 1
        v_mov_b32 v16, 0x7fc00000
        v_mov_b32 v17, 0x7fc00000
        v_mov_b32 v18, 0x7fc00000
        v_mov_b32 v19, 0x7fc00000
        v_mov_b32 v20, 0x7fc00000
        v_mov_b32 v21, 0x7fc00000
        v_mov_b32 v22, 0x7fc00000
        v_mov_b32 v23, 0x7fc00000
        v_mov_b32 v24, 0x7fc00000
        v_mov_b32 v25, 0x7fc00000
        v_mov_b32 v26, 0x7fc00000
        v_mov_b32 v27, 0x7fc00000
        v_mov_b32 v28, 0x7fc00000
        v_mov_b32 v29, 0x7fc00000
        v_mov_b32 v30, 0x7fc00000
        v_mov_b32 v31, 0x7fc00000
        v_mov_b32 v32, 0x7fc00000
        v_mov_b32 v33, 0x7fc00000
        v_mov_b32 v34, 0x7fc00000
        v_mov_b32 v35, 0x7fc00000
        v_mov_b32 v36, 0x7fc00000
        v_mov_b32 v37, 0x7fc00000
        v_mov_b32 v38, 0x7fc00000
        v_mov_b32 v39, 0x7fc00000
        v_mov_b32 v40, 0x7fc00000
        v_mov_b32 v41, 0x7fc00000
        v_mov_b32 v42, 0x7fc00000
        v_mov_b32 v43, 0x7fc00000
        v_mov_b32 v44, 0x7fc00000
        v_mov_b32 v45, 0x7fc00000
        v_mov_b32 v46, 0x7fc00000
        v_mov_b32 v47, 0x7fc00000
        v_add_u32 v4, 0, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        v_add_u32 v4, 1024, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[20:23], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        v_add_u32 v4, 2048, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[24:27], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        v_add_u32 v4, 3072, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[28:31], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        v_add_u32 v4, 4096, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[32:35], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        v_add_u32 v4, 5120, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[36:39], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        v_add_u32 v4, 6144, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[40:43], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        v_add_u32 v4, 7168, v1
        v_cmp_lt_u32 vcc_lo, v4, s10
        s_and_saveexec_b32 s14, vcc_lo
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[44:47], v4, s[8:9]
        s_mov_b32 exec_lo, s14
        s_wait_loadcnt 0x0
        // every thread's own best before the first round
        s_mov_b32 s14, exec_lo
        s_branch .Lrescan
        // the next round of the resident form: only the thread that held the answer scans again
.Lresident:
        v_cmp_eq_f32_e32 vcc_lo, v52, v50
        s_mov_b32 s19, vcc_lo
        v_cmp_eq_u32_e32 vcc_lo, v53, v51
        s_and_b32 s19, s19, vcc_lo
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, s19
        s_cbranch_execz .Lscanned
.Lrescan:
        v_mov_b32 v2, 0xff800000
        v_mov_b32 v3, 0xffffffff
        v_add_u32 v5, 0, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v16
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v16
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v16, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v17
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v17
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v17, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v18
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v18
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v18, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v19
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v19
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v19, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, 1024, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v20
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v20
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v20, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v21
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v21
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v21, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v22
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v22
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v22, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v23
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v23
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v23, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, 2048, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v24
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v24
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v24, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v25
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v25
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v25, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v26
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v26
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v26, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v27
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v27
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v27, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, 3072, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v28
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v28
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v28, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v29
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v29
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v29, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v30
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v30
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v30, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v31
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v31
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v31, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, 4096, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v32
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v32
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v32, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v33
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v33
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v33, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v34
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v34
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v34, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v35
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v35
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v35, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, 5120, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v36
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v36
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v36, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v37
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v37
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v37, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v38
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v38
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v38, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v39
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v39
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v39, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, 6144, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v40
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v40
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v40, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v41
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v41
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v41, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v42
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v42
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v42, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v43
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v43
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v43, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, 7168, v1
        v_cmp_gt_f32_e32 vcc_lo, v50, v44
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v44
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v44, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v45
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v45
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v45, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v46
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v46
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v46, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v47
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v47
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v47, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_mov_b32 v52, v2
        v_mov_b32 v53, v3
.Lscanned:
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s14
        v_mov_b32 v2, v52
        v_mov_b32 v3, v53
        s_branch .Lwave
        // the streamed form: every round reads the row again
.Lround:
        v_mov_b32 v2, 0xff800000
        v_mov_b32 v3, 0xffffffff
        s_mov_b32 s12, 0
.Lturn:
        s_wait_alu 0xfffe
        s_add_u32 s13, s12, 8192
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s13, s10
        s_cbranch_scc1 .Ltail
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 0, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[16:19], v4, s[8:9]
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 1024, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[20:23], v4, s[8:9]
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 2048, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[24:27], v4, s[8:9]
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 3072, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[28:31], v4, s[8:9]
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 4096, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[32:35], v4, s[8:9]
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 5120, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[36:39], v4, s[8:9]
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 6144, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[40:43], v4, s[8:9]
        v_add_u32 v4, s12, v1
        v_add_u32 v4, 7168, v4
        v_lshlrev_b32 v4, 2, v4
        global_load_dwordx4 v[44:47], v4, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 0, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v16
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v16
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v16, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v17
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v17
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v17, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v18
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v18
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v18, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v19
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v19
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v19, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 1024, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v20
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v20
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v20, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v21
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v21
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v21, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v22
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v22
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v22, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v23
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v23
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v23, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 2048, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v24
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v24
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v24, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v25
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v25
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v25, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v26
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v26
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v26, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v27
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v27
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v27, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 3072, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v28
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v28
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v28, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v29
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v29
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v29, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v30
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v30
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v30, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v31
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v31
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v31, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 4096, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v32
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v32
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v32, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v33
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v33
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v33, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v34
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v34
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v34, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v35
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v35
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v35, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 5120, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v36
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v36
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v36, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v37
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v37
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v37, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v38
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v38
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v38, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v39
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v39
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v39, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 6144, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v40
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v40
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v40, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v41
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v41
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v41, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v42
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v42
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v42, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v43
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v43
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v43, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v5, s12, v1
        v_add_u32 v5, 7168, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v44
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v44
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v44, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        v_add_u32 v6, 1, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v45
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v45
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v45, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 2, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v46
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v46
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v46, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        v_add_u32 v6, 3, v5
        v_cmp_gt_f32_e32 vcc_lo, v50, v47
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v47
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v6
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v47, s16
        v_cndmask_b32_e64 v3, v3, v6, s16
        s_add_u32 s12, s12, 8192
        s_branch .Lturn
        // one element a thread, and only where the row still has one
.Ltail:
        s_cmp_ge_u32 s12, s10
        s_cbranch_scc1 .Lwave
        v_add_u32 v5, s12, v0
        v_cmp_lt_u32 vcc_lo, v5, s10
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v4, 2, v5
        global_load_dword v7, v4, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cmp_gt_f32_e32 vcc_lo, v50, v7
        s_mov_b32 s18, vcc_lo
        v_cmp_eq_f32_e32 vcc_lo, v50, v7
        s_mov_b32 s19, vcc_lo
        v_cmp_lt_u32_e32 vcc_lo, v51, v5
        s_and_b32 s19, s19, vcc_lo
        s_or_b32 s18, s18, s19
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
        s_and_b32 s16, s16, s18
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v2, v2, v7, s16
        v_cndmask_b32_e64 v3, v3, v5, s16
        s_mov_b32 exec_lo, s14
        s_add_u32 s12, s12, 256
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s12, s10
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
        // then across the waves: every thread folds every wave's pair, so all agree
        v_lshrrev_b32 v8, 5, v0
        v_and_b32 v9, 31, v0
        v_lshlrev_b32 v10, 3, v8
        v_cmp_eq_u32_e32 vcc_lo, 0, v9
        s_mov_b32 s14, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_store_b64 v10, v[2:3]
        s_wait_alu 0xfffe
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
        // every wave has read the pairs before any writes the next round's
        s_barrier_signal -1
        s_barrier_wait -1
        // one thread writes this round's answer
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s14, vcc_lo
        s_lshl_b32 s15, s20, 2
        s_wait_alu 0xfffe
        v_mov_b32 v4, s15
        global_store_dword v4, v3, s[4:5]
        global_store_dword v4, v2, s[6:7]
        s_mov_b32 exec_lo, s14
        v_mov_b32 v50, v2
        v_mov_b32 v51, v3
        s_add_u32 s20, s20, 1
        s_cmp_ge_u32 s20, 16
        s_cbranch_scc1 .Ldone
        s_cmp_eq_u32 s21, 0
        s_cbranch_scc1 .Lround
        s_branch .Lresident
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
