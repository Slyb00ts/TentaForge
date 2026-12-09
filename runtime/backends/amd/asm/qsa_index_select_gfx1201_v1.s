// =============================================================================
// File: qsa_index_select_gfx1201_v1.s
// Description: Project-owned gfx1201 QSA block selection of the qwen4exp family (ADR-0068): one workgroup a row, a thread a word of 32 blocks; a row past 512 complete blocks keeps the 512 with the largest scores in the order where NaN ranks below every number and equal scores go to the lower block (the threshold found bit by bit from the top, the ties counted in block order), and the open block it stands in; a row within the budget keeps every block up to its own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj qsa_index_select_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] scores, s[6:7] masks, s8 first position, s9 seated, s10 stride, s11 words
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[60:63], s[0:1], 0x20
        s_mov_b32 s13, 0
        s_wait_kmcnt 0x0
        // the row this workgroup serves and the identifier it serves it under
        s_mov_b32 s12, ttmp9
        s_cmp_eq_u32 s63, 0
        s_cbranch_scc1 .Lunfolded
        s_lshl_b32 s96, 1, s62
        s_sub_u32 s96, s96, 1
        s_and_b32 s97, ttmp9, s96
        s_lshr_b32 s12, ttmp9, s62
        s_cmp_lt_u32 s97, s63
        s_cbranch_scc1 .Lrow
        s_endpgm
.Lrow:
        s_lshl_b32 s97, s97, 7
        s_add_u32 s60, s60, s97
        s_addc_u32 s61, s61, 0
        s_load_dwordx16 s[64:79], s[60:61], 0x0
        s_load_dwordx16 s[80:95], s[60:61], 0x40
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s8, s8, s64
        s_add_u32 s13, s13, s70
.Lunfolded:
        // s12 the row, s14 its position, s15 its complete blocks, s16 the blocks it attends
        s_add_u32 s12, s12, s13
        s_cmp_gt_u32 s9, 1
        s_cselect_b32 s14, s12, 0
        s_add_u32 s14, s8, s14
        s_add_u32 s15, s14, 1
        s_lshr_b32 s15, s15, 2
        s_lshr_b32 s16, s14, 2
        s_add_u32 s16, s16, 1
        // v1 this thread's first block, v2 its wave's byte in a bank, v3 its word's address
        v_lshlrev_b32 v1, 5, v0
        v_lshrrev_b32 v2, 5, v0
        v_lshlrev_b32 v2, 2, v2
        s_mul_i32 s17, s12, s11
        s_lshl_b32 s17, s17, 2
        v_lshlrev_b32 v3, 2, v0
        v_add_u32 v3, s17, v3
        // v4: this thread's attended blocks, clamped to its 32: (1 << n) - 1, all ones at 32
        v_sub_nc_u32 v4, s16, v1
        v_cmp_gt_i32 vcc_lo, 0, v4
        v_cndmask_b32 v4, v4, 0, vcc_lo
        v_min_u32 v4, 32, v4
        v_bfm_b32 v6, v4, 0
        v_cmp_eq_u32 vcc_lo, 32, v4
        v_cndmask_b32 v6, v6, -1, vcc_lo
        s_cmp_gt_u32 s15, 512
        s_cbranch_scc1 .Lselect
        // within the budget: every block up to the row's own
        v_cmp_gt_u32 vcc_lo, s11, v0
        s_and_saveexec_b32 s30, vcc_lo
        global_store_dword v3, v6, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
.Lselect:
        // the keys: ordered scores of the complete blocks, zero past them (v7 this thread's complete ones)
        v_sub_nc_u32 v7, s15, v1
        v_cmp_gt_i32 vcc_lo, 0, v7
        v_cndmask_b32 v7, v7, 0, vcc_lo
        v_min_u32 v7, 32, v7
        s_mul_i32 s18, s12, s10
        s_lshl_b32 s18, s18, 2
        v_lshlrev_b32 v8, 2, v1
        v_add_u32 v8, s18, v8
        v_cmp_gt_u32 vcc_lo, v7, 0
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v64, v8, s[4:5] offset:0
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 1
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v65, v8, s[4:5] offset:4
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 2
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v66, v8, s[4:5] offset:8
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 3
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v67, v8, s[4:5] offset:12
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 4
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v68, v8, s[4:5] offset:16
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 5
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v69, v8, s[4:5] offset:20
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 6
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v70, v8, s[4:5] offset:24
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 7
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v71, v8, s[4:5] offset:28
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 8
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v72, v8, s[4:5] offset:32
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 9
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v73, v8, s[4:5] offset:36
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 10
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v74, v8, s[4:5] offset:40
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 11
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v75, v8, s[4:5] offset:44
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 12
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v76, v8, s[4:5] offset:48
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 13
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v77, v8, s[4:5] offset:52
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 14
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v78, v8, s[4:5] offset:56
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 15
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v79, v8, s[4:5] offset:60
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 16
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v80, v8, s[4:5] offset:64
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 17
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v81, v8, s[4:5] offset:68
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 18
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v82, v8, s[4:5] offset:72
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 19
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v83, v8, s[4:5] offset:76
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 20
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v84, v8, s[4:5] offset:80
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 21
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v85, v8, s[4:5] offset:84
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 22
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v86, v8, s[4:5] offset:88
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 23
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v87, v8, s[4:5] offset:92
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 24
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v88, v8, s[4:5] offset:96
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 25
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v89, v8, s[4:5] offset:100
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 26
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v90, v8, s[4:5] offset:104
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 27
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v91, v8, s[4:5] offset:108
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 28
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v92, v8, s[4:5] offset:112
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 29
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v93, v8, s[4:5] offset:116
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 30
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v94, v8, s[4:5] offset:120
        s_mov_b32 exec_lo, s30
        v_cmp_gt_u32 vcc_lo, v7, 31
        s_and_saveexec_b32 s30, vcc_lo
        global_load_dword v95, v8, s[4:5] offset:124
        s_mov_b32 exec_lo, s30
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // key 0: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 0
        v_not_b32 v9, v64
        v_or_b32 v10, 0x80000000, v64
        v_cmp_gt_i32 vcc_lo, 0, v64
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v64, v64
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v64, 0, v9, s31
        // key 1: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 1
        v_not_b32 v9, v65
        v_or_b32 v10, 0x80000000, v65
        v_cmp_gt_i32 vcc_lo, 0, v65
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v65, v65
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v65, 0, v9, s31
        // key 2: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 2
        v_not_b32 v9, v66
        v_or_b32 v10, 0x80000000, v66
        v_cmp_gt_i32 vcc_lo, 0, v66
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v66, v66
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v66, 0, v9, s31
        // key 3: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 3
        v_not_b32 v9, v67
        v_or_b32 v10, 0x80000000, v67
        v_cmp_gt_i32 vcc_lo, 0, v67
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v67, v67
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v67, 0, v9, s31
        // key 4: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 4
        v_not_b32 v9, v68
        v_or_b32 v10, 0x80000000, v68
        v_cmp_gt_i32 vcc_lo, 0, v68
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v68, v68
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v68, 0, v9, s31
        // key 5: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 5
        v_not_b32 v9, v69
        v_or_b32 v10, 0x80000000, v69
        v_cmp_gt_i32 vcc_lo, 0, v69
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v69, v69
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v69, 0, v9, s31
        // key 6: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 6
        v_not_b32 v9, v70
        v_or_b32 v10, 0x80000000, v70
        v_cmp_gt_i32 vcc_lo, 0, v70
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v70, v70
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v70, 0, v9, s31
        // key 7: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 7
        v_not_b32 v9, v71
        v_or_b32 v10, 0x80000000, v71
        v_cmp_gt_i32 vcc_lo, 0, v71
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v71, v71
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v71, 0, v9, s31
        // key 8: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 8
        v_not_b32 v9, v72
        v_or_b32 v10, 0x80000000, v72
        v_cmp_gt_i32 vcc_lo, 0, v72
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v72, v72
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v72, 0, v9, s31
        // key 9: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 9
        v_not_b32 v9, v73
        v_or_b32 v10, 0x80000000, v73
        v_cmp_gt_i32 vcc_lo, 0, v73
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v73, v73
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v73, 0, v9, s31
        // key 10: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 10
        v_not_b32 v9, v74
        v_or_b32 v10, 0x80000000, v74
        v_cmp_gt_i32 vcc_lo, 0, v74
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v74, v74
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v74, 0, v9, s31
        // key 11: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 11
        v_not_b32 v9, v75
        v_or_b32 v10, 0x80000000, v75
        v_cmp_gt_i32 vcc_lo, 0, v75
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v75, v75
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v75, 0, v9, s31
        // key 12: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 12
        v_not_b32 v9, v76
        v_or_b32 v10, 0x80000000, v76
        v_cmp_gt_i32 vcc_lo, 0, v76
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v76, v76
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v76, 0, v9, s31
        // key 13: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 13
        v_not_b32 v9, v77
        v_or_b32 v10, 0x80000000, v77
        v_cmp_gt_i32 vcc_lo, 0, v77
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v77, v77
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v77, 0, v9, s31
        // key 14: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 14
        v_not_b32 v9, v78
        v_or_b32 v10, 0x80000000, v78
        v_cmp_gt_i32 vcc_lo, 0, v78
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v78, v78
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v78, 0, v9, s31
        // key 15: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 15
        v_not_b32 v9, v79
        v_or_b32 v10, 0x80000000, v79
        v_cmp_gt_i32 vcc_lo, 0, v79
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v79, v79
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v79, 0, v9, s31
        // key 16: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 16
        v_not_b32 v9, v80
        v_or_b32 v10, 0x80000000, v80
        v_cmp_gt_i32 vcc_lo, 0, v80
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v80, v80
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v80, 0, v9, s31
        // key 17: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 17
        v_not_b32 v9, v81
        v_or_b32 v10, 0x80000000, v81
        v_cmp_gt_i32 vcc_lo, 0, v81
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v81, v81
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v81, 0, v9, s31
        // key 18: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 18
        v_not_b32 v9, v82
        v_or_b32 v10, 0x80000000, v82
        v_cmp_gt_i32 vcc_lo, 0, v82
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v82, v82
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v82, 0, v9, s31
        // key 19: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 19
        v_not_b32 v9, v83
        v_or_b32 v10, 0x80000000, v83
        v_cmp_gt_i32 vcc_lo, 0, v83
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v83, v83
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v83, 0, v9, s31
        // key 20: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 20
        v_not_b32 v9, v84
        v_or_b32 v10, 0x80000000, v84
        v_cmp_gt_i32 vcc_lo, 0, v84
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v84, v84
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v84, 0, v9, s31
        // key 21: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 21
        v_not_b32 v9, v85
        v_or_b32 v10, 0x80000000, v85
        v_cmp_gt_i32 vcc_lo, 0, v85
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v85, v85
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v85, 0, v9, s31
        // key 22: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 22
        v_not_b32 v9, v86
        v_or_b32 v10, 0x80000000, v86
        v_cmp_gt_i32 vcc_lo, 0, v86
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v86, v86
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v86, 0, v9, s31
        // key 23: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 23
        v_not_b32 v9, v87
        v_or_b32 v10, 0x80000000, v87
        v_cmp_gt_i32 vcc_lo, 0, v87
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v87, v87
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v87, 0, v9, s31
        // key 24: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 24
        v_not_b32 v9, v88
        v_or_b32 v10, 0x80000000, v88
        v_cmp_gt_i32 vcc_lo, 0, v88
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v88, v88
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v88, 0, v9, s31
        // key 25: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 25
        v_not_b32 v9, v89
        v_or_b32 v10, 0x80000000, v89
        v_cmp_gt_i32 vcc_lo, 0, v89
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v89, v89
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v89, 0, v9, s31
        // key 26: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 26
        v_not_b32 v9, v90
        v_or_b32 v10, 0x80000000, v90
        v_cmp_gt_i32 vcc_lo, 0, v90
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v90, v90
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v90, 0, v9, s31
        // key 27: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 27
        v_not_b32 v9, v91
        v_or_b32 v10, 0x80000000, v91
        v_cmp_gt_i32 vcc_lo, 0, v91
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v91, v91
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v91, 0, v9, s31
        // key 28: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 28
        v_not_b32 v9, v92
        v_or_b32 v10, 0x80000000, v92
        v_cmp_gt_i32 vcc_lo, 0, v92
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v92, v92
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v92, 0, v9, s31
        // key 29: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 29
        v_not_b32 v9, v93
        v_or_b32 v10, 0x80000000, v93
        v_cmp_gt_i32 vcc_lo, 0, v93
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v93, v93
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v93, 0, v9, s31
        // key 30: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 30
        v_not_b32 v9, v94
        v_or_b32 v10, 0x80000000, v94
        v_cmp_gt_i32 vcc_lo, 0, v94
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v94, v94
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v94, 0, v9, s31
        // key 31: NaN and a block past the complete ones are zero
        v_cmp_gt_u32 s31, v7, 31
        v_not_b32 v9, v95
        v_or_b32 v10, 0x80000000, v95
        v_cmp_gt_i32 vcc_lo, 0, v95
        v_cndmask_b32 v9, v10, v9, vcc_lo
        v_cmp_u_f32 vcc_lo, v95, v95
        v_cndmask_b32 v9, v9, 0, vcc_lo
        v_cndmask_b32_e64 v95, 0, v9, s31
        // s20 the threshold: the largest T with at least 512 keys at or above it, bit by bit from the top
        s_mov_b32 s20, 0
        s_or_b32 s21, s20, 0x80000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x40000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x20000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x10000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x8000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x4000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x2000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x1000000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x800000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x400000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x200000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x100000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x80000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x40000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x20000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x10000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x8000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x4000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x2000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x1000
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x800
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x400
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x200
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x100
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x80
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x40
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x20
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x10
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x8
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x4
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x2
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        s_or_b32 s21, s20, 0x1
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:0
        ds_load_b128 v[12:15], v5 offset:16
        ds_load_b128 v[16:19], v5 offset:32
        ds_load_b128 v[20:23], v5 offset:48
        ds_load_b128 v[24:27], v5 offset:64
        ds_load_b128 v[28:31], v5 offset:80
        ds_load_b128 v[32:35], v5 offset:96
        ds_load_b128 v[36:39], v5 offset:112
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s22, v8
        s_cmp_ge_u32 s22, 512
        s_cselect_b32 s20, s21, s20
        // s23 the keys above T, s24 the ties at T still taken
        s_add_u32 s21, s20, 1
        s_mov_b32 s40, 0
        v_cmp_ge_u32 vcc_lo, v64, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v65, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v66, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v67, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v68, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v69, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v70, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v71, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v72, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v73, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v74, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v75, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v76, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v77, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v78, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v79, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v80, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v81, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v82, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v83, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v84, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v85, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v86, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v87, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v88, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v89, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v90, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v91, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v92, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v93, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v94, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_cmp_ge_u32 vcc_lo, v95, s21
        s_bcnt1_i32_b32 s41, vcc_lo
        s_add_u32 s40, s40, s41
        v_mov_b32 v5, s40
        ds_store_b32 v2, v5 offset:128
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        v_mov_b32 v5, 0
        ds_load_b128 v[8:11], v5 offset:128
        ds_load_b128 v[12:15], v5 offset:144
        ds_load_b128 v[16:19], v5 offset:160
        ds_load_b128 v[20:23], v5 offset:176
        ds_load_b128 v[24:27], v5 offset:192
        ds_load_b128 v[28:31], v5 offset:208
        ds_load_b128 v[32:35], v5 offset:224
        ds_load_b128 v[36:39], v5 offset:240
        s_wait_dscnt 0x0
        v_add_u32 v8, v8, v9
        v_add_u32 v8, v8, v10
        v_add_u32 v8, v8, v11
        v_add_u32 v8, v8, v12
        v_add_u32 v8, v8, v13
        v_add_u32 v8, v8, v14
        v_add_u32 v8, v8, v15
        v_add_u32 v8, v8, v16
        v_add_u32 v8, v8, v17
        v_add_u32 v8, v8, v18
        v_add_u32 v8, v8, v19
        v_add_u32 v8, v8, v20
        v_add_u32 v8, v8, v21
        v_add_u32 v8, v8, v22
        v_add_u32 v8, v8, v23
        v_add_u32 v8, v8, v24
        v_add_u32 v8, v8, v25
        v_add_u32 v8, v8, v26
        v_add_u32 v8, v8, v27
        v_add_u32 v8, v8, v28
        v_add_u32 v8, v8, v29
        v_add_u32 v8, v8, v30
        v_add_u32 v8, v8, v31
        v_add_u32 v8, v8, v32
        v_add_u32 v8, v8, v33
        v_add_u32 v8, v8, v34
        v_add_u32 v8, v8, v35
        v_add_u32 v8, v8, v36
        v_add_u32 v8, v8, v37
        v_add_u32 v8, v8, v38
        v_add_u32 v8, v8, v39
        v_readfirstlane_b32 s23, v8
        s_sub_u32 s24, 512, s23
        // this thread's ties at T among its complete blocks (v11), and the ties of the threads before it
        v_mov_b32 v11, 0
        v_cmp_eq_u32 s31, s20, v64
        v_cmp_gt_u32 vcc_lo, v7, 0
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v65
        v_cmp_gt_u32 vcc_lo, v7, 1
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v66
        v_cmp_gt_u32 vcc_lo, v7, 2
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v67
        v_cmp_gt_u32 vcc_lo, v7, 3
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v68
        v_cmp_gt_u32 vcc_lo, v7, 4
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v69
        v_cmp_gt_u32 vcc_lo, v7, 5
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v70
        v_cmp_gt_u32 vcc_lo, v7, 6
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v71
        v_cmp_gt_u32 vcc_lo, v7, 7
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v72
        v_cmp_gt_u32 vcc_lo, v7, 8
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v73
        v_cmp_gt_u32 vcc_lo, v7, 9
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v74
        v_cmp_gt_u32 vcc_lo, v7, 10
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v75
        v_cmp_gt_u32 vcc_lo, v7, 11
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v76
        v_cmp_gt_u32 vcc_lo, v7, 12
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v77
        v_cmp_gt_u32 vcc_lo, v7, 13
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v78
        v_cmp_gt_u32 vcc_lo, v7, 14
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v79
        v_cmp_gt_u32 vcc_lo, v7, 15
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v80
        v_cmp_gt_u32 vcc_lo, v7, 16
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v81
        v_cmp_gt_u32 vcc_lo, v7, 17
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v82
        v_cmp_gt_u32 vcc_lo, v7, 18
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v83
        v_cmp_gt_u32 vcc_lo, v7, 19
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v84
        v_cmp_gt_u32 vcc_lo, v7, 20
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v85
        v_cmp_gt_u32 vcc_lo, v7, 21
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v86
        v_cmp_gt_u32 vcc_lo, v7, 22
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v87
        v_cmp_gt_u32 vcc_lo, v7, 23
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v88
        v_cmp_gt_u32 vcc_lo, v7, 24
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v89
        v_cmp_gt_u32 vcc_lo, v7, 25
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v90
        v_cmp_gt_u32 vcc_lo, v7, 26
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v91
        v_cmp_gt_u32 vcc_lo, v7, 27
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v92
        v_cmp_gt_u32 vcc_lo, v7, 28
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v93
        v_cmp_gt_u32 vcc_lo, v7, 29
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v94
        v_cmp_gt_u32 vcc_lo, v7, 30
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        v_cmp_eq_u32 s31, s20, v95
        v_cmp_gt_u32 vcc_lo, v7, 31
        s_and_b32 vcc_lo, vcc_lo, s31
        v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo
        // an inclusive scan of the wave's lanes: two rows of sixteen, then the first row's sum into the second
        v_mov_b32 v12, v11
        s_nop 1
        v_add_u32 v12, v12, v12 row_shr:1 bound_ctrl:0
        s_nop 1
        v_add_u32 v12, v12, v12 row_shr:2 bound_ctrl:0
        s_nop 1
        v_add_u32 v12, v12, v12 row_shr:4 bound_ctrl:0
        s_nop 1
        v_add_u32 v12, v12, v12 row_shr:8 bound_ctrl:0
        s_nop 1
        v_readlane_b32 s25, v12, 15
        s_mov_b32 s26, exec_lo
        s_and_b32 exec_lo, exec_lo, 0xffff0000
        v_add_u32 v12, s25, v12
        s_mov_b32 exec_lo, s26
        s_nop 1
        v_readlane_b32 s25, v12, 31
        v_mov_b32 v13, s25
        ds_store_b32 v2, v13 offset:256
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait 0xffff
        // v14: the ties of the waves before this one
        v_mov_b32 v5, 0
        ds_load_b128 v[20:23], v5 offset:256
        ds_load_b128 v[24:27], v5 offset:272
        ds_load_b128 v[28:31], v5 offset:288
        ds_load_b128 v[32:35], v5 offset:304
        ds_load_b128 v[36:39], v5 offset:320
        ds_load_b128 v[40:43], v5 offset:336
        ds_load_b128 v[44:47], v5 offset:352
        ds_load_b128 v[48:51], v5 offset:368
        s_wait_dscnt 0x0
        v_mov_b32 v14, 0
        v_lshrrev_b32 v15, 5, v0
        v_cmp_lt_u32 vcc_lo, 0, v15
        v_cndmask_b32 v16, 0, v20, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 1, v15
        v_cndmask_b32 v16, 0, v21, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 2, v15
        v_cndmask_b32 v16, 0, v22, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 3, v15
        v_cndmask_b32 v16, 0, v23, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 4, v15
        v_cndmask_b32 v16, 0, v24, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 5, v15
        v_cndmask_b32 v16, 0, v25, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 6, v15
        v_cndmask_b32 v16, 0, v26, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 7, v15
        v_cndmask_b32 v16, 0, v27, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 8, v15
        v_cndmask_b32 v16, 0, v28, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 9, v15
        v_cndmask_b32 v16, 0, v29, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 10, v15
        v_cndmask_b32 v16, 0, v30, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 11, v15
        v_cndmask_b32 v16, 0, v31, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 12, v15
        v_cndmask_b32 v16, 0, v32, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 13, v15
        v_cndmask_b32 v16, 0, v33, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 14, v15
        v_cndmask_b32 v16, 0, v34, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 15, v15
        v_cndmask_b32 v16, 0, v35, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 16, v15
        v_cndmask_b32 v16, 0, v36, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 17, v15
        v_cndmask_b32 v16, 0, v37, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 18, v15
        v_cndmask_b32 v16, 0, v38, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 19, v15
        v_cndmask_b32 v16, 0, v39, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 20, v15
        v_cndmask_b32 v16, 0, v40, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 21, v15
        v_cndmask_b32 v16, 0, v41, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 22, v15
        v_cndmask_b32 v16, 0, v42, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 23, v15
        v_cndmask_b32 v16, 0, v43, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 24, v15
        v_cndmask_b32 v16, 0, v44, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 25, v15
        v_cndmask_b32 v16, 0, v45, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 26, v15
        v_cndmask_b32 v16, 0, v46, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 27, v15
        v_cndmask_b32 v16, 0, v47, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 28, v15
        v_cndmask_b32 v16, 0, v48, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 29, v15
        v_cndmask_b32 v16, 0, v49, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 30, v15
        v_cndmask_b32 v16, 0, v50, vcc_lo
        v_add_u32 v14, v14, v16
        v_cmp_lt_u32 vcc_lo, 31, v15
        v_cndmask_b32 v16, 0, v51, vcc_lo
        v_add_u32 v14, v14, v16
        // v14 = the ties before this thread; v15 = the ties it may take (clamped to [0, its own])
        v_add_u32 v14, v14, v12
        v_sub_nc_u32 v14, v14, v11
        v_sub_nc_u32 v15, s24, v14
        v_cmp_gt_i32 vcc_lo, 0, v15
        v_cndmask_b32 v15, v15, 0, vcc_lo
        v_min_u32 v15, v15, v11
        // the word: above T, a taken tie (v16 counts this thread's ties so far), the open block
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_cmp_lt_u32 s31, s20, v64
        v_cmp_eq_u32 s32, s20, v64
        v_cmp_gt_u32 vcc_lo, v7, 0
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x1, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v65
        v_cmp_eq_u32 s32, s20, v65
        v_cmp_gt_u32 vcc_lo, v7, 1
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x2, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v66
        v_cmp_eq_u32 s32, s20, v66
        v_cmp_gt_u32 vcc_lo, v7, 2
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x4, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v67
        v_cmp_eq_u32 s32, s20, v67
        v_cmp_gt_u32 vcc_lo, v7, 3
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x8, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v68
        v_cmp_eq_u32 s32, s20, v68
        v_cmp_gt_u32 vcc_lo, v7, 4
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x10, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v69
        v_cmp_eq_u32 s32, s20, v69
        v_cmp_gt_u32 vcc_lo, v7, 5
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x20, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v70
        v_cmp_eq_u32 s32, s20, v70
        v_cmp_gt_u32 vcc_lo, v7, 6
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x40, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v71
        v_cmp_eq_u32 s32, s20, v71
        v_cmp_gt_u32 vcc_lo, v7, 7
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x80, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v72
        v_cmp_eq_u32 s32, s20, v72
        v_cmp_gt_u32 vcc_lo, v7, 8
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x100, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v73
        v_cmp_eq_u32 s32, s20, v73
        v_cmp_gt_u32 vcc_lo, v7, 9
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x200, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v74
        v_cmp_eq_u32 s32, s20, v74
        v_cmp_gt_u32 vcc_lo, v7, 10
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x400, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v75
        v_cmp_eq_u32 s32, s20, v75
        v_cmp_gt_u32 vcc_lo, v7, 11
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x800, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v76
        v_cmp_eq_u32 s32, s20, v76
        v_cmp_gt_u32 vcc_lo, v7, 12
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x1000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v77
        v_cmp_eq_u32 s32, s20, v77
        v_cmp_gt_u32 vcc_lo, v7, 13
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x2000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v78
        v_cmp_eq_u32 s32, s20, v78
        v_cmp_gt_u32 vcc_lo, v7, 14
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x4000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v79
        v_cmp_eq_u32 s32, s20, v79
        v_cmp_gt_u32 vcc_lo, v7, 15
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x8000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v80
        v_cmp_eq_u32 s32, s20, v80
        v_cmp_gt_u32 vcc_lo, v7, 16
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x10000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v81
        v_cmp_eq_u32 s32, s20, v81
        v_cmp_gt_u32 vcc_lo, v7, 17
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x20000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v82
        v_cmp_eq_u32 s32, s20, v82
        v_cmp_gt_u32 vcc_lo, v7, 18
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x40000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v83
        v_cmp_eq_u32 s32, s20, v83
        v_cmp_gt_u32 vcc_lo, v7, 19
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x80000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v84
        v_cmp_eq_u32 s32, s20, v84
        v_cmp_gt_u32 vcc_lo, v7, 20
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x100000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v85
        v_cmp_eq_u32 s32, s20, v85
        v_cmp_gt_u32 vcc_lo, v7, 21
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x200000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v86
        v_cmp_eq_u32 s32, s20, v86
        v_cmp_gt_u32 vcc_lo, v7, 22
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x400000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v87
        v_cmp_eq_u32 s32, s20, v87
        v_cmp_gt_u32 vcc_lo, v7, 23
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x800000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v88
        v_cmp_eq_u32 s32, s20, v88
        v_cmp_gt_u32 vcc_lo, v7, 24
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x1000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v89
        v_cmp_eq_u32 s32, s20, v89
        v_cmp_gt_u32 vcc_lo, v7, 25
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x2000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v90
        v_cmp_eq_u32 s32, s20, v90
        v_cmp_gt_u32 vcc_lo, v7, 26
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x4000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v91
        v_cmp_eq_u32 s32, s20, v91
        v_cmp_gt_u32 vcc_lo, v7, 27
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x8000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v92
        v_cmp_eq_u32 s32, s20, v92
        v_cmp_gt_u32 vcc_lo, v7, 28
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x10000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v93
        v_cmp_eq_u32 s32, s20, v93
        v_cmp_gt_u32 vcc_lo, v7, 29
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x20000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v94
        v_cmp_eq_u32 s32, s20, v94
        v_cmp_gt_u32 vcc_lo, v7, 30
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x40000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        v_cmp_lt_u32 s31, s20, v95
        v_cmp_eq_u32 s32, s20, v95
        v_cmp_gt_u32 vcc_lo, v7, 31
        s_and_b32 s32, s32, vcc_lo
        v_cmp_lt_u32 vcc_lo, v16, v15
        s_and_b32 vcc_lo, vcc_lo, s32
        s_or_b32 vcc_lo, vcc_lo, s31
        v_cndmask_b32 v18, 0, 0x80000000, vcc_lo
        v_or_b32 v17, v17, v18
        v_mov_b32 v18, 0
        v_cndmask_b32_e64 v18, 0, 1, s32
        v_add_u32 v16, v16, v18
        // the open block, where the row stands in one: bit s15 when s16 > s15
        s_cmp_gt_u32 s16, s15
        s_cbranch_scc0 .Lstore
        v_sub_nc_u32 v18, s15, v1
        v_cmp_gt_u32 vcc_lo, 32, v18
        v_lshlrev_b32 v19, v18, 1
        v_cndmask_b32 v19, 0, v19, vcc_lo
        v_or_b32 v17, v17, v19
.Lstore:
        v_cmp_gt_u32 vcc_lo, s11, v0
        s_and_saveexec_b32 s30, vcc_lo
        global_store_dword v3, v17, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
