// =============================================================================
// File: nano_pick_peaks_gfx1201_v1.s
// Description: Nano readout peaks, a wave of 32 lanes for each group of 2,048 words on either card.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_pick_peaks_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] input, s[6:7] results, s8 stride, s9 first word, s[10:11] whole-row copy destination, s[12:15] rows asking for peaks
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_lshr_b32 s16, ttmp9, 6
        s_and_b32 s19, ttmp9, 63
        s_lshl_b32 s20, s19, 13
        s_lshl_b32 s21, s16, 20
        v_lshlrev_b32_e32 v1, 4, v0
        s_wait_kmcnt 0x0
        s_bitcmp1_b32 s16, 5
        s_cselect_b32 s17, s13, s12
        s_cselect_b32 s18, s15, s14
        s_bitcmp1_b32 s16, 6
        s_cselect_b32 s17, s18, s17
        s_and_b32 s18, s16, 31
        s_bitcmp1_b32 s17, s18
        s_cselect_b32 s23, 1, 0
        s_cmp_eq_u32 s8, 0x80000
        s_cselect_b32 s17, 1, 0
        s_or_b32 s17, s17, s23
        s_cbranch_scc0 .Lend
        s_mul_i32 s18, s16, s8
        s_add_u32 s18, s18, s20
        v_add_nc_u32_e32 v2, s18, v1
        global_load_dwordx4 v[84:87], v2, s[4:5] offset:7680
        global_load_dwordx4 v[80:83], v2, s[4:5] offset:7168
        global_load_dwordx4 v[76:79], v2, s[4:5] offset:6656
        global_load_dwordx4 v[72:75], v2, s[4:5] offset:6144
        global_load_dwordx4 v[68:71], v2, s[4:5] offset:5632
        global_load_dwordx4 v[64:67], v2, s[4:5] offset:5120
        global_load_dwordx4 v[60:63], v2, s[4:5] offset:4608
        global_load_dwordx4 v[56:59], v2, s[4:5] offset:4096
        global_load_dwordx4 v[52:55], v2, s[4:5] offset:3584
        global_load_dwordx4 v[48:51], v2, s[4:5] offset:3072
        global_load_dwordx4 v[44:47], v2, s[4:5] offset:2560
        global_load_dwordx4 v[40:43], v2, s[4:5] offset:2048
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:1536
        global_load_dwordx4 v[32:35], v2, s[4:5] offset:1024
        global_load_dwordx4 v[28:31], v2, s[4:5] offset:512
        global_load_dwordx4 v[24:27], v2, s[4:5] offset:0
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lcopy
        v_mov_b32_e32 v16, 0xff800000
        v_mov_b32_e32 v17, 0x10000
        v_mov_b32_e32 v4, v16
        v_mov_b32_e32 v8, -1
        v_mov_b32_e32 v12, 0
        v_mov_b32_e32 v5, v16
        v_mov_b32_e32 v9, -1
        v_mov_b32_e32 v13, 0
        v_mov_b32_e32 v6, v16
        v_mov_b32_e32 v10, -1
        v_mov_b32_e32 v14, 0
        v_mov_b32_e32 v7, v16
        v_mov_b32_e32 v11, -1
        v_mov_b32_e32 v15, 0
        // Four independent columns. Scan backwards, taking equality, to keep the first word.
        // The low and high halves of each count hold at most 2,048 apiece.
        s_wait_loadcnt 15
        v_cmp_class_f32 s27, v84, 0x203
        v_cmp_le_f32_e64 s28, v4, v84
        v_cmp_lt_f32_e64 s29, v16, v84
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v84, s28
        v_cndmask_b32_e64 v8, v8, 60, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v85, 0x203
        v_cmp_le_f32_e64 s28, v5, v85
        v_cmp_lt_f32_e64 s29, v16, v85
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v85, s28
        v_cndmask_b32_e64 v9, v9, 61, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v86, 0x203
        v_cmp_le_f32_e64 s28, v6, v86
        v_cmp_lt_f32_e64 s29, v16, v86
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v86, s28
        v_cndmask_b32_e64 v10, v10, 62, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v87, 0x203
        v_cmp_le_f32_e64 s28, v7, v87
        v_cmp_lt_f32_e64 s29, v16, v87
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v87, s28
        v_cndmask_b32_e64 v11, v11, 63, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 14
        v_cmp_class_f32 s27, v80, 0x203
        v_cmp_le_f32_e64 s28, v4, v80
        v_cmp_lt_f32_e64 s29, v16, v80
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v80, s28
        v_cndmask_b32_e64 v8, v8, 56, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v81, 0x203
        v_cmp_le_f32_e64 s28, v5, v81
        v_cmp_lt_f32_e64 s29, v16, v81
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v81, s28
        v_cndmask_b32_e64 v9, v9, 57, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v82, 0x203
        v_cmp_le_f32_e64 s28, v6, v82
        v_cmp_lt_f32_e64 s29, v16, v82
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v82, s28
        v_cndmask_b32_e64 v10, v10, 58, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v83, 0x203
        v_cmp_le_f32_e64 s28, v7, v83
        v_cmp_lt_f32_e64 s29, v16, v83
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v83, s28
        v_cndmask_b32_e64 v11, v11, 59, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 13
        v_cmp_class_f32 s27, v76, 0x203
        v_cmp_le_f32_e64 s28, v4, v76
        v_cmp_lt_f32_e64 s29, v16, v76
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v76, s28
        v_cndmask_b32_e64 v8, v8, 52, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v77, 0x203
        v_cmp_le_f32_e64 s28, v5, v77
        v_cmp_lt_f32_e64 s29, v16, v77
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v77, s28
        v_cndmask_b32_e64 v9, v9, 53, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v78, 0x203
        v_cmp_le_f32_e64 s28, v6, v78
        v_cmp_lt_f32_e64 s29, v16, v78
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v78, s28
        v_cndmask_b32_e64 v10, v10, 54, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v79, 0x203
        v_cmp_le_f32_e64 s28, v7, v79
        v_cmp_lt_f32_e64 s29, v16, v79
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v79, s28
        v_cndmask_b32_e64 v11, v11, 55, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 12
        v_cmp_class_f32 s27, v72, 0x203
        v_cmp_le_f32_e64 s28, v4, v72
        v_cmp_lt_f32_e64 s29, v16, v72
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v72, s28
        v_cndmask_b32_e64 v8, v8, 48, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v73, 0x203
        v_cmp_le_f32_e64 s28, v5, v73
        v_cmp_lt_f32_e64 s29, v16, v73
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v73, s28
        v_cndmask_b32_e64 v9, v9, 49, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v74, 0x203
        v_cmp_le_f32_e64 s28, v6, v74
        v_cmp_lt_f32_e64 s29, v16, v74
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v74, s28
        v_cndmask_b32_e64 v10, v10, 50, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v75, 0x203
        v_cmp_le_f32_e64 s28, v7, v75
        v_cmp_lt_f32_e64 s29, v16, v75
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v75, s28
        v_cndmask_b32_e64 v11, v11, 51, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 11
        v_cmp_class_f32 s27, v68, 0x203
        v_cmp_le_f32_e64 s28, v4, v68
        v_cmp_lt_f32_e64 s29, v16, v68
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v68, s28
        v_cndmask_b32_e64 v8, v8, 44, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v69, 0x203
        v_cmp_le_f32_e64 s28, v5, v69
        v_cmp_lt_f32_e64 s29, v16, v69
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v69, s28
        v_cndmask_b32_e64 v9, v9, 45, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v70, 0x203
        v_cmp_le_f32_e64 s28, v6, v70
        v_cmp_lt_f32_e64 s29, v16, v70
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v70, s28
        v_cndmask_b32_e64 v10, v10, 46, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v71, 0x203
        v_cmp_le_f32_e64 s28, v7, v71
        v_cmp_lt_f32_e64 s29, v16, v71
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v71, s28
        v_cndmask_b32_e64 v11, v11, 47, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 10
        v_cmp_class_f32 s27, v64, 0x203
        v_cmp_le_f32_e64 s28, v4, v64
        v_cmp_lt_f32_e64 s29, v16, v64
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v64, s28
        v_cndmask_b32_e64 v8, v8, 40, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v65, 0x203
        v_cmp_le_f32_e64 s28, v5, v65
        v_cmp_lt_f32_e64 s29, v16, v65
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v65, s28
        v_cndmask_b32_e64 v9, v9, 41, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v66, 0x203
        v_cmp_le_f32_e64 s28, v6, v66
        v_cmp_lt_f32_e64 s29, v16, v66
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v66, s28
        v_cndmask_b32_e64 v10, v10, 42, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v67, 0x203
        v_cmp_le_f32_e64 s28, v7, v67
        v_cmp_lt_f32_e64 s29, v16, v67
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v67, s28
        v_cndmask_b32_e64 v11, v11, 43, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 9
        v_cmp_class_f32 s27, v60, 0x203
        v_cmp_le_f32_e64 s28, v4, v60
        v_cmp_lt_f32_e64 s29, v16, v60
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v60, s28
        v_cndmask_b32_e64 v8, v8, 36, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v61, 0x203
        v_cmp_le_f32_e64 s28, v5, v61
        v_cmp_lt_f32_e64 s29, v16, v61
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v61, s28
        v_cndmask_b32_e64 v9, v9, 37, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v62, 0x203
        v_cmp_le_f32_e64 s28, v6, v62
        v_cmp_lt_f32_e64 s29, v16, v62
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v62, s28
        v_cndmask_b32_e64 v10, v10, 38, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v63, 0x203
        v_cmp_le_f32_e64 s28, v7, v63
        v_cmp_lt_f32_e64 s29, v16, v63
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v63, s28
        v_cndmask_b32_e64 v11, v11, 39, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 8
        v_cmp_class_f32 s27, v56, 0x203
        v_cmp_le_f32_e64 s28, v4, v56
        v_cmp_lt_f32_e64 s29, v16, v56
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v56, s28
        v_cndmask_b32_e64 v8, v8, 32, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v57, 0x203
        v_cmp_le_f32_e64 s28, v5, v57
        v_cmp_lt_f32_e64 s29, v16, v57
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v57, s28
        v_cndmask_b32_e64 v9, v9, 33, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v58, 0x203
        v_cmp_le_f32_e64 s28, v6, v58
        v_cmp_lt_f32_e64 s29, v16, v58
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v58, s28
        v_cndmask_b32_e64 v10, v10, 34, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v59, 0x203
        v_cmp_le_f32_e64 s28, v7, v59
        v_cmp_lt_f32_e64 s29, v16, v59
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v59, s28
        v_cndmask_b32_e64 v11, v11, 35, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 7
        v_cmp_class_f32 s27, v52, 0x203
        v_cmp_le_f32_e64 s28, v4, v52
        v_cmp_lt_f32_e64 s29, v16, v52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v52, s28
        v_cndmask_b32_e64 v8, v8, 28, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v53, 0x203
        v_cmp_le_f32_e64 s28, v5, v53
        v_cmp_lt_f32_e64 s29, v16, v53
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v53, s28
        v_cndmask_b32_e64 v9, v9, 29, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v54, 0x203
        v_cmp_le_f32_e64 s28, v6, v54
        v_cmp_lt_f32_e64 s29, v16, v54
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v54, s28
        v_cndmask_b32_e64 v10, v10, 30, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v55, 0x203
        v_cmp_le_f32_e64 s28, v7, v55
        v_cmp_lt_f32_e64 s29, v16, v55
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v55, s28
        v_cndmask_b32_e64 v11, v11, 31, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 6
        v_cmp_class_f32 s27, v48, 0x203
        v_cmp_le_f32_e64 s28, v4, v48
        v_cmp_lt_f32_e64 s29, v16, v48
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v48, s28
        v_cndmask_b32_e64 v8, v8, 24, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v49, 0x203
        v_cmp_le_f32_e64 s28, v5, v49
        v_cmp_lt_f32_e64 s29, v16, v49
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v49, s28
        v_cndmask_b32_e64 v9, v9, 25, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v50, 0x203
        v_cmp_le_f32_e64 s28, v6, v50
        v_cmp_lt_f32_e64 s29, v16, v50
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v50, s28
        v_cndmask_b32_e64 v10, v10, 26, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v51, 0x203
        v_cmp_le_f32_e64 s28, v7, v51
        v_cmp_lt_f32_e64 s29, v16, v51
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v51, s28
        v_cndmask_b32_e64 v11, v11, 27, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 5
        v_cmp_class_f32 s27, v44, 0x203
        v_cmp_le_f32_e64 s28, v4, v44
        v_cmp_lt_f32_e64 s29, v16, v44
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v44, s28
        v_cndmask_b32_e64 v8, v8, 20, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v45, 0x203
        v_cmp_le_f32_e64 s28, v5, v45
        v_cmp_lt_f32_e64 s29, v16, v45
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v45, s28
        v_cndmask_b32_e64 v9, v9, 21, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v46, 0x203
        v_cmp_le_f32_e64 s28, v6, v46
        v_cmp_lt_f32_e64 s29, v16, v46
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v46, s28
        v_cndmask_b32_e64 v10, v10, 22, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v47, 0x203
        v_cmp_le_f32_e64 s28, v7, v47
        v_cmp_lt_f32_e64 s29, v16, v47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v47, s28
        v_cndmask_b32_e64 v11, v11, 23, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 4
        v_cmp_class_f32 s27, v40, 0x203
        v_cmp_le_f32_e64 s28, v4, v40
        v_cmp_lt_f32_e64 s29, v16, v40
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v40, s28
        v_cndmask_b32_e64 v8, v8, 16, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v41, 0x203
        v_cmp_le_f32_e64 s28, v5, v41
        v_cmp_lt_f32_e64 s29, v16, v41
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v41, s28
        v_cndmask_b32_e64 v9, v9, 17, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v42, 0x203
        v_cmp_le_f32_e64 s28, v6, v42
        v_cmp_lt_f32_e64 s29, v16, v42
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v42, s28
        v_cndmask_b32_e64 v10, v10, 18, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v43, 0x203
        v_cmp_le_f32_e64 s28, v7, v43
        v_cmp_lt_f32_e64 s29, v16, v43
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v43, s28
        v_cndmask_b32_e64 v11, v11, 19, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 3
        v_cmp_class_f32 s27, v36, 0x203
        v_cmp_le_f32_e64 s28, v4, v36
        v_cmp_lt_f32_e64 s29, v16, v36
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v36, s28
        v_cndmask_b32_e64 v8, v8, 12, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v37, 0x203
        v_cmp_le_f32_e64 s28, v5, v37
        v_cmp_lt_f32_e64 s29, v16, v37
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v37, s28
        v_cndmask_b32_e64 v9, v9, 13, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v38, 0x203
        v_cmp_le_f32_e64 s28, v6, v38
        v_cmp_lt_f32_e64 s29, v16, v38
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v38, s28
        v_cndmask_b32_e64 v10, v10, 14, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v39, 0x203
        v_cmp_le_f32_e64 s28, v7, v39
        v_cmp_lt_f32_e64 s29, v16, v39
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v39, s28
        v_cndmask_b32_e64 v11, v11, 15, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 2
        v_cmp_class_f32 s27, v32, 0x203
        v_cmp_le_f32_e64 s28, v4, v32
        v_cmp_lt_f32_e64 s29, v16, v32
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v32, s28
        v_cndmask_b32_e64 v8, v8, 8, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v33, 0x203
        v_cmp_le_f32_e64 s28, v5, v33
        v_cmp_lt_f32_e64 s29, v16, v33
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v33, s28
        v_cndmask_b32_e64 v9, v9, 9, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v34, 0x203
        v_cmp_le_f32_e64 s28, v6, v34
        v_cmp_lt_f32_e64 s29, v16, v34
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v34, s28
        v_cndmask_b32_e64 v10, v10, 10, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v35, 0x203
        v_cmp_le_f32_e64 s28, v7, v35
        v_cmp_lt_f32_e64 s29, v16, v35
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v35, s28
        v_cndmask_b32_e64 v11, v11, 11, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 1
        v_cmp_class_f32 s27, v28, 0x203
        v_cmp_le_f32_e64 s28, v4, v28
        v_cmp_lt_f32_e64 s29, v16, v28
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v28, s28
        v_cndmask_b32_e64 v8, v8, 4, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v29, 0x203
        v_cmp_le_f32_e64 s28, v5, v29
        v_cmp_lt_f32_e64 s29, v16, v29
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v29, s28
        v_cndmask_b32_e64 v9, v9, 5, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v30, 0x203
        v_cmp_le_f32_e64 s28, v6, v30
        v_cmp_lt_f32_e64 s29, v16, v30
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v30, s28
        v_cndmask_b32_e64 v10, v10, 6, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v31, 0x203
        v_cmp_le_f32_e64 s28, v7, v31
        v_cmp_lt_f32_e64 s29, v16, v31
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v31, s28
        v_cndmask_b32_e64 v11, v11, 7, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        s_wait_loadcnt 0
        v_cmp_class_f32 s27, v24, 0x203
        v_cmp_le_f32_e64 s28, v4, v24
        v_cmp_lt_f32_e64 s29, v16, v24
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v4, v4, v24, s28
        v_cndmask_b32_e64 v8, v8, 0, s28
        v_add_co_ci_u32_e64 v12, null, v12, v18, s29
        v_cmp_class_f32 s27, v25, 0x203
        v_cmp_le_f32_e64 s28, v5, v25
        v_cmp_lt_f32_e64 s29, v16, v25
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v5, v5, v25, s28
        v_cndmask_b32_e64 v9, v9, 1, s28
        v_add_co_ci_u32_e64 v13, null, v13, v18, s29
        v_cmp_class_f32 s27, v26, 0x203
        v_cmp_le_f32_e64 s28, v6, v26
        v_cmp_lt_f32_e64 s29, v16, v26
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v6, v6, v26, s28
        v_cndmask_b32_e64 v10, v10, 2, s28
        v_add_co_ci_u32_e64 v14, null, v14, v18, s29
        v_cmp_class_f32 s27, v27, 0x203
        v_cmp_le_f32_e64 s28, v7, v27
        v_cmp_lt_f32_e64 s29, v16, v27
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v18, 0, v17, s27
        v_cndmask_b32_e64 v7, v7, v27, s28
        v_cndmask_b32_e64 v11, v11, 3, s28
        v_add_co_ci_u32_e64 v15, null, v15, v18, s29
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_or_b32 s24, s24, s25
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_cmp_lt_f32_e64 s24, v4, v6
        v_cmp_eq_f32_e64 s25, v4, v6
        v_cmp_gt_u32_e64 s26, v8, v10
        v_add_nc_u32_e32 v12, v12, v14
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v6, s24
        v_cndmask_b32_e64 v8, v8, v10, s24
        v_cmp_lt_f32_e64 s24, v4, v7
        v_cmp_eq_f32_e64 s25, v4, v7
        v_cmp_gt_u32_e64 s26, v8, v11
        v_add_nc_u32_e32 v12, v12, v15
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v7, s24
        v_cndmask_b32_e64 v8, v8, v11, s24
        // Expand the lane's ordinal to the absolute index before comparing lanes.
        s_lshl_b32 s18, s19, 11
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s9
        v_lshlrev_b32_e32 v1, 2, v0
        v_lshrrev_b32_e32 v2, 2, v8
        v_lshlrev_b32_e32 v2, 7, v2
        v_and_b32_e32 v3, 3, v8
        v_add3_u32 v2, v2, v1, v3
        s_wait_alu 0xfffe
        v_add_nc_u32_e32 v2, s18, v2
        v_cmp_eq_u32_e32 vcc_lo, -1, v8
        v_cndmask_b32_e32 v8, v2, v8, vcc_lo
        v_mov_b32 v5, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_mov_b32 v5, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_mov_b32 v5, v4 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 row_half_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_mov_b32 v5, v4 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v9, v8 row_mirror row_mask:0xf bank_mask:0xf
        v_mov_b32 v13, v12 row_mirror row_mask:0xf bank_mask:0xf
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        v_permlanex16_b32 v5, v4, 0, 0
        v_permlanex16_b32 v9, v8, 0, 0
        v_permlanex16_b32 v13, v12, 0, 0
        v_cmp_lt_f32_e64 s24, v4, v5
        v_cmp_eq_f32_e64 s25, v4, v5
        v_cmp_gt_u32_e64 s26, v8, v9
        v_add_nc_u32_e32 v12, v12, v13
        s_and_b32 s25, s25, s26
        s_wait_alu 0xfffe
        s_or_b32 s24, s24, s25
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v4, v4, v5, s24
        v_cndmask_b32_e64 v8, v8, v9, s24
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s18, s16, 10
        s_lshl_b32 s19, s19, 3
        s_lshr_b32 s20, s9, 8
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s20
        s_wait_alu 0xfffe
        s_add_u32 s18, s18, s19
        s_wait_alu 0xfffe
        v_mov_b32_e32 v1, s18
        v_lshrrev_b32_e32 v5, 16, v12
        v_cmp_ne_u32_e32 vcc_lo, 0, v5
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v5, 0, v17, vcc_lo
        v_lshlrev_b32_e32 v5, 15, v5
        v_and_b32_e32 v2, 0x7ffff, v8
        v_lshlrev_b32_e32 v3, 19, v12
        v_or3_b32 v2, v2, v3, v5
        v_mov_b32_e32 v3, v4
        global_store_dwordx2 v1, v[2:3], s[6:7]
        s_wait_storecnt 0
        s_endpgm
.Lcopy:
        // A whole row or an ordinary pick needs the actual logits on card zero.
        s_add_u32 s18, s20, s21
        s_wait_alu 0xfffe
        v_add_nc_u32_e32 v1, s18, v1
        s_wait_loadcnt 0
        global_store_dwordx4 v1, v[24:27], s[10:11] offset:0
        global_store_dwordx4 v1, v[28:31], s[10:11] offset:512
        global_store_dwordx4 v1, v[32:35], s[10:11] offset:1024
        global_store_dwordx4 v1, v[36:39], s[10:11] offset:1536
        global_store_dwordx4 v1, v[40:43], s[10:11] offset:2048
        global_store_dwordx4 v1, v[44:47], s[10:11] offset:2560
        global_store_dwordx4 v1, v[48:51], s[10:11] offset:3072
        global_store_dwordx4 v1, v[52:55], s[10:11] offset:3584
        global_store_dwordx4 v1, v[56:59], s[10:11] offset:4096
        global_store_dwordx4 v1, v[60:63], s[10:11] offset:4608
        global_store_dwordx4 v1, v[64:67], s[10:11] offset:5120
        global_store_dwordx4 v1, v[68:71], s[10:11] offset:5632
        global_store_dwordx4 v1, v[72:75], s[10:11] offset:6144
        global_store_dwordx4 v1, v[76:79], s[10:11] offset:6656
        global_store_dwordx4 v1, v[80:83], s[10:11] offset:7168
        global_store_dwordx4 v1, v[84:87], s[10:11] offset:7680
        s_wait_storecnt 0
.Lend:
        s_endpgm
