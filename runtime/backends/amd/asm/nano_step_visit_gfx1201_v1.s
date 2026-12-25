// =============================================================================
// File: nano_step_visit_gfx1201_v1.s
// Description: The update of Nano's three residual streams and one or two normalized reads of one row, in one wave.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_step_visit_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx4 s[20:23], s[0:1], 0x40
        s_load_dwordx4 s[48:51], s[0:1], 0x50
        s_load_dwordx4 s[52:55], s[0:1], 0x60
        s_load_dwordx2 s[56:57], s[0:1], 0x70
        v_and_b32 v0, 31, v0
        v_lshrrev_b32 v1, 2, v0
        v_mul_u32_u24 v1, 192, v1
        v_and_b32 v2, 3, v0
        v_lshlrev_b32 v2, 4, v2
        v_add_nc_u32 v1, v1, v2
        v_lshlrev_b32 v2, 4, v0
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[24:39], s[14:15], 0x0
        s_load_dwordx2 s[40:41], s[14:15], 0x40
        s_mul_i32 s46, ttmp9, 36864
        s_add_u32 s4, s4, s46
        s_addc_u32 s5, s5, 0
        s_mul_i32 s46, ttmp9, 4
        s_add_u32 s20, s20, s46
        s_addc_u32 s21, s21, 0
        s_mul_i32 s46, ttmp9, 12288
        s_add_u32 s6, s6, s46
        s_addc_u32 s7, s7, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[8:9], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s8, s8, s46
        s_addc_u32 s9, s9, 0
        s_mul_i32 s46, ttmp9, 12288
        s_add_u32 s10, s10, s46
        s_addc_u32 s11, s11, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[12:13], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s12, s12, s46
        s_addc_u32 s13, s13, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[54:55], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s54, s54, s46
        s_addc_u32 s55, s55, 0
        s_mul_i32 s46, ttmp9, 12288
        s_cmp_eq_u64 s[56:57], 0
        s_cselect_b32 s46, 0, s46
        s_add_u32 s56, s56, s46
        s_addc_u32 s57, s57, 0
        s_wait_kmcnt 0x0
        s_mov_b32 s58, 0
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:0
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:64
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:128
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:0
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_0
        global_load_dwordx4 v[32:35], v2, s[8:9] offset:0
.Lunasked8_0:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_0
        global_load_dwordx4 v[36:39], v2, s[54:55] offset:0
.Lunasked54_0:
        global_load_dwordx4 v[40:43], v1, s[4:5] offset:1536
        global_load_dwordx4 v[44:47], v1, s[4:5] offset:1600
        global_load_dwordx4 v[48:51], v1, s[4:5] offset:1664
        global_load_dwordx4 v[52:55], v2, s[6:7] offset:512
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_1
        global_load_dwordx4 v[56:59], v2, s[8:9] offset:512
.Lunasked8_1:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_1
        global_load_dwordx4 v[60:63], v2, s[54:55] offset:512
.Lunasked54_1:
        global_load_dwordx4 v[64:67], v1, s[4:5] offset:3072
        global_load_dwordx4 v[68:71], v1, s[4:5] offset:3136
        global_load_dwordx4 v[72:75], v1, s[4:5] offset:3200
        global_load_dwordx4 v[76:79], v2, s[6:7] offset:1024
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_2
        global_load_dwordx4 v[80:83], v2, s[8:9] offset:1024
.Lunasked8_2:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_2
        global_load_dwordx4 v[84:87], v2, s[54:55] offset:1024
.Lunasked54_2:
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:4608
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:4672
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:4736
        global_load_dwordx4 v[100:103], v2, s[6:7] offset:1536
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_3
        global_load_dwordx4 v[104:107], v2, s[8:9] offset:1536
.Lunasked8_3:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_3
        global_load_dwordx4 v[108:111], v2, s[54:55] offset:1536
.Lunasked54_3:
.Lmixing:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_last0
        s_wait_loadcnt 12
        s_wait_dscnt 12
        s_branch .Lmixing_there0
.Lmixing_last0:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lmixing_there0:
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lalone8_0
        v_add_f32 v28, v28, v32
        v_add_f32 v29, v29, v33
        v_add_f32 v30, v30, v34
        v_add_f32 v31, v31, v35
.Lalone8_0:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lalone54_0
        v_add_f32 v28, v28, v36
        v_add_f32 v29, v29, v37
        v_add_f32 v30, v30, v38
        v_add_f32 v31, v31, v39
.Lalone54_0:
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix0
        v_mov_b32 v112, v28
        v_mov_b32 v113, v29
        v_mov_b32 v114, v30
        v_mov_b32 v115, v31
        v_mov_b32 v116, v28
        v_mov_b32 v117, v29
        v_mov_b32 v118, v30
        v_mov_b32 v119, v31
        v_mov_b32 v120, v28
        v_mov_b32 v121, v29
        v_mov_b32 v122, v30
        v_mov_b32 v123, v31
        s_branch .Lmixed0
.Lmix0:
        v_mul_f32 v112, s24, v16
        v_mul_f32 v113, s24, v17
        v_mul_f32 v114, s24, v18
        v_mul_f32 v115, s24, v19
        v_mul_f32 v124, s25, v20
        v_mul_f32 v125, s25, v21
        v_mul_f32 v126, s25, v22
        v_mul_f32 v127, s25, v23
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s26, v24
        v_mul_f32 v125, s26, v25
        v_mul_f32 v126, s26, v26
        v_mul_f32 v127, s26, v27
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s33, v28
        v_mul_f32 v125, s33, v29
        v_mul_f32 v126, s33, v30
        v_mul_f32 v127, s33, v31
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v116, s27, v16
        v_mul_f32 v117, s27, v17
        v_mul_f32 v118, s27, v18
        v_mul_f32 v119, s27, v19
        v_mul_f32 v124, s28, v20
        v_mul_f32 v125, s28, v21
        v_mul_f32 v126, s28, v22
        v_mul_f32 v127, s28, v23
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s29, v24
        v_mul_f32 v125, s29, v25
        v_mul_f32 v126, s29, v26
        v_mul_f32 v127, s29, v27
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s34, v28
        v_mul_f32 v125, s34, v29
        v_mul_f32 v126, s34, v30
        v_mul_f32 v127, s34, v31
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v120, s30, v16
        v_mul_f32 v121, s30, v17
        v_mul_f32 v122, s30, v18
        v_mul_f32 v123, s30, v19
        v_mul_f32 v124, s31, v20
        v_mul_f32 v125, s31, v21
        v_mul_f32 v126, s31, v22
        v_mul_f32 v127, s31, v23
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s32, v24
        v_mul_f32 v125, s32, v25
        v_mul_f32 v126, s32, v26
        v_mul_f32 v127, s32, v27
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s35, v28
        v_mul_f32 v125, s35, v29
        v_mul_f32 v126, s35, v30
        v_mul_f32 v127, s35, v31
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
.Lmixed0:
        global_store_dwordx4 v1, v[112:115], s[4:5] offset:0
        global_store_dwordx4 v1, v[116:119], s[4:5] offset:64
        global_store_dwordx4 v1, v[120:123], s[4:5] offset:128
        v_mul_f32 v128, s36, v112
        v_mul_f32 v129, s36, v113
        v_mul_f32 v130, s36, v114
        v_mul_f32 v131, s36, v115
        v_mul_f32 v124, s37, v116
        v_mul_f32 v125, s37, v117
        v_mul_f32 v126, s37, v118
        v_mul_f32 v127, s37, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s38, v120
        v_mul_f32 v125, s38, v121
        v_mul_f32 v126, s38, v122
        v_mul_f32 v127, s38, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:0
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lread0
        v_mul_f32 v128, s39, v112
        v_mul_f32 v129, s39, v113
        v_mul_f32 v130, s39, v114
        v_mul_f32 v131, s39, v115
        v_mul_f32 v124, s40, v116
        v_mul_f32 v125, s40, v117
        v_mul_f32 v126, s40, v118
        v_mul_f32 v127, s40, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s41, v120
        v_mul_f32 v125, s41, v121
        v_mul_f32 v126, s41, v122
        v_mul_f32 v127, s41, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:12288
.Lread0:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_past0
        global_load_dwordx4 v[16:19], v1, s[4:5] offset:6144
        global_load_dwordx4 v[20:23], v1, s[4:5] offset:6208
        global_load_dwordx4 v[24:27], v1, s[4:5] offset:6272
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:2048
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_4
        global_load_dwordx4 v[32:35], v2, s[8:9] offset:2048
.Lunasked8_4:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_4
        global_load_dwordx4 v[36:39], v2, s[54:55] offset:2048
.Lunasked54_4:
.Lmixing_past0:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_last1
        s_wait_loadcnt 12
        s_wait_dscnt 12
        s_branch .Lmixing_there1
.Lmixing_last1:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lmixing_there1:
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lalone8_1
        v_add_f32 v52, v52, v56
        v_add_f32 v53, v53, v57
        v_add_f32 v54, v54, v58
        v_add_f32 v55, v55, v59
.Lalone8_1:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lalone54_1
        v_add_f32 v52, v52, v60
        v_add_f32 v53, v53, v61
        v_add_f32 v54, v54, v62
        v_add_f32 v55, v55, v63
.Lalone54_1:
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix1
        v_mov_b32 v112, v52
        v_mov_b32 v113, v53
        v_mov_b32 v114, v54
        v_mov_b32 v115, v55
        v_mov_b32 v116, v52
        v_mov_b32 v117, v53
        v_mov_b32 v118, v54
        v_mov_b32 v119, v55
        v_mov_b32 v120, v52
        v_mov_b32 v121, v53
        v_mov_b32 v122, v54
        v_mov_b32 v123, v55
        s_branch .Lmixed1
.Lmix1:
        v_mul_f32 v112, s24, v40
        v_mul_f32 v113, s24, v41
        v_mul_f32 v114, s24, v42
        v_mul_f32 v115, s24, v43
        v_mul_f32 v124, s25, v44
        v_mul_f32 v125, s25, v45
        v_mul_f32 v126, s25, v46
        v_mul_f32 v127, s25, v47
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s26, v48
        v_mul_f32 v125, s26, v49
        v_mul_f32 v126, s26, v50
        v_mul_f32 v127, s26, v51
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s33, v52
        v_mul_f32 v125, s33, v53
        v_mul_f32 v126, s33, v54
        v_mul_f32 v127, s33, v55
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v116, s27, v40
        v_mul_f32 v117, s27, v41
        v_mul_f32 v118, s27, v42
        v_mul_f32 v119, s27, v43
        v_mul_f32 v124, s28, v44
        v_mul_f32 v125, s28, v45
        v_mul_f32 v126, s28, v46
        v_mul_f32 v127, s28, v47
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s29, v48
        v_mul_f32 v125, s29, v49
        v_mul_f32 v126, s29, v50
        v_mul_f32 v127, s29, v51
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s34, v52
        v_mul_f32 v125, s34, v53
        v_mul_f32 v126, s34, v54
        v_mul_f32 v127, s34, v55
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v120, s30, v40
        v_mul_f32 v121, s30, v41
        v_mul_f32 v122, s30, v42
        v_mul_f32 v123, s30, v43
        v_mul_f32 v124, s31, v44
        v_mul_f32 v125, s31, v45
        v_mul_f32 v126, s31, v46
        v_mul_f32 v127, s31, v47
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s32, v48
        v_mul_f32 v125, s32, v49
        v_mul_f32 v126, s32, v50
        v_mul_f32 v127, s32, v51
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s35, v52
        v_mul_f32 v125, s35, v53
        v_mul_f32 v126, s35, v54
        v_mul_f32 v127, s35, v55
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
.Lmixed1:
        global_store_dwordx4 v1, v[112:115], s[4:5] offset:1536
        global_store_dwordx4 v1, v[116:119], s[4:5] offset:1600
        global_store_dwordx4 v1, v[120:123], s[4:5] offset:1664
        v_mul_f32 v128, s36, v112
        v_mul_f32 v129, s36, v113
        v_mul_f32 v130, s36, v114
        v_mul_f32 v131, s36, v115
        v_mul_f32 v124, s37, v116
        v_mul_f32 v125, s37, v117
        v_mul_f32 v126, s37, v118
        v_mul_f32 v127, s37, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s38, v120
        v_mul_f32 v125, s38, v121
        v_mul_f32 v126, s38, v122
        v_mul_f32 v127, s38, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:512
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lread1
        v_mul_f32 v128, s39, v112
        v_mul_f32 v129, s39, v113
        v_mul_f32 v130, s39, v114
        v_mul_f32 v131, s39, v115
        v_mul_f32 v124, s40, v116
        v_mul_f32 v125, s40, v117
        v_mul_f32 v126, s40, v118
        v_mul_f32 v127, s40, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s41, v120
        v_mul_f32 v125, s41, v121
        v_mul_f32 v126, s41, v122
        v_mul_f32 v127, s41, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:12800
.Lread1:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_past1
        global_load_dwordx4 v[40:43], v1, s[4:5] offset:7680
        global_load_dwordx4 v[44:47], v1, s[4:5] offset:7744
        global_load_dwordx4 v[48:51], v1, s[4:5] offset:7808
        global_load_dwordx4 v[52:55], v2, s[6:7] offset:2560
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_5
        global_load_dwordx4 v[56:59], v2, s[8:9] offset:2560
.Lunasked8_5:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_5
        global_load_dwordx4 v[60:63], v2, s[54:55] offset:2560
.Lunasked54_5:
.Lmixing_past1:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_last2
        s_wait_loadcnt 12
        s_wait_dscnt 12
        s_branch .Lmixing_there2
.Lmixing_last2:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lmixing_there2:
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lalone8_2
        v_add_f32 v76, v76, v80
        v_add_f32 v77, v77, v81
        v_add_f32 v78, v78, v82
        v_add_f32 v79, v79, v83
.Lalone8_2:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lalone54_2
        v_add_f32 v76, v76, v84
        v_add_f32 v77, v77, v85
        v_add_f32 v78, v78, v86
        v_add_f32 v79, v79, v87
.Lalone54_2:
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix2
        v_mov_b32 v112, v76
        v_mov_b32 v113, v77
        v_mov_b32 v114, v78
        v_mov_b32 v115, v79
        v_mov_b32 v116, v76
        v_mov_b32 v117, v77
        v_mov_b32 v118, v78
        v_mov_b32 v119, v79
        v_mov_b32 v120, v76
        v_mov_b32 v121, v77
        v_mov_b32 v122, v78
        v_mov_b32 v123, v79
        s_branch .Lmixed2
.Lmix2:
        v_mul_f32 v112, s24, v64
        v_mul_f32 v113, s24, v65
        v_mul_f32 v114, s24, v66
        v_mul_f32 v115, s24, v67
        v_mul_f32 v124, s25, v68
        v_mul_f32 v125, s25, v69
        v_mul_f32 v126, s25, v70
        v_mul_f32 v127, s25, v71
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s26, v72
        v_mul_f32 v125, s26, v73
        v_mul_f32 v126, s26, v74
        v_mul_f32 v127, s26, v75
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s33, v76
        v_mul_f32 v125, s33, v77
        v_mul_f32 v126, s33, v78
        v_mul_f32 v127, s33, v79
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v116, s27, v64
        v_mul_f32 v117, s27, v65
        v_mul_f32 v118, s27, v66
        v_mul_f32 v119, s27, v67
        v_mul_f32 v124, s28, v68
        v_mul_f32 v125, s28, v69
        v_mul_f32 v126, s28, v70
        v_mul_f32 v127, s28, v71
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s29, v72
        v_mul_f32 v125, s29, v73
        v_mul_f32 v126, s29, v74
        v_mul_f32 v127, s29, v75
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s34, v76
        v_mul_f32 v125, s34, v77
        v_mul_f32 v126, s34, v78
        v_mul_f32 v127, s34, v79
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v120, s30, v64
        v_mul_f32 v121, s30, v65
        v_mul_f32 v122, s30, v66
        v_mul_f32 v123, s30, v67
        v_mul_f32 v124, s31, v68
        v_mul_f32 v125, s31, v69
        v_mul_f32 v126, s31, v70
        v_mul_f32 v127, s31, v71
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s32, v72
        v_mul_f32 v125, s32, v73
        v_mul_f32 v126, s32, v74
        v_mul_f32 v127, s32, v75
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s35, v76
        v_mul_f32 v125, s35, v77
        v_mul_f32 v126, s35, v78
        v_mul_f32 v127, s35, v79
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
.Lmixed2:
        global_store_dwordx4 v1, v[112:115], s[4:5] offset:3072
        global_store_dwordx4 v1, v[116:119], s[4:5] offset:3136
        global_store_dwordx4 v1, v[120:123], s[4:5] offset:3200
        v_mul_f32 v128, s36, v112
        v_mul_f32 v129, s36, v113
        v_mul_f32 v130, s36, v114
        v_mul_f32 v131, s36, v115
        v_mul_f32 v124, s37, v116
        v_mul_f32 v125, s37, v117
        v_mul_f32 v126, s37, v118
        v_mul_f32 v127, s37, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s38, v120
        v_mul_f32 v125, s38, v121
        v_mul_f32 v126, s38, v122
        v_mul_f32 v127, s38, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:1024
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lread2
        v_mul_f32 v128, s39, v112
        v_mul_f32 v129, s39, v113
        v_mul_f32 v130, s39, v114
        v_mul_f32 v131, s39, v115
        v_mul_f32 v124, s40, v116
        v_mul_f32 v125, s40, v117
        v_mul_f32 v126, s40, v118
        v_mul_f32 v127, s40, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s41, v120
        v_mul_f32 v125, s41, v121
        v_mul_f32 v126, s41, v122
        v_mul_f32 v127, s41, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:13312
.Lread2:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_past2
        global_load_dwordx4 v[64:67], v1, s[4:5] offset:9216
        global_load_dwordx4 v[68:71], v1, s[4:5] offset:9280
        global_load_dwordx4 v[72:75], v1, s[4:5] offset:9344
        global_load_dwordx4 v[76:79], v2, s[6:7] offset:3072
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_6
        global_load_dwordx4 v[80:83], v2, s[8:9] offset:3072
.Lunasked8_6:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_6
        global_load_dwordx4 v[84:87], v2, s[54:55] offset:3072
.Lunasked54_6:
.Lmixing_past2:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_last3
        s_wait_loadcnt 12
        s_wait_dscnt 12
        s_branch .Lmixing_there3
.Lmixing_last3:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lmixing_there3:
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lalone8_3
        v_add_f32 v100, v100, v104
        v_add_f32 v101, v101, v105
        v_add_f32 v102, v102, v106
        v_add_f32 v103, v103, v107
.Lalone8_3:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lalone54_3
        v_add_f32 v100, v100, v108
        v_add_f32 v101, v101, v109
        v_add_f32 v102, v102, v110
        v_add_f32 v103, v103, v111
.Lalone54_3:
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix3
        v_mov_b32 v112, v100
        v_mov_b32 v113, v101
        v_mov_b32 v114, v102
        v_mov_b32 v115, v103
        v_mov_b32 v116, v100
        v_mov_b32 v117, v101
        v_mov_b32 v118, v102
        v_mov_b32 v119, v103
        v_mov_b32 v120, v100
        v_mov_b32 v121, v101
        v_mov_b32 v122, v102
        v_mov_b32 v123, v103
        s_branch .Lmixed3
.Lmix3:
        v_mul_f32 v112, s24, v88
        v_mul_f32 v113, s24, v89
        v_mul_f32 v114, s24, v90
        v_mul_f32 v115, s24, v91
        v_mul_f32 v124, s25, v92
        v_mul_f32 v125, s25, v93
        v_mul_f32 v126, s25, v94
        v_mul_f32 v127, s25, v95
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s26, v96
        v_mul_f32 v125, s26, v97
        v_mul_f32 v126, s26, v98
        v_mul_f32 v127, s26, v99
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v124, s33, v100
        v_mul_f32 v125, s33, v101
        v_mul_f32 v126, s33, v102
        v_mul_f32 v127, s33, v103
        v_add_f32 v112, v112, v124
        v_add_f32 v113, v113, v125
        v_add_f32 v114, v114, v126
        v_add_f32 v115, v115, v127
        v_mul_f32 v116, s27, v88
        v_mul_f32 v117, s27, v89
        v_mul_f32 v118, s27, v90
        v_mul_f32 v119, s27, v91
        v_mul_f32 v124, s28, v92
        v_mul_f32 v125, s28, v93
        v_mul_f32 v126, s28, v94
        v_mul_f32 v127, s28, v95
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s29, v96
        v_mul_f32 v125, s29, v97
        v_mul_f32 v126, s29, v98
        v_mul_f32 v127, s29, v99
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v124, s34, v100
        v_mul_f32 v125, s34, v101
        v_mul_f32 v126, s34, v102
        v_mul_f32 v127, s34, v103
        v_add_f32 v116, v116, v124
        v_add_f32 v117, v117, v125
        v_add_f32 v118, v118, v126
        v_add_f32 v119, v119, v127
        v_mul_f32 v120, s30, v88
        v_mul_f32 v121, s30, v89
        v_mul_f32 v122, s30, v90
        v_mul_f32 v123, s30, v91
        v_mul_f32 v124, s31, v92
        v_mul_f32 v125, s31, v93
        v_mul_f32 v126, s31, v94
        v_mul_f32 v127, s31, v95
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s32, v96
        v_mul_f32 v125, s32, v97
        v_mul_f32 v126, s32, v98
        v_mul_f32 v127, s32, v99
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
        v_mul_f32 v124, s35, v100
        v_mul_f32 v125, s35, v101
        v_mul_f32 v126, s35, v102
        v_mul_f32 v127, s35, v103
        v_add_f32 v120, v120, v124
        v_add_f32 v121, v121, v125
        v_add_f32 v122, v122, v126
        v_add_f32 v123, v123, v127
.Lmixed3:
        global_store_dwordx4 v1, v[112:115], s[4:5] offset:4608
        global_store_dwordx4 v1, v[116:119], s[4:5] offset:4672
        global_store_dwordx4 v1, v[120:123], s[4:5] offset:4736
        v_mul_f32 v128, s36, v112
        v_mul_f32 v129, s36, v113
        v_mul_f32 v130, s36, v114
        v_mul_f32 v131, s36, v115
        v_mul_f32 v124, s37, v116
        v_mul_f32 v125, s37, v117
        v_mul_f32 v126, s37, v118
        v_mul_f32 v127, s37, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s38, v120
        v_mul_f32 v125, s38, v121
        v_mul_f32 v126, s38, v122
        v_mul_f32 v127, s38, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:1536
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lread3
        v_mul_f32 v128, s39, v112
        v_mul_f32 v129, s39, v113
        v_mul_f32 v130, s39, v114
        v_mul_f32 v131, s39, v115
        v_mul_f32 v124, s40, v116
        v_mul_f32 v125, s40, v117
        v_mul_f32 v126, s40, v118
        v_mul_f32 v127, s40, v119
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        v_mul_f32 v124, s41, v120
        v_mul_f32 v125, s41, v121
        v_mul_f32 v126, s41, v122
        v_mul_f32 v127, s41, v123
        v_add_f32 v128, v128, v124
        v_add_f32 v129, v129, v125
        v_add_f32 v130, v130, v126
        v_add_f32 v131, v131, v127
        ds_store_b128 v2, v[128:131] offset:13824
.Lread3:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lmixing_past3
        global_load_dwordx4 v[88:91], v1, s[4:5] offset:10752
        global_load_dwordx4 v[92:95], v1, s[4:5] offset:10816
        global_load_dwordx4 v[96:99], v1, s[4:5] offset:10880
        global_load_dwordx4 v[100:103], v2, s[6:7] offset:3584
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lunasked8_7
        global_load_dwordx4 v[104:107], v2, s[8:9] offset:3584
.Lunasked8_7:
        s_cmp_eq_u64 s[54:55], 0
        s_cbranch_scc1 .Lunasked54_7
        global_load_dwordx4 v[108:111], v2, s[54:55] offset:3584
.Lunasked54_7:
.Lmixing_past3:
        v_add_nc_u32 v1, 6144, v1
        v_add_nc_u32 v2, 2048, v2
        s_add_u32 s58, s58, 1
        s_cmp_lt_u32 s58, 6
        s_cbranch_scc1 .Lmixing
        v_subrev_nc_u32 v1, 36864, v1
        v_subrev_nc_u32 v2, 12288, v2
        // v14 and v15 the scales of the reads
        s_mov_b32 s45, 0
.Lscale:
        v_mov_b32 v14, v15
        v_and_b32 v3, 31, v0
        v_mul_u32_u24 v3, 384, v3
        s_wait_alu 0xfffe
        v_add_nc_u32 v3, s45, v3
        ds_load_b128 v[80:83], v3 offset:0
        ds_load_b128 v[84:87], v3 offset:16
        ds_load_b128 v[88:91], v3 offset:32
        ds_load_b128 v[92:95], v3 offset:48
        ds_load_b128 v[96:99], v3 offset:64
        ds_load_b128 v[100:103], v3 offset:80
        ds_load_b128 v[104:107], v3 offset:96
        ds_load_b128 v[108:111], v3 offset:112
        ds_load_b128 v[112:115], v3 offset:128
        ds_load_b128 v[116:119], v3 offset:144
        ds_load_b128 v[120:123], v3 offset:160
        ds_load_b128 v[124:127], v3 offset:176
        ds_load_b128 v[128:131], v3 offset:192
        ds_load_b128 v[132:135], v3 offset:208
        ds_load_b128 v[136:139], v3 offset:224
        ds_load_b128 v[140:143], v3 offset:240
        ds_load_b128 v[144:147], v3 offset:256
        ds_load_b128 v[148:151], v3 offset:272
        ds_load_b128 v[152:155], v3 offset:288
        ds_load_b128 v[156:159], v3 offset:304
        ds_load_b128 v[160:163], v3 offset:320
        ds_load_b128 v[164:167], v3 offset:336
        ds_load_b128 v[168:171], v3 offset:352
        ds_load_b128 v[172:175], v3 offset:368
        s_wait_dscnt 0x0
        v_mul_f32 v80, v80, v80
        v_mul_f32 v81, v81, v81
        v_mul_f32 v82, v82, v82
        v_mul_f32 v83, v83, v83
        v_mul_f32 v84, v84, v84
        v_mul_f32 v85, v85, v85
        v_mul_f32 v86, v86, v86
        v_mul_f32 v87, v87, v87
        v_mul_f32 v88, v88, v88
        v_mul_f32 v89, v89, v89
        v_mul_f32 v90, v90, v90
        v_mul_f32 v91, v91, v91
        v_mul_f32 v92, v92, v92
        v_mul_f32 v93, v93, v93
        v_mul_f32 v94, v94, v94
        v_mul_f32 v95, v95, v95
        v_mul_f32 v96, v96, v96
        v_mul_f32 v97, v97, v97
        v_mul_f32 v98, v98, v98
        v_mul_f32 v99, v99, v99
        v_mul_f32 v100, v100, v100
        v_mul_f32 v101, v101, v101
        v_mul_f32 v102, v102, v102
        v_mul_f32 v103, v103, v103
        v_mul_f32 v104, v104, v104
        v_mul_f32 v105, v105, v105
        v_mul_f32 v106, v106, v106
        v_mul_f32 v107, v107, v107
        v_mul_f32 v108, v108, v108
        v_mul_f32 v109, v109, v109
        v_mul_f32 v110, v110, v110
        v_mul_f32 v111, v111, v111
        v_mul_f32 v112, v112, v112
        v_mul_f32 v113, v113, v113
        v_mul_f32 v114, v114, v114
        v_mul_f32 v115, v115, v115
        v_mul_f32 v116, v116, v116
        v_mul_f32 v117, v117, v117
        v_mul_f32 v118, v118, v118
        v_mul_f32 v119, v119, v119
        v_mul_f32 v120, v120, v120
        v_mul_f32 v121, v121, v121
        v_mul_f32 v122, v122, v122
        v_mul_f32 v123, v123, v123
        v_mul_f32 v124, v124, v124
        v_mul_f32 v125, v125, v125
        v_mul_f32 v126, v126, v126
        v_mul_f32 v127, v127, v127
        v_mul_f32 v128, v128, v128
        v_mul_f32 v129, v129, v129
        v_mul_f32 v130, v130, v130
        v_mul_f32 v131, v131, v131
        v_mul_f32 v132, v132, v132
        v_mul_f32 v133, v133, v133
        v_mul_f32 v134, v134, v134
        v_mul_f32 v135, v135, v135
        v_mul_f32 v136, v136, v136
        v_mul_f32 v137, v137, v137
        v_mul_f32 v138, v138, v138
        v_mul_f32 v139, v139, v139
        v_mul_f32 v140, v140, v140
        v_mul_f32 v141, v141, v141
        v_mul_f32 v142, v142, v142
        v_mul_f32 v143, v143, v143
        v_mul_f32 v144, v144, v144
        v_mul_f32 v145, v145, v145
        v_mul_f32 v146, v146, v146
        v_mul_f32 v147, v147, v147
        v_mul_f32 v148, v148, v148
        v_mul_f32 v149, v149, v149
        v_mul_f32 v150, v150, v150
        v_mul_f32 v151, v151, v151
        v_mul_f32 v152, v152, v152
        v_mul_f32 v153, v153, v153
        v_mul_f32 v154, v154, v154
        v_mul_f32 v155, v155, v155
        v_mul_f32 v156, v156, v156
        v_mul_f32 v157, v157, v157
        v_mul_f32 v158, v158, v158
        v_mul_f32 v159, v159, v159
        v_mul_f32 v160, v160, v160
        v_mul_f32 v161, v161, v161
        v_mul_f32 v162, v162, v162
        v_mul_f32 v163, v163, v163
        v_mul_f32 v164, v164, v164
        v_mul_f32 v165, v165, v165
        v_mul_f32 v166, v166, v166
        v_mul_f32 v167, v167, v167
        v_mul_f32 v168, v168, v168
        v_mul_f32 v169, v169, v169
        v_mul_f32 v170, v170, v170
        v_mul_f32 v171, v171, v171
        v_mul_f32 v172, v172, v172
        v_mul_f32 v173, v173, v173
        v_mul_f32 v174, v174, v174
        v_mul_f32 v175, v175, v175
        v_mov_b32 v4, v80
        v_add_f32 v4, v4, v81
        v_add_f32 v4, v4, v82
        v_add_f32 v4, v4, v83
        v_add_f32 v4, v4, v84
        v_add_f32 v4, v4, v85
        v_add_f32 v4, v4, v86
        v_add_f32 v4, v4, v87
        v_add_f32 v4, v4, v88
        v_add_f32 v4, v4, v89
        v_add_f32 v4, v4, v90
        v_add_f32 v4, v4, v91
        v_add_f32 v4, v4, v92
        v_add_f32 v4, v4, v93
        v_add_f32 v4, v4, v94
        v_add_f32 v4, v4, v95
        v_add_f32 v4, v4, v96
        v_add_f32 v4, v4, v97
        v_add_f32 v4, v4, v98
        v_add_f32 v4, v4, v99
        v_add_f32 v4, v4, v100
        v_add_f32 v4, v4, v101
        v_add_f32 v4, v4, v102
        v_add_f32 v4, v4, v103
        v_add_f32 v4, v4, v104
        v_add_f32 v4, v4, v105
        v_add_f32 v4, v4, v106
        v_add_f32 v4, v4, v107
        v_add_f32 v4, v4, v108
        v_add_f32 v4, v4, v109
        v_add_f32 v4, v4, v110
        v_add_f32 v4, v4, v111
        v_add_f32 v4, v4, v112
        v_add_f32 v4, v4, v113
        v_add_f32 v4, v4, v114
        v_add_f32 v4, v4, v115
        v_add_f32 v4, v4, v116
        v_add_f32 v4, v4, v117
        v_add_f32 v4, v4, v118
        v_add_f32 v4, v4, v119
        v_add_f32 v4, v4, v120
        v_add_f32 v4, v4, v121
        v_add_f32 v4, v4, v122
        v_add_f32 v4, v4, v123
        v_add_f32 v4, v4, v124
        v_add_f32 v4, v4, v125
        v_add_f32 v4, v4, v126
        v_add_f32 v4, v4, v127
        v_add_f32 v4, v4, v128
        v_add_f32 v4, v4, v129
        v_add_f32 v4, v4, v130
        v_add_f32 v4, v4, v131
        v_add_f32 v4, v4, v132
        v_add_f32 v4, v4, v133
        v_add_f32 v4, v4, v134
        v_add_f32 v4, v4, v135
        v_add_f32 v4, v4, v136
        v_add_f32 v4, v4, v137
        v_add_f32 v4, v4, v138
        v_add_f32 v4, v4, v139
        v_add_f32 v4, v4, v140
        v_add_f32 v4, v4, v141
        v_add_f32 v4, v4, v142
        v_add_f32 v4, v4, v143
        v_add_f32 v4, v4, v144
        v_add_f32 v4, v4, v145
        v_add_f32 v4, v4, v146
        v_add_f32 v4, v4, v147
        v_add_f32 v4, v4, v148
        v_add_f32 v4, v4, v149
        v_add_f32 v4, v4, v150
        v_add_f32 v4, v4, v151
        v_add_f32 v4, v4, v152
        v_add_f32 v4, v4, v153
        v_add_f32 v4, v4, v154
        v_add_f32 v4, v4, v155
        v_add_f32 v4, v4, v156
        v_add_f32 v4, v4, v157
        v_add_f32 v4, v4, v158
        v_add_f32 v4, v4, v159
        v_add_f32 v4, v4, v160
        v_add_f32 v4, v4, v161
        v_add_f32 v4, v4, v162
        v_add_f32 v4, v4, v163
        v_add_f32 v4, v4, v164
        v_add_f32 v4, v4, v165
        v_add_f32 v4, v4, v166
        v_add_f32 v4, v4, v167
        v_add_f32 v4, v4, v168
        v_add_f32 v4, v4, v169
        v_add_f32 v4, v4, v170
        v_add_f32 v4, v4, v171
        v_add_f32 v4, v4, v172
        v_add_f32 v4, v4, v173
        v_add_f32 v4, v4, v174
        v_add_f32 v4, v4, v175
        v_add_f32 v4, v4, v4 row_shr:1 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:2 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:4 bound_ctrl:0
        v_add_f32 v4, v4, v4 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v7, v4, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_f32 v4, v4, v7
        s_mov_b32 exec_lo, -1
        v_permlanex16_b32 v5, v4, -1, -1
        v_mov_b32 v5, v4 row_shr:1
        s_mov_b32 exec_lo, 1
        v_mov_b32 v5, 0
        s_mov_b32 exec_lo, -1
        s_mov_b32 s43, 0
.Lround:
        v_add_f32 v4, v5, v80
        v_add_f32 v4, v4, v81
        v_add_f32 v4, v4, v82
        v_add_f32 v4, v4, v83
        v_add_f32 v4, v4, v84
        v_add_f32 v4, v4, v85
        v_add_f32 v4, v4, v86
        v_add_f32 v4, v4, v87
        v_add_f32 v4, v4, v88
        v_add_f32 v4, v4, v89
        v_add_f32 v4, v4, v90
        v_add_f32 v4, v4, v91
        v_add_f32 v4, v4, v92
        v_add_f32 v4, v4, v93
        v_add_f32 v4, v4, v94
        v_add_f32 v4, v4, v95
        v_add_f32 v4, v4, v96
        v_add_f32 v4, v4, v97
        v_add_f32 v4, v4, v98
        v_add_f32 v4, v4, v99
        v_add_f32 v4, v4, v100
        v_add_f32 v4, v4, v101
        v_add_f32 v4, v4, v102
        v_add_f32 v4, v4, v103
        v_add_f32 v4, v4, v104
        v_add_f32 v4, v4, v105
        v_add_f32 v4, v4, v106
        v_add_f32 v4, v4, v107
        v_add_f32 v4, v4, v108
        v_add_f32 v4, v4, v109
        v_add_f32 v4, v4, v110
        v_add_f32 v4, v4, v111
        v_add_f32 v4, v4, v112
        v_add_f32 v4, v4, v113
        v_add_f32 v4, v4, v114
        v_add_f32 v4, v4, v115
        v_add_f32 v4, v4, v116
        v_add_f32 v4, v4, v117
        v_add_f32 v4, v4, v118
        v_add_f32 v4, v4, v119
        v_add_f32 v4, v4, v120
        v_add_f32 v4, v4, v121
        v_add_f32 v4, v4, v122
        v_add_f32 v4, v4, v123
        v_add_f32 v4, v4, v124
        v_add_f32 v4, v4, v125
        v_add_f32 v4, v4, v126
        v_add_f32 v4, v4, v127
        v_add_f32 v4, v4, v128
        v_add_f32 v4, v4, v129
        v_add_f32 v4, v4, v130
        v_add_f32 v4, v4, v131
        v_add_f32 v4, v4, v132
        v_add_f32 v4, v4, v133
        v_add_f32 v4, v4, v134
        v_add_f32 v4, v4, v135
        v_add_f32 v4, v4, v136
        v_add_f32 v4, v4, v137
        v_add_f32 v4, v4, v138
        v_add_f32 v4, v4, v139
        v_add_f32 v4, v4, v140
        v_add_f32 v4, v4, v141
        v_add_f32 v4, v4, v142
        v_add_f32 v4, v4, v143
        v_add_f32 v4, v4, v144
        v_add_f32 v4, v4, v145
        v_add_f32 v4, v4, v146
        v_add_f32 v4, v4, v147
        v_add_f32 v4, v4, v148
        v_add_f32 v4, v4, v149
        v_add_f32 v4, v4, v150
        v_add_f32 v4, v4, v151
        v_add_f32 v4, v4, v152
        v_add_f32 v4, v4, v153
        v_add_f32 v4, v4, v154
        v_add_f32 v4, v4, v155
        v_add_f32 v4, v4, v156
        v_add_f32 v4, v4, v157
        v_add_f32 v4, v4, v158
        v_add_f32 v4, v4, v159
        v_add_f32 v4, v4, v160
        v_add_f32 v4, v4, v161
        v_add_f32 v4, v4, v162
        v_add_f32 v4, v4, v163
        v_add_f32 v4, v4, v164
        v_add_f32 v4, v4, v165
        v_add_f32 v4, v4, v166
        v_add_f32 v4, v4, v167
        v_add_f32 v4, v4, v168
        v_add_f32 v4, v4, v169
        v_add_f32 v4, v4, v170
        v_add_f32 v4, v4, v171
        v_add_f32 v4, v4, v172
        v_add_f32 v4, v4, v173
        v_add_f32 v4, v4, v174
        v_add_f32 v4, v4, v175
        v_permlanex16_b32 v6, v4, -1, -1
        v_mov_b32 v6, v4 row_shr:1
        s_mov_b32 exec_lo, 1
        v_mov_b32 v6, 0
        s_mov_b32 exec_lo, -1
        v_cmp_ne_u32 vcc_lo, v6, v5
        s_cmp_eq_u32 vcc_lo, 0
        s_cbranch_scc1 .Lsettled
        s_add_u32 s43, s43, 1
        s_cmp_gt_u32 s43, 8
        s_cbranch_scc1 .Lstep
        v_sub_f32 v6, v6, v5
        v_add_f32 v6, v6, v6 row_shr:1 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:2 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:4 bound_ctrl:0
        v_add_f32 v6, v6, v6 row_shr:8 bound_ctrl:0
        v_permlanex16_b32 v7, v6, -1, -1
        s_mov_b32 exec_lo, 0xffff0000
        v_add_f32 v6, v6, v7
        s_mov_b32 exec_lo, -1
        v_add_f32 v5, v5, v6
        s_branch .Lround
.Lstep:
        v_mov_b32 v5, v6
        s_branch .Lround
.Lsettled:
        v_readlane_b32 s47, v4, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v4, s47
        s_mov_b32 s46, exec_lo
        v_cmpx_class_f32 v4, 0x207
        v_mov_b32 v6, 0
        v_mov_b32 v7, 1
        global_store_dword v6, v7, s[20:21]
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s46
        v_mov_b32 v5, 0x45400000
        v_div_scale_f32 v7, null, v5, v5, v4
        v_rcp_f32 v8, v7
        v_xor_b32 v7, 0x80000000, v7
        v_fma_f32 v9, v7, v8, 1.0
        v_fmac_f32 v8, v9, v8
        v_div_scale_f32 v9, vcc_lo, v4, v5, v4
        v_mul_f32 v10, v9, v8
        v_fma_f32 v11, v7, v10, v9
        v_fmac_f32 v10, v11, v8
        v_fmac_f32 v9, v7, v10
        s_wait_alu 0xfffd
        v_div_fmas_f32 v7, v9, v8, v10
        v_div_fixup_f32 v6, v7, v5, v4
        v_add_f32 v6, 0x3727c5ac, v6
        v_sqrt_f32 v7, v6
        v_add_nc_u32 v8, -1, v7
        v_add_nc_u32 v9, 1, v7
        v_fma_f32 v10, -v8, v7, v6
        v_cmp_ge_f32 vcc_lo, 0, v10
        v_fma_f32 v10, -v9, v7, v6
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v8, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v10
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v9, vcc_lo
        v_mov_b32 v6, 1.0
        v_div_scale_f32 v8, null, v7, v7, v6
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v6, v7, v6
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        s_wait_alu 0xfffd
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v5, v8, v7, v6
        v_mov_b32 v15, v5
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lalone
        s_cmp_lg_u32 s45, 0
        s_cbranch_scc1 .Lsummed
        s_mov_b32 s45, 12288
        s_branch .Lscale
.Lalone:
        v_mov_b32 v14, v15
.Lsummed:
        v_lshlrev_b32 v3, 2, v0
        s_and_b32 s46, ttmp9, 15
        v_lshrrev_b32 v128, 5, v3
        v_mul_u32_u24 v141, 1088, v128
        v_and_b32 v128, 7, v3
        v_add_nc_u32 v140, v141, v128
        v_bfe_u32 v128, v3, 4, 1
        v_lshl_add_u32 v140, v128, 3, v140
        v_bfe_u32 v128, v3, 3, 1
        v_lshl_add_u32 v140, v128, 8, v140
        s_wait_alu 0xfffe
        s_lshl_b32 s47, s46, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v140, s47, v140
        s_lshl_b32 s47, s46, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v141, s47, v141
        s_and_b32 s46, ttmp9, 15
        v_lshrrev_b32 v144, 5, v3
        v_mul_u32_u24 v157, 1088, v144
        v_and_b32 v144, 7, v3
        v_add_nc_u32 v156, v157, v144
        v_bfe_u32 v144, v3, 4, 1
        v_lshl_add_u32 v156, v144, 3, v156
        v_bfe_u32 v144, v3, 3, 1
        v_lshl_add_u32 v156, v144, 8, v156
        s_wait_alu 0xfffe
        s_lshl_b32 s47, s46, 4
        s_wait_alu 0xfffe
        v_add_nc_u32 v156, s47, v156
        s_lshl_b32 s47, s46, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v157, s47, v157
        s_lshr_b32 s45, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s46, s45, 104448
        s_cmp_eq_u64 s[48:49], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s46, 0, s46
        s_wait_alu 0xfffe
        s_add_u32 s48, s48, s46
        s_addc_u32 s49, s49, 0
        s_lshr_b32 s45, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s46, s45, 104448
        s_cmp_eq_u64 s[50:51], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s46, 0, s46
        s_wait_alu 0xfffe
        s_add_u32 s50, s50, s46
        s_addc_u32 s51, s51, 0
        s_lshr_b32 s45, ttmp9, 4
        s_wait_alu 0xfffe
        s_mul_i32 s46, s45, 104448
        s_cmp_eq_u64 s[52:53], 0
        s_wait_alu 0xfffe
        s_cselect_b32 s46, 0, s46
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s46
        s_addc_u32 s53, s53, 0
        // s[60:61] is zero where no tile takes the codes of the first read
        s_or_b64 s[60:61], s[48:49], s[50:51]
        s_mov_b32 s58, 0
        ds_load_b128 v[48:51], v2 offset:0
        global_load_dwordx4 v[16:19], v2, s[16:17] offset:0
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_0
        ds_load_b128 v[52:55], v2 offset:12288
        global_load_dwordx4 v[20:23], v2, s[18:19] offset:0
.Lgain1_0:
        ds_load_b128 v[56:59], v2 offset:512
        global_load_dwordx4 v[24:27], v2, s[16:17] offset:512
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_1
        ds_load_b128 v[60:63], v2 offset:12800
        global_load_dwordx4 v[28:31], v2, s[18:19] offset:512
.Lgain1_1:
        ds_load_b128 v[64:67], v2 offset:1024
        global_load_dwordx4 v[32:35], v2, s[16:17] offset:1024
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_2
        ds_load_b128 v[68:71], v2 offset:13312
        global_load_dwordx4 v[36:39], v2, s[18:19] offset:1024
.Lgain1_2:
        ds_load_b128 v[72:75], v2 offset:1536
        global_load_dwordx4 v[40:43], v2, s[16:17] offset:1536
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_3
        ds_load_b128 v[76:79], v2 offset:13824
        global_load_dwordx4 v[44:47], v2, s[18:19] offset:1536
.Lgain1_3:
.Lleaving:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_last0
        s_wait_loadcnt 3
        s_wait_dscnt 3
        s_branch .Lleaving_there0
.Lleaving_last0:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lleaving_there0:
        v_mul_f32 v48, v48, v14
        v_mul_f32 v49, v49, v14
        v_mul_f32 v50, v50, v14
        v_mul_f32 v51, v51, v14
        v_mul_f32 v48, v48, v16
        v_mul_f32 v49, v49, v17
        v_mul_f32 v50, v50, v18
        v_mul_f32 v51, v51, v19
        global_store_dwordx4 v2, v[48:51], s[10:11] offset:0
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lhere0
        global_store_dwordx4 v2, v[48:51], s[56:57] offset:0
.Lhere0:
        s_cmp_eq_u64 s[60:61], 0
        s_cbranch_scc1 .Lplain0_0
        v_maximum_f32 v130, |v48|, |v49|
        v_maximum3_f32 v130, v130, |v50|, |v51|
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v131, 0x46fefe00
        v_div_scale_f32 v132, null, v131, v131, v130
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v130, v131, v130
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v128, v132, v131, v130
        v_div_scale_f32 v132, null, v130, v130, v131
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v131, v130, v131
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v129, v132, v130, v131
        v_cmp_class_f32 s46, v130, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v130
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v128, v128, 0, s47
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, s46
        v_mul_f32 v48, v48, v129
        v_mul_f32 v49, v49, v129
        v_mul_f32 v50, v50, v129
        v_mul_f32 v51, v51, v129
        v_add_f32 v48, 0x4b400080, v48
        v_add_f32 v49, 0x4b400080, v49
        v_add_f32 v50, 0x4b400080, v50
        v_add_f32 v51, 0x4b400080, v51
        v_perm_b32 v136, v49, v48, 0x0c0c0501
        v_perm_b32 v132, v51, v50, 0x05010c0c
        v_or_b32 v136, v136, v132
        v_perm_b32 v138, v49, v48, 0x0c0c0400
        v_perm_b32 v132, v51, v50, 0x04000c0c
        v_or_b32 v138, v138, v132
        v_xor_b32 v138, 0x80808080, v138
        v_mov_b32 v131, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v136, v136, v131, vcc_lo
        v_cndmask_b32 v138, v138, v131, vcc_lo
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Lpast48_0
        global_store_dword v140, v136, s[48:49] offset:64
        global_store_dword v140, v138, s[48:49] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[48:49]
        s_mov_b32 exec_lo, -1
.Lpast48_0:
        s_cmp_eq_u64 s[50:51], 0
        s_cbranch_scc1 .Lpast50_0
        global_store_dword v140, v136, s[50:51] offset:64
        global_store_dword v140, v138, s[50:51] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[50:51]
        s_mov_b32 exec_lo, -1
.Lpast50_0:
        v_add_nc_u32 v140, 4352, v140
        v_add_nc_u32 v141, 4352, v141
.Lplain0_0:
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lleft0
        v_mul_f32 v52, v52, v15
        v_mul_f32 v53, v53, v15
        v_mul_f32 v54, v54, v15
        v_mul_f32 v55, v55, v15
        v_mul_f32 v52, v52, v20
        v_mul_f32 v53, v53, v21
        v_mul_f32 v54, v54, v22
        v_mul_f32 v55, v55, v23
        global_store_dwordx4 v2, v[52:55], s[12:13] offset:0
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lplain1_0
        v_maximum_f32 v146, |v52|, |v53|
        v_maximum3_f32 v146, v146, |v54|, |v55|
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v147, 0x46fefe00
        v_div_scale_f32 v148, null, v147, v147, v146
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v146, v147, v146
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v144, v148, v147, v146
        v_div_scale_f32 v148, null, v146, v146, v147
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v147, v146, v147
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v145, v148, v146, v147
        v_cmp_class_f32 s46, v146, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v146
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v144, v144, 0, s47
        v_cndmask_b32_e64 v144, v144, 0x7fc00000, s46
        v_mul_f32 v52, v52, v145
        v_mul_f32 v53, v53, v145
        v_mul_f32 v54, v54, v145
        v_mul_f32 v55, v55, v145
        v_add_f32 v52, 0x4b400080, v52
        v_add_f32 v53, 0x4b400080, v53
        v_add_f32 v54, 0x4b400080, v54
        v_add_f32 v55, 0x4b400080, v55
        v_perm_b32 v152, v53, v52, 0x0c0c0501
        v_perm_b32 v148, v55, v54, 0x05010c0c
        v_or_b32 v152, v152, v148
        v_perm_b32 v154, v53, v52, 0x0c0c0400
        v_perm_b32 v148, v55, v54, 0x04000c0c
        v_or_b32 v154, v154, v148
        v_xor_b32 v154, 0x80808080, v154
        v_mov_b32 v147, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v152, v152, v147, vcc_lo
        v_cndmask_b32 v154, v154, v147, vcc_lo
        global_store_dword v156, v152, s[52:53] offset:64
        global_store_dword v156, v154, s[52:53] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v157, v144, s[52:53]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v156, 4352, v156
        v_add_nc_u32 v157, 4352, v157
.Lplain1_0:
.Lleft0:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_past0
        ds_load_b128 v[48:51], v2 offset:2048
        global_load_dwordx4 v[16:19], v2, s[16:17] offset:2048
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_4
        ds_load_b128 v[52:55], v2 offset:14336
        global_load_dwordx4 v[20:23], v2, s[18:19] offset:2048
.Lgain1_4:
.Lleaving_past0:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_last1
        s_wait_loadcnt 3
        s_wait_dscnt 3
        s_branch .Lleaving_there1
.Lleaving_last1:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lleaving_there1:
        v_mul_f32 v56, v56, v14
        v_mul_f32 v57, v57, v14
        v_mul_f32 v58, v58, v14
        v_mul_f32 v59, v59, v14
        v_mul_f32 v56, v56, v24
        v_mul_f32 v57, v57, v25
        v_mul_f32 v58, v58, v26
        v_mul_f32 v59, v59, v27
        global_store_dwordx4 v2, v[56:59], s[10:11] offset:512
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lhere1
        global_store_dwordx4 v2, v[56:59], s[56:57] offset:512
.Lhere1:
        s_cmp_eq_u64 s[60:61], 0
        s_cbranch_scc1 .Lplain0_1
        v_maximum_f32 v130, |v56|, |v57|
        v_maximum3_f32 v130, v130, |v58|, |v59|
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v131, 0x46fefe00
        v_div_scale_f32 v132, null, v131, v131, v130
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v130, v131, v130
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v128, v132, v131, v130
        v_div_scale_f32 v132, null, v130, v130, v131
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v131, v130, v131
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v129, v132, v130, v131
        v_cmp_class_f32 s46, v130, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v130
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v128, v128, 0, s47
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, s46
        v_mul_f32 v56, v56, v129
        v_mul_f32 v57, v57, v129
        v_mul_f32 v58, v58, v129
        v_mul_f32 v59, v59, v129
        v_add_f32 v56, 0x4b400080, v56
        v_add_f32 v57, 0x4b400080, v57
        v_add_f32 v58, 0x4b400080, v58
        v_add_f32 v59, 0x4b400080, v59
        v_perm_b32 v136, v57, v56, 0x0c0c0501
        v_perm_b32 v132, v59, v58, 0x05010c0c
        v_or_b32 v136, v136, v132
        v_perm_b32 v138, v57, v56, 0x0c0c0400
        v_perm_b32 v132, v59, v58, 0x04000c0c
        v_or_b32 v138, v138, v132
        v_xor_b32 v138, 0x80808080, v138
        v_mov_b32 v131, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v136, v136, v131, vcc_lo
        v_cndmask_b32 v138, v138, v131, vcc_lo
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Lpast48_1
        global_store_dword v140, v136, s[48:49] offset:64
        global_store_dword v140, v138, s[48:49] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[48:49]
        s_mov_b32 exec_lo, -1
.Lpast48_1:
        s_cmp_eq_u64 s[50:51], 0
        s_cbranch_scc1 .Lpast50_1
        global_store_dword v140, v136, s[50:51] offset:64
        global_store_dword v140, v138, s[50:51] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[50:51]
        s_mov_b32 exec_lo, -1
.Lpast50_1:
        v_add_nc_u32 v140, 4352, v140
        v_add_nc_u32 v141, 4352, v141
.Lplain0_1:
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lleft1
        v_mul_f32 v60, v60, v15
        v_mul_f32 v61, v61, v15
        v_mul_f32 v62, v62, v15
        v_mul_f32 v63, v63, v15
        v_mul_f32 v60, v60, v28
        v_mul_f32 v61, v61, v29
        v_mul_f32 v62, v62, v30
        v_mul_f32 v63, v63, v31
        global_store_dwordx4 v2, v[60:63], s[12:13] offset:512
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lplain1_1
        v_maximum_f32 v146, |v60|, |v61|
        v_maximum3_f32 v146, v146, |v62|, |v63|
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v147, 0x46fefe00
        v_div_scale_f32 v148, null, v147, v147, v146
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v146, v147, v146
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v144, v148, v147, v146
        v_div_scale_f32 v148, null, v146, v146, v147
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v147, v146, v147
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v145, v148, v146, v147
        v_cmp_class_f32 s46, v146, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v146
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v144, v144, 0, s47
        v_cndmask_b32_e64 v144, v144, 0x7fc00000, s46
        v_mul_f32 v60, v60, v145
        v_mul_f32 v61, v61, v145
        v_mul_f32 v62, v62, v145
        v_mul_f32 v63, v63, v145
        v_add_f32 v60, 0x4b400080, v60
        v_add_f32 v61, 0x4b400080, v61
        v_add_f32 v62, 0x4b400080, v62
        v_add_f32 v63, 0x4b400080, v63
        v_perm_b32 v152, v61, v60, 0x0c0c0501
        v_perm_b32 v148, v63, v62, 0x05010c0c
        v_or_b32 v152, v152, v148
        v_perm_b32 v154, v61, v60, 0x0c0c0400
        v_perm_b32 v148, v63, v62, 0x04000c0c
        v_or_b32 v154, v154, v148
        v_xor_b32 v154, 0x80808080, v154
        v_mov_b32 v147, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v152, v152, v147, vcc_lo
        v_cndmask_b32 v154, v154, v147, vcc_lo
        global_store_dword v156, v152, s[52:53] offset:64
        global_store_dword v156, v154, s[52:53] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v157, v144, s[52:53]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v156, 4352, v156
        v_add_nc_u32 v157, 4352, v157
.Lplain1_1:
.Lleft1:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_past1
        ds_load_b128 v[56:59], v2 offset:2560
        global_load_dwordx4 v[24:27], v2, s[16:17] offset:2560
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_5
        ds_load_b128 v[60:63], v2 offset:14848
        global_load_dwordx4 v[28:31], v2, s[18:19] offset:2560
.Lgain1_5:
.Lleaving_past1:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_last2
        s_wait_loadcnt 3
        s_wait_dscnt 3
        s_branch .Lleaving_there2
.Lleaving_last2:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lleaving_there2:
        v_mul_f32 v64, v64, v14
        v_mul_f32 v65, v65, v14
        v_mul_f32 v66, v66, v14
        v_mul_f32 v67, v67, v14
        v_mul_f32 v64, v64, v32
        v_mul_f32 v65, v65, v33
        v_mul_f32 v66, v66, v34
        v_mul_f32 v67, v67, v35
        global_store_dwordx4 v2, v[64:67], s[10:11] offset:1024
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lhere2
        global_store_dwordx4 v2, v[64:67], s[56:57] offset:1024
.Lhere2:
        s_cmp_eq_u64 s[60:61], 0
        s_cbranch_scc1 .Lplain0_2
        v_maximum_f32 v130, |v64|, |v65|
        v_maximum3_f32 v130, v130, |v66|, |v67|
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v131, 0x46fefe00
        v_div_scale_f32 v132, null, v131, v131, v130
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v130, v131, v130
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v128, v132, v131, v130
        v_div_scale_f32 v132, null, v130, v130, v131
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v131, v130, v131
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v129, v132, v130, v131
        v_cmp_class_f32 s46, v130, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v130
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v128, v128, 0, s47
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, s46
        v_mul_f32 v64, v64, v129
        v_mul_f32 v65, v65, v129
        v_mul_f32 v66, v66, v129
        v_mul_f32 v67, v67, v129
        v_add_f32 v64, 0x4b400080, v64
        v_add_f32 v65, 0x4b400080, v65
        v_add_f32 v66, 0x4b400080, v66
        v_add_f32 v67, 0x4b400080, v67
        v_perm_b32 v136, v65, v64, 0x0c0c0501
        v_perm_b32 v132, v67, v66, 0x05010c0c
        v_or_b32 v136, v136, v132
        v_perm_b32 v138, v65, v64, 0x0c0c0400
        v_perm_b32 v132, v67, v66, 0x04000c0c
        v_or_b32 v138, v138, v132
        v_xor_b32 v138, 0x80808080, v138
        v_mov_b32 v131, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v136, v136, v131, vcc_lo
        v_cndmask_b32 v138, v138, v131, vcc_lo
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Lpast48_2
        global_store_dword v140, v136, s[48:49] offset:64
        global_store_dword v140, v138, s[48:49] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[48:49]
        s_mov_b32 exec_lo, -1
.Lpast48_2:
        s_cmp_eq_u64 s[50:51], 0
        s_cbranch_scc1 .Lpast50_2
        global_store_dword v140, v136, s[50:51] offset:64
        global_store_dword v140, v138, s[50:51] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[50:51]
        s_mov_b32 exec_lo, -1
.Lpast50_2:
        v_add_nc_u32 v140, 4352, v140
        v_add_nc_u32 v141, 4352, v141
.Lplain0_2:
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lleft2
        v_mul_f32 v68, v68, v15
        v_mul_f32 v69, v69, v15
        v_mul_f32 v70, v70, v15
        v_mul_f32 v71, v71, v15
        v_mul_f32 v68, v68, v36
        v_mul_f32 v69, v69, v37
        v_mul_f32 v70, v70, v38
        v_mul_f32 v71, v71, v39
        global_store_dwordx4 v2, v[68:71], s[12:13] offset:1024
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lplain1_2
        v_maximum_f32 v146, |v68|, |v69|
        v_maximum3_f32 v146, v146, |v70|, |v71|
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v147, 0x46fefe00
        v_div_scale_f32 v148, null, v147, v147, v146
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v146, v147, v146
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v144, v148, v147, v146
        v_div_scale_f32 v148, null, v146, v146, v147
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v147, v146, v147
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v145, v148, v146, v147
        v_cmp_class_f32 s46, v146, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v146
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v144, v144, 0, s47
        v_cndmask_b32_e64 v144, v144, 0x7fc00000, s46
        v_mul_f32 v68, v68, v145
        v_mul_f32 v69, v69, v145
        v_mul_f32 v70, v70, v145
        v_mul_f32 v71, v71, v145
        v_add_f32 v68, 0x4b400080, v68
        v_add_f32 v69, 0x4b400080, v69
        v_add_f32 v70, 0x4b400080, v70
        v_add_f32 v71, 0x4b400080, v71
        v_perm_b32 v152, v69, v68, 0x0c0c0501
        v_perm_b32 v148, v71, v70, 0x05010c0c
        v_or_b32 v152, v152, v148
        v_perm_b32 v154, v69, v68, 0x0c0c0400
        v_perm_b32 v148, v71, v70, 0x04000c0c
        v_or_b32 v154, v154, v148
        v_xor_b32 v154, 0x80808080, v154
        v_mov_b32 v147, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v152, v152, v147, vcc_lo
        v_cndmask_b32 v154, v154, v147, vcc_lo
        global_store_dword v156, v152, s[52:53] offset:64
        global_store_dword v156, v154, s[52:53] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v157, v144, s[52:53]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v156, 4352, v156
        v_add_nc_u32 v157, 4352, v157
.Lplain1_2:
.Lleft2:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_past2
        ds_load_b128 v[64:67], v2 offset:3072
        global_load_dwordx4 v[32:35], v2, s[16:17] offset:3072
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_6
        ds_load_b128 v[68:71], v2 offset:15360
        global_load_dwordx4 v[36:39], v2, s[18:19] offset:3072
.Lgain1_6:
.Lleaving_past2:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_last3
        s_wait_loadcnt 3
        s_wait_dscnt 3
        s_branch .Lleaving_there3
.Lleaving_last3:
        s_wait_loadcnt 0
        s_wait_dscnt 0
.Lleaving_there3:
        v_mul_f32 v72, v72, v14
        v_mul_f32 v73, v73, v14
        v_mul_f32 v74, v74, v14
        v_mul_f32 v75, v75, v14
        v_mul_f32 v72, v72, v40
        v_mul_f32 v73, v73, v41
        v_mul_f32 v74, v74, v42
        v_mul_f32 v75, v75, v43
        global_store_dwordx4 v2, v[72:75], s[10:11] offset:1536
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lhere3
        global_store_dwordx4 v2, v[72:75], s[56:57] offset:1536
.Lhere3:
        s_cmp_eq_u64 s[60:61], 0
        s_cbranch_scc1 .Lplain0_3
        v_maximum_f32 v130, |v72|, |v73|
        v_maximum3_f32 v130, v130, |v74|, |v75|
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v130, v130, v130 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v131, 0x46fefe00
        v_div_scale_f32 v132, null, v131, v131, v130
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v130, v131, v130
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v128, v132, v131, v130
        v_div_scale_f32 v132, null, v130, v130, v131
        v_rcp_f32 v133, v132
        v_xor_b32 v132, 0x80000000, v132
        v_fma_f32 v134, v132, v133, 1.0
        v_fmac_f32 v133, v134, v133
        v_div_scale_f32 v134, vcc_lo, v131, v130, v131
        v_mul_f32 v135, v134, v133
        v_fma_f32 v136, v132, v135, v134
        v_fmac_f32 v135, v136, v133
        v_fmac_f32 v134, v132, v135
        s_wait_alu 0xfffd
        v_div_fmas_f32 v132, v134, v133, v135
        v_div_fixup_f32 v129, v132, v130, v131
        v_cmp_class_f32 s46, v130, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v130
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v128, v128, 0, s47
        v_cndmask_b32_e64 v128, v128, 0x7fc00000, s46
        v_mul_f32 v72, v72, v129
        v_mul_f32 v73, v73, v129
        v_mul_f32 v74, v74, v129
        v_mul_f32 v75, v75, v129
        v_add_f32 v72, 0x4b400080, v72
        v_add_f32 v73, 0x4b400080, v73
        v_add_f32 v74, 0x4b400080, v74
        v_add_f32 v75, 0x4b400080, v75
        v_perm_b32 v136, v73, v72, 0x0c0c0501
        v_perm_b32 v132, v75, v74, 0x05010c0c
        v_or_b32 v136, v136, v132
        v_perm_b32 v138, v73, v72, 0x0c0c0400
        v_perm_b32 v132, v75, v74, 0x04000c0c
        v_or_b32 v138, v138, v132
        v_xor_b32 v138, 0x80808080, v138
        v_mov_b32 v131, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v136, v136, v131, vcc_lo
        v_cndmask_b32 v138, v138, v131, vcc_lo
        s_cmp_eq_u64 s[48:49], 0
        s_cbranch_scc1 .Lpast48_3
        global_store_dword v140, v136, s[48:49] offset:64
        global_store_dword v140, v138, s[48:49] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[48:49]
        s_mov_b32 exec_lo, -1
.Lpast48_3:
        s_cmp_eq_u64 s[50:51], 0
        s_cbranch_scc1 .Lpast50_3
        global_store_dword v140, v136, s[50:51] offset:64
        global_store_dword v140, v138, s[50:51] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v141, v128, s[50:51]
        s_mov_b32 exec_lo, -1
.Lpast50_3:
        v_add_nc_u32 v140, 4352, v140
        v_add_nc_u32 v141, 4352, v141
.Lplain0_3:
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lleft3
        v_mul_f32 v76, v76, v15
        v_mul_f32 v77, v77, v15
        v_mul_f32 v78, v78, v15
        v_mul_f32 v79, v79, v15
        v_mul_f32 v76, v76, v44
        v_mul_f32 v77, v77, v45
        v_mul_f32 v78, v78, v46
        v_mul_f32 v79, v79, v47
        global_store_dwordx4 v2, v[76:79], s[12:13] offset:1536
        s_cmp_eq_u64 s[52:53], 0
        s_cbranch_scc1 .Lplain1_3
        v_maximum_f32 v146, |v76|, |v77|
        v_maximum3_f32 v146, v146, |v78|, |v79|
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:2 row_mask:0xf bank_mask:0xf
        v_maximum_f32_e64_dpp v146, v146, v146 row_xmask:1 row_mask:0xf bank_mask:0xf
        v_mov_b32 v147, 0x46fefe00
        v_div_scale_f32 v148, null, v147, v147, v146
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v146, v147, v146
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v144, v148, v147, v146
        v_div_scale_f32 v148, null, v146, v146, v147
        v_rcp_f32 v149, v148
        v_xor_b32 v148, 0x80000000, v148
        v_fma_f32 v150, v148, v149, 1.0
        v_fmac_f32 v149, v150, v149
        v_div_scale_f32 v150, vcc_lo, v147, v146, v147
        v_mul_f32 v151, v150, v149
        v_fma_f32 v152, v148, v151, v150
        v_fmac_f32 v151, v152, v149
        v_fmac_f32 v150, v148, v151
        s_wait_alu 0xfffd
        v_div_fmas_f32 v148, v150, v149, v151
        v_div_fixup_f32 v145, v148, v146, v147
        v_cmp_class_f32 s46, v146, 0x203
        v_cmp_gt_f32 s47, 0x0d800000, v146
        s_or_b32 vcc_lo, s46, s47
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v144, v144, 0, s47
        v_cndmask_b32_e64 v144, v144, 0x7fc00000, s46
        v_mul_f32 v76, v76, v145
        v_mul_f32 v77, v77, v145
        v_mul_f32 v78, v78, v145
        v_mul_f32 v79, v79, v145
        v_add_f32 v76, 0x4b400080, v76
        v_add_f32 v77, 0x4b400080, v77
        v_add_f32 v78, 0x4b400080, v78
        v_add_f32 v79, 0x4b400080, v79
        v_perm_b32 v152, v77, v76, 0x0c0c0501
        v_perm_b32 v148, v79, v78, 0x05010c0c
        v_or_b32 v152, v152, v148
        v_perm_b32 v154, v77, v76, 0x0c0c0400
        v_perm_b32 v148, v79, v78, 0x04000c0c
        v_or_b32 v154, v154, v148
        v_xor_b32 v154, 0x80808080, v154
        v_mov_b32 v147, 0
        s_wait_alu 0xfffe
        v_cndmask_b32 v152, v152, v147, vcc_lo
        v_cndmask_b32 v154, v154, v147, vcc_lo
        global_store_dword v156, v152, s[52:53] offset:64
        global_store_dword v156, v154, s[52:53] offset:576
        s_mov_b32 exec_lo, 0x01010101
        global_store_dword v157, v144, s[52:53]
        s_mov_b32 exec_lo, -1
        v_add_nc_u32 v156, 4352, v156
        v_add_nc_u32 v157, 4352, v157
.Lplain1_3:
.Lleft3:
        s_cmp_eq_u32 s58, 5
        s_cbranch_scc1 .Lleaving_past3
        ds_load_b128 v[72:75], v2 offset:3584
        global_load_dwordx4 v[40:43], v2, s[16:17] offset:3584
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lgain1_7
        ds_load_b128 v[76:79], v2 offset:15872
        global_load_dwordx4 v[44:47], v2, s[18:19] offset:3584
.Lgain1_7:
.Lleaving_past3:
        v_add_nc_u32 v1, 6144, v1
        v_add_nc_u32 v2, 2048, v2
        s_add_u32 s58, s58, 1
        s_cmp_lt_u32 s58, 6
        s_cbranch_scc1 .Lleaving
        v_subrev_nc_u32 v1, 36864, v1
        v_subrev_nc_u32 v2, 12288, v2
        s_endpgm
