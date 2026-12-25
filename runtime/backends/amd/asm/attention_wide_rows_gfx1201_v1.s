// =============================================================================
// File: attention_wide_rows_gfx1201_v1.s
// Description: Project-owned gfx1201 attention over a head of two hundred and fifty-six for the hybrid engine's verify pass: one workgroup answers up to four consecutive rows of one seat for one query head, reading each position of the seat's half-precision cache once for every row, and every row's arithmetic is the wide attention's own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_wide_rows_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] answer, s[6:7] query, s[8:9] keys, s[10:11] values, s12 row zero's reach,
        // s13 heads, s14 query heads a key head, s15 cache row, s16 the scale with log2 e,
        // s[54:55] row zero's block table row, s[60:61] the attention's row table, and from
        // 0x78 the run table: a run's first row of the pass and its count
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dword s16, s[0:1], 0x30
        s_load_dwordx2 s[54:55], s[0:1], 0x70
        s_load_dwordx2 s[60:61], s[0:1], 0x60
        // s[64:65] the rows the slices publish, s[66:67] their maxima and totals, s[68:69]
        // the counter each head announces itself through, s70 slices and s71 positions to a
        // slice (row zero's), s72 the slices of the grid
        s_load_dwordx4 s[64:67], s[0:1], 0x40
        s_load_dwordx4 s[68:71], s[0:1], 0x50
        s_load_dword s72, s[0:1], 0x3c
        s_wait_kmcnt 0x0
        // the identifier: the run times the grid's slices, plus the slice, times the heads,
        // plus the head
        s_mov_b32 s73, s13
        s_mov_b32 s26, ttmp9
        v_mov_b32 v18, s26
        v_cvt_f32_u32 v16, s13
        v_rcp_iflag_f32 v16, v16
        s_nop 1
        v_mul_f32 v16, 0x3f7ffffc, v16
        v_cvt_f32_u32 v17, v18
        v_mul_f32 v16, v17, v16
        v_trunc_f32 v16, v16
        v_cvt_u32_f32 v16, v16
        v_mul_lo_u32 v17, s13, v16
        v_sub_u32 v17, v18, v17
        v_cmp_ge_u32 vcc_lo, v17, s13
        v_mov_b32 v18, s13
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_sub_u32 v17, v17, v18
        v_mov_b32 v18, 1
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_add_u32 v16, v16, v18
        v_readfirstlane_b32 s34, v16
        v_readfirstlane_b32 s24, v17
        s_max_u32 s72, s72, 1
        v_mov_b32 v18, s34
        v_cvt_f32_u32 v16, s72
        v_rcp_iflag_f32 v16, v16
        s_nop 1
        v_mul_f32 v16, 0x3f7ffffc, v16
        v_cvt_f32_u32 v17, v18
        v_mul_f32 v16, v17, v16
        v_trunc_f32 v16, v16
        v_cvt_u32_f32 v16, v16
        v_mul_lo_u32 v17, s72, v16
        v_sub_u32 v17, v18, v17
        v_cmp_ge_u32 vcc_lo, v17, s72
        v_mov_b32 v18, s72
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_sub_u32 v17, v17, v18
        v_mov_b32 v18, 1
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_add_u32 v16, v16, v18
        v_readfirstlane_b32 s34, v16
        v_readfirstlane_b32 s74, v17
        s_lshl_b32 s39, s34, 2
        s_add_u32 s39, s39, 0x78
        s_load_dword s35, s[0:1], s39
        s_wait_kmcnt 0x0
        s_and_b32 s36, s35, 0xffff
        s_lshr_b32 s37, s35, 16
        // the run's first row: its reach and its seat's row of the block table, as the fold's
        // deltas against row zero (slots seven and ten), as the wide attention applies them
        s_lshl_b32 s38, s36, 7
        s_add_u32 s60, s60, s38
        s_addc_u32 s61, s61, 0
        s_load_dword s38, s[60:61], 0x38
        s_load_dwordx2 s[56:57], s[60:61], 0x50
        s_load_dword s77, s[60:61], 0x40
        s_load_dword s78, s[60:61], 0x48
        s_wait_kmcnt 0x0
        s_add_u32 s12, s12, s38
        s_add_u32 s54, s54, s56
        s_addc_u32 s55, s55, s57
        // the run's slice count and positions to a slice: every row of a run shares them
        s_add_u32 s71, s71, s77
        s_add_u32 s70, s70, s78
        // a slice past the run's own count is nothing, and leaves before it is anything
        s_cmp_ge_u32 s74, s70
        s_cbranch_scc0 .Lslicekept
        s_endpgm
.Lslicekept:
        // where the slice begins and the position it ends before; one slice is all of it
        s_mul_i32 s75, s74, s71
        s_add_u32 s76, s75, s71
        s_cmp_gt_u32 s70, 1
        s_cselect_b32 s75, s75, 0
        s_cselect_b32 s76, s76, -1
        // every row's reach, its index clamped to the run's last row so a register set past
        // the count reads a real row and is never folded; s13 becomes the farthest reach
        s_sub_u32 s33, s37, 1
        s_min_u32 s38, s33, 0
        s_wait_alu 0xfffe
        s_add_u32 s88, s12, s38
        s_min_u32 s88, s88, s76
        s_min_u32 s38, s33, 1
        s_add_u32 s89, s12, s38
        s_min_u32 s89, s89, s76
        s_min_u32 s38, s33, 2
        s_add_u32 s90, s12, s38
        s_min_u32 s90, s90, s76
        s_min_u32 s38, s33, 3
        s_add_u32 s91, s12, s38
        s_min_u32 s91, s91, s76
        s_mov_b32 s25, s13
        s_add_u32 s13, s12, s33
        // the bounds of the walk: row zero's and the farthest reach, inside the slice
        s_wait_alu 0xfffe
        s_min_u32 s13, s13, s76
        s_min_u32 s12, s12, s76
        // one row of the query or the answer: every head, two hundred and fifty-six floats each
        s_mul_i32 s28, s25, 1024
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s19, v2
        v_lshlrev_b32 v3, 3, v1
        // each row's query, scaled as the wide attention scales it
        s_min_u32 s38, s33, 0
        s_add_u32 s38, s38, s36
        s_mul_i32 s38, s38, s28
        s_mul_i32 s20, s24, 1024
        s_add_u32 s38, s38, s20
        v_lshlrev_b32 v4, 2, v3
        v_add_u32 v4, s38, v4
        global_load_dwordx4 v[56:59], v4, s[6:7]
        global_load_dwordx4 v[60:63], v4, s[6:7] offset:16
        s_min_u32 s38, s33, 1
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, s28
        s_mul_i32 s20, s24, 1024
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s20
        v_lshlrev_b32 v4, 2, v3
        s_wait_alu 0xfffe
        v_add_u32 v4, s38, v4
        global_load_dwordx4 v[80:83], v4, s[6:7]
        global_load_dwordx4 v[84:87], v4, s[6:7] offset:16
        s_min_u32 s38, s33, 2
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, s28
        s_mul_i32 s20, s24, 1024
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s20
        v_lshlrev_b32 v4, 2, v3
        s_wait_alu 0xfffe
        v_add_u32 v4, s38, v4
        global_load_dwordx4 v[104:107], v4, s[6:7]
        global_load_dwordx4 v[108:111], v4, s[6:7] offset:16
        s_min_u32 s38, s33, 3
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, s28
        s_mul_i32 s20, s24, 1024
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s20
        v_lshlrev_b32 v4, 2, v3
        s_wait_alu 0xfffe
        v_add_u32 v4, s38, v4
        global_load_dwordx4 v[128:131], v4, s[6:7]
        global_load_dwordx4 v[132:135], v4, s[6:7] offset:16
        s_wait_loadcnt 0x0
        v_mul_f32 v56, s16, v56
        v_mul_f32 v57, s16, v57
        v_mul_f32 v58, s16, v58
        v_mul_f32 v59, s16, v59
        v_mul_f32 v60, s16, v60
        v_mul_f32 v61, s16, v61
        v_mul_f32 v62, s16, v62
        v_mul_f32 v63, s16, v63
        v_mov_b32 v72, 0xff800000
        v_mov_b32 v73, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mul_f32 v80, s16, v80
        v_mul_f32 v81, s16, v81
        v_mul_f32 v82, s16, v82
        v_mul_f32 v83, s16, v83
        v_mul_f32 v84, s16, v84
        v_mul_f32 v85, s16, v85
        v_mul_f32 v86, s16, v86
        v_mul_f32 v87, s16, v87
        v_mov_b32 v96, 0xff800000
        v_mov_b32 v97, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mul_f32 v104, s16, v104
        v_mul_f32 v105, s16, v105
        v_mul_f32 v106, s16, v106
        v_mul_f32 v107, s16, v107
        v_mul_f32 v108, s16, v108
        v_mul_f32 v109, s16, v109
        v_mul_f32 v110, s16, v110
        v_mul_f32 v111, s16, v111
        v_mov_b32 v120, 0xff800000
        v_mov_b32 v121, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        v_mul_f32 v128, s16, v128
        v_mul_f32 v129, s16, v129
        v_mul_f32 v130, s16, v130
        v_mul_f32 v131, s16, v131
        v_mul_f32 v132, s16, v132
        v_mul_f32 v133, s16, v133
        v_mul_f32 v134, s16, v134
        v_mul_f32 v135, s16, v135
        v_mov_b32 v144, 0xff800000
        v_mov_b32 v145, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        // the key head this query head shares, and this lane's elements of it
        v_mov_b32 v18, s24
        v_cvt_f32_u32 v16, s14
        v_rcp_iflag_f32 v16, v16
        s_nop 1
        v_mul_f32 v16, 0x3f7ffffc, v16
        v_cvt_f32_u32 v17, v18
        v_mul_f32 v16, v17, v16
        v_trunc_f32 v16, v16
        v_cvt_u32_f32 v16, v16
        v_mul_lo_u32 v17, s14, v16
        v_sub_u32 v17, v18, v17
        v_cmp_ge_u32 vcc_lo, v17, s14
        v_mov_b32 v18, s14
        s_wait_alu 0xfffd
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_sub_u32 v17, v17, v18
        v_mov_b32 v18, 1
        v_cndmask_b32 v18, 0, v18, vcc_lo
        v_add_u32 v16, v16, v18
        v_readfirstlane_b32 s25, v16
        s_mul_i32 s26, s25, 256
        s_wait_alu 0xfffe
        v_add_u32 v5, s26, v3
        // the walk starts where the slice starts, a wave a position
        s_add_u32 s30, s75, s19
        s_cmp_eq_u32 s37, 1
        s_cbranch_scc1 .Lwide1
        s_cmp_eq_u32 s37, 2
        s_cbranch_scc1 .Lwide2
        s_cmp_eq_u32 s37, 3
        s_cbranch_scc1 .Lwide3
        s_branch .Lwide4
.Lwide1:
        s_add_u32 s33, s30, 41
        s_cmp_gt_u32 s33, s12
        s_cbranch_scc1 .Lposition1
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_add_u32 s50, s30, 8
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[16:19], v7, s[8:9]
        global_load_dwordx4 v[20:23], v7, s[10:11]
        s_add_u32 s50, s30, 16
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[24:27], v7, s[8:9]
        global_load_dwordx4 v[28:31], v7, s[10:11]
        s_add_u32 s50, s30, 24
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[32:35], v7, s[8:9]
        global_load_dwordx4 v[36:39], v7, s[10:11]
        s_add_u32 s50, s30, 32
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[40:43], v7, s[8:9]
        global_load_dwordx4 v[44:47], v7, s[10:11]
        s_add_u32 s50, s30, 40
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[48:51], v7, s[8:9]
        global_load_dwordx4 v[52:55], v7, s[10:11]
        s_wait_loadcnt 0x0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld1_0_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld1_0_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v16, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v17, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v17, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v18, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v18, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v19, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v19, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld1_1_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld1_1_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v20, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v20, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v21, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v21, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v22, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v22, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v23, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v23, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v24, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v25, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v25, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v26, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v26, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v27, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld1_2_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld1_2_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v28, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v28, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v29, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v29, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v30, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v30, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v31, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v31, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v32, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v33, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v33, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v34, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v34, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v35, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v35, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld1_3_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld1_3_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v36, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v36, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v37, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v37, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v38, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v38, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v39, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v39, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v40, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v41, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v41, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v42, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v42, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v43, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld1_4_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld1_4_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v44, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v44, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v45, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v45, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v46, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v46, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v47, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v47, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v48, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v49, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v49, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v50, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v50, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v51, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v51, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld1_5_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld1_5_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v52, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v52, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v53, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v53, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v54, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v54, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v55, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v55, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s30, s30, 48
        s_branch .Lwide1
        // one position at a time, each row stopping at its own reach
.Lposition1:
        s_cmp_ge_u32 s30, s13
        s_cbranch_scc1 .Lmerge
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_wait_loadcnt 0x0
        s_cmp_ge_u32 s30, s88
        s_cbranch_scc1 .Lbeyond1_0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld1_tail_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld1_tail_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond1_0:
        s_add_u32 s30, s30, 8
        s_branch .Lposition1
.Lwide2:
        s_add_u32 s33, s30, 41
        s_cmp_gt_u32 s33, s12
        s_cbranch_scc1 .Lposition2
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_add_u32 s50, s30, 8
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[16:19], v7, s[8:9]
        global_load_dwordx4 v[20:23], v7, s[10:11]
        s_add_u32 s50, s30, 16
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[24:27], v7, s[8:9]
        global_load_dwordx4 v[28:31], v7, s[10:11]
        s_add_u32 s50, s30, 24
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[32:35], v7, s[8:9]
        global_load_dwordx4 v[36:39], v7, s[10:11]
        s_add_u32 s50, s30, 32
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[40:43], v7, s[8:9]
        global_load_dwordx4 v[44:47], v7, s[10:11]
        s_add_u32 s50, s30, 40
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[48:51], v7, s[8:9]
        global_load_dwordx4 v[52:55], v7, s[10:11]
        s_wait_loadcnt 0x0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v8, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v9, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v9, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v10, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v10, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v11, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v11, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld2_0_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld2_0_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld2_0_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld2_0_1:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v12, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v12, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v13, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v13, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v14, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v14, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v15, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v15, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v16, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v16, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v17, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v17, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v17, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v17, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v18, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v18, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v18, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v18, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v19, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v19, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v19, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v19, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld2_1_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld2_1_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld2_1_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld2_1_1:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v64, v78, v20, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v20, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v20, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v20, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v21, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v21, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v21, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v21, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v22, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v22, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v22, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v22, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v23, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v23, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v23, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v23, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v24, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v24, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v25, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v25, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v25, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v25, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v26, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v26, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v26, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v26, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v27, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v27, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v27, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld2_2_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld2_2_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld2_2_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld2_2_1:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v64, v78, v28, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v28, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v28, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v28, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v29, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v29, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v29, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v29, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v30, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v30, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v30, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v30, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v31, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v31, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v31, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v31, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v32, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v32, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v33, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v33, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v33, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v33, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v34, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v34, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v34, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v34, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v35, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v35, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v35, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v35, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld2_3_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld2_3_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld2_3_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld2_3_1:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v64, v78, v36, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v36, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v36, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v36, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v37, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v37, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v37, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v37, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v38, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v38, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v38, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v38, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v39, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v39, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v39, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v39, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v40, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v40, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v41, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v41, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v41, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v41, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v42, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v42, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v42, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v42, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v43, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v43, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v43, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld2_4_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld2_4_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld2_4_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld2_4_1:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v64, v78, v44, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v44, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v44, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v44, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v45, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v45, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v45, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v45, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v46, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v46, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v46, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v46, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v47, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v47, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v47, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v47, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v48, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v48, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v49, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v49, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v49, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v49, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v50, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v50, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v50, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v50, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v51, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v51, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v51, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v51, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld2_5_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld2_5_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld2_5_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld2_5_1:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v64, v78, v52, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v52, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v52, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v52, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v53, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v53, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v53, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v53, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v54, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v54, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v54, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v54, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v55, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v55, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v55, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v55, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s30, s30, 48
        s_branch .Lwide2
        // one position at a time, each row stopping at its own reach
.Lposition2:
        s_cmp_ge_u32 s30, s13
        s_cbranch_scc1 .Lmerge
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_wait_loadcnt 0x0
        s_cmp_ge_u32 s30, s88
        s_cbranch_scc1 .Lbeyond2_0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld2_tail_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld2_tail_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond2_0:
        s_cmp_ge_u32 s30, s89
        s_cbranch_scc1 .Lbeyond2_1
        v_fma_mix_f32 v98, v80, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v8, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v9, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v9, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v10, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v10, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v11, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v11, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v99, s85
        v_add_f32 v98, v98, v99
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v98, s85
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld2_tail_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld2_tail_1:
        v_sub_f32 v102, v98, v96
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v88, v102, v12, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v12, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v13, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v13, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v14, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v14, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v15, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v15, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond2_1:
        s_add_u32 s30, s30, 8
        s_branch .Lposition2
.Lwide3:
        s_add_u32 s33, s30, 41
        s_cmp_gt_u32 s33, s12
        s_cbranch_scc1 .Lposition3
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_add_u32 s50, s30, 8
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[16:19], v7, s[8:9]
        global_load_dwordx4 v[20:23], v7, s[10:11]
        s_add_u32 s50, s30, 16
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[24:27], v7, s[8:9]
        global_load_dwordx4 v[28:31], v7, s[10:11]
        s_add_u32 s50, s30, 24
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[32:35], v7, s[8:9]
        global_load_dwordx4 v[36:39], v7, s[10:11]
        s_add_u32 s50, s30, 32
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[40:43], v7, s[8:9]
        global_load_dwordx4 v[44:47], v7, s[10:11]
        s_add_u32 s50, s30, 40
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[48:51], v7, s[8:9]
        global_load_dwordx4 v[52:55], v7, s[10:11]
        s_wait_loadcnt 0x0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v8, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v8, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v9, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v9, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v9, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v9, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v10, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v10, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v10, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v10, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v11, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v11, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v11, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v11, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld3_0_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld3_0_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld3_0_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld3_0_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld3_0_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld3_0_2:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v12, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v12, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v12, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v12, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v13, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v13, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v13, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v13, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v14, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v14, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v14, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v15, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v15, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v15, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v15, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v16, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v16, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v16, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v17, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v17, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v17, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v17, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v17, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v17, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v18, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v18, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v18, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v18, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v18, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v18, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v19, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v19, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v19, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v19, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v19, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v19, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld3_1_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld3_1_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld3_1_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld3_1_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld3_1_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld3_1_2:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v64, v78, v20, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v20, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v20, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v20, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v20, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v20, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v21, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v21, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v21, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v21, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v21, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v21, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v22, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v22, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v22, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v22, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v22, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v22, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v23, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v23, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v23, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v23, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v23, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v23, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v24, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v24, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v24, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v25, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v25, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v25, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v25, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v25, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v25, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v26, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v26, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v26, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v26, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v26, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v26, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v27, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v27, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v27, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v27, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v27, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld3_2_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld3_2_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld3_2_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld3_2_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld3_2_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld3_2_2:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v64, v78, v28, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v28, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v28, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v28, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v28, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v28, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v29, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v29, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v29, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v29, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v29, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v29, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v30, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v30, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v30, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v30, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v30, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v30, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v31, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v31, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v31, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v31, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v31, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v31, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v32, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v32, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v32, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v33, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v33, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v33, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v33, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v33, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v33, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v34, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v34, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v34, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v34, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v34, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v34, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v35, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v35, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v35, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v35, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v35, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v35, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld3_3_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld3_3_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld3_3_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld3_3_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld3_3_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld3_3_2:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v64, v78, v36, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v36, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v36, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v36, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v36, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v36, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v37, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v37, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v37, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v37, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v37, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v37, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v38, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v38, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v38, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v38, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v38, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v38, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v39, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v39, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v39, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v39, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v39, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v39, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v40, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v40, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v40, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v41, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v41, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v41, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v41, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v41, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v41, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v42, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v42, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v42, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v42, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v42, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v42, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v43, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v43, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v43, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v43, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v43, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld3_4_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld3_4_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld3_4_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld3_4_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld3_4_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld3_4_2:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v64, v78, v44, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v44, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v44, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v44, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v44, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v44, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v45, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v45, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v45, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v45, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v45, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v45, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v46, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v46, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v46, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v46, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v46, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v46, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v47, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v47, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v47, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v47, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v47, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v47, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v48, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v48, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v48, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v49, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v49, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v49, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v49, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v49, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v49, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v50, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v50, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v50, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v50, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v50, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v50, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v51, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v51, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v51, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v51, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v51, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v51, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld3_5_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld3_5_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld3_5_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld3_5_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld3_5_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld3_5_2:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v64, v78, v52, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v52, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v52, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v52, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v52, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v52, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v53, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v53, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v53, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v53, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v53, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v53, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v54, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v54, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v54, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v54, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v54, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v54, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v55, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v55, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v55, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v55, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v55, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v55, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s30, s30, 48
        s_branch .Lwide3
        // one position at a time, each row stopping at its own reach
.Lposition3:
        s_cmp_ge_u32 s30, s13
        s_cbranch_scc1 .Lmerge
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_wait_loadcnt 0x0
        s_cmp_ge_u32 s30, s88
        s_cbranch_scc1 .Lbeyond3_0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld3_tail_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld3_tail_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond3_0:
        s_cmp_ge_u32 s30, s89
        s_cbranch_scc1 .Lbeyond3_1
        v_fma_mix_f32 v98, v80, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v8, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v9, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v9, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v10, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v10, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v11, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v11, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v99, s85
        v_add_f32 v98, v98, v99
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v98, s85
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld3_tail_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld3_tail_1:
        v_sub_f32 v102, v98, v96
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v88, v102, v12, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v12, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v13, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v13, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v14, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v14, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v15, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v15, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond3_1:
        s_cmp_ge_u32 s30, s90
        s_cbranch_scc1 .Lbeyond3_2
        v_fma_mix_f32 v122, v104, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v8, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v9, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v9, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v10, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v10, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v11, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v11, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v123, s86
        v_add_f32 v122, v122, v123
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v122, s86
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld3_tail_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld3_tail_2:
        v_sub_f32 v126, v122, v120
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v112, v126, v12, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v12, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v13, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v13, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v14, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v15, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v15, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond3_2:
        s_add_u32 s30, s30, 8
        s_branch .Lposition3
.Lwide4:
        s_add_u32 s33, s30, 41
        s_cmp_gt_u32 s33, s12
        s_cbranch_scc1 .Lposition4
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_add_u32 s50, s30, 8
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[16:19], v7, s[8:9]
        global_load_dwordx4 v[20:23], v7, s[10:11]
        s_add_u32 s50, s30, 16
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[24:27], v7, s[8:9]
        global_load_dwordx4 v[28:31], v7, s[10:11]
        s_add_u32 s50, s30, 24
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[32:35], v7, s[8:9]
        global_load_dwordx4 v[36:39], v7, s[10:11]
        s_add_u32 s50, s30, 32
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[40:43], v7, s[8:9]
        global_load_dwordx4 v[44:47], v7, s[10:11]
        s_add_u32 s50, s30, 40
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[48:51], v7, s[8:9]
        global_load_dwordx4 v[52:55], v7, s[10:11]
        s_wait_loadcnt 0x0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v128, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v8, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v8, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v129, v8, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v9, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v9, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v130, v9, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v9, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v9, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v131, v9, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v10, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v10, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v132, v10, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v10, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v10, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v133, v10, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v11, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v11, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v134, v11, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v11, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v11, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v135, v11, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        v_readlane_b32 s87, v146, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_mov_b32 v147, s87
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_add_f32 v146, v146, v147
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        v_readlane_b32 s87, v146, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_mov_b32 v146, s87
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld4_0_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld4_0_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld4_0_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld4_0_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld4_0_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld4_0_2:
        v_add_f32 v148, 0x41000000, v144
        v_cmp_gt_f32 vcc_lo, v146, v148
        s_cbranch_vccz .Lheld4_0_3
        v_sub_f32 v149, v144, v146
        v_exp_f32 v149, v149
        v_mov_b32 v144, v146
        s_nop 1
        v_mul_f32 v145, v145, v149
        v_mul_f32 v136, v136, v149
        v_mul_f32 v137, v137, v149
        v_mul_f32 v138, v138, v149
        v_mul_f32 v139, v139, v149
        v_mul_f32 v140, v140, v149
        v_mul_f32 v141, v141, v149
        v_mul_f32 v142, v142, v149
        v_mul_f32 v143, v143, v149
.Lheld4_0_3:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_sub_f32 v150, v146, v144
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        v_exp_f32 v150, v150
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_add_f32 v145, v145, v150
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v12, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v12, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v150, v12, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v12, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v12, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v150, v12, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v13, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v13, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v150, v13, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v13, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v13, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v150, v13, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v14, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v150, v14, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v14, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v14, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v150, v14, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v15, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v15, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v150, v15, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v15, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v15, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v150, v15, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v128, v16, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v16, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v16, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v16, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v129, v16, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v17, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v17, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v17, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v130, v17, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v17, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v17, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v17, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v131, v17, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v18, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v18, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v18, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v132, v18, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v18, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v18, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v18, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v133, v18, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v19, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v19, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v19, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v134, v19, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v19, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v19, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v19, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v135, v19, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        v_readlane_b32 s87, v146, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_mov_b32 v147, s87
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_add_f32 v146, v146, v147
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        v_readlane_b32 s87, v146, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_mov_b32 v146, s87
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld4_1_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld4_1_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld4_1_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld4_1_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld4_1_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld4_1_2:
        v_add_f32 v148, 0x41000000, v144
        v_cmp_gt_f32 vcc_lo, v146, v148
        s_cbranch_vccz .Lheld4_1_3
        v_sub_f32 v149, v144, v146
        v_exp_f32 v149, v149
        v_mov_b32 v144, v146
        s_nop 1
        v_mul_f32 v145, v145, v149
        v_mul_f32 v136, v136, v149
        v_mul_f32 v137, v137, v149
        v_mul_f32 v138, v138, v149
        v_mul_f32 v139, v139, v149
        v_mul_f32 v140, v140, v149
        v_mul_f32 v141, v141, v149
        v_mul_f32 v142, v142, v149
        v_mul_f32 v143, v143, v149
.Lheld4_1_3:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_sub_f32 v150, v146, v144
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        v_exp_f32 v150, v150
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_add_f32 v145, v145, v150
        v_fma_mix_f32 v64, v78, v20, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v20, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v20, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v150, v20, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v20, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v20, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v20, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v150, v20, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v21, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v21, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v21, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v150, v21, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v21, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v21, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v21, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v150, v21, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v22, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v22, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v22, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v150, v22, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v22, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v22, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v22, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v150, v22, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v23, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v23, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v23, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v150, v23, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v23, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v23, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v23, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v150, v23, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v128, v24, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v24, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v24, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v24, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v129, v24, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v25, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v25, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v25, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v130, v25, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v25, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v25, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v25, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v131, v25, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v26, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v26, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v26, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v132, v26, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v26, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v26, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v26, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v133, v26, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v27, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v27, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v134, v27, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v27, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v27, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v27, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v135, v27, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        v_readlane_b32 s87, v146, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_mov_b32 v147, s87
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_add_f32 v146, v146, v147
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        v_readlane_b32 s87, v146, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_mov_b32 v146, s87
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld4_2_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld4_2_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld4_2_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld4_2_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld4_2_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld4_2_2:
        v_add_f32 v148, 0x41000000, v144
        v_cmp_gt_f32 vcc_lo, v146, v148
        s_cbranch_vccz .Lheld4_2_3
        v_sub_f32 v149, v144, v146
        v_exp_f32 v149, v149
        v_mov_b32 v144, v146
        s_nop 1
        v_mul_f32 v145, v145, v149
        v_mul_f32 v136, v136, v149
        v_mul_f32 v137, v137, v149
        v_mul_f32 v138, v138, v149
        v_mul_f32 v139, v139, v149
        v_mul_f32 v140, v140, v149
        v_mul_f32 v141, v141, v149
        v_mul_f32 v142, v142, v149
        v_mul_f32 v143, v143, v149
.Lheld4_2_3:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_sub_f32 v150, v146, v144
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        v_exp_f32 v150, v150
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_add_f32 v145, v145, v150
        v_fma_mix_f32 v64, v78, v28, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v28, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v28, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v150, v28, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v28, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v28, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v28, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v150, v28, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v29, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v29, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v29, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v150, v29, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v29, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v29, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v29, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v150, v29, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v30, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v30, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v30, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v150, v30, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v30, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v30, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v30, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v150, v30, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v31, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v31, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v31, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v150, v31, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v31, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v31, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v31, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v150, v31, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v128, v32, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v32, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v32, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v32, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v129, v32, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v33, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v33, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v33, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v130, v33, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v33, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v33, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v33, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v131, v33, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v34, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v34, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v34, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v132, v34, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v34, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v34, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v34, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v133, v34, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v35, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v35, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v35, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v134, v35, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v35, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v35, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v35, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v135, v35, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        v_readlane_b32 s87, v146, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_mov_b32 v147, s87
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_add_f32 v146, v146, v147
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        v_readlane_b32 s87, v146, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_mov_b32 v146, s87
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld4_3_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld4_3_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld4_3_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld4_3_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld4_3_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld4_3_2:
        v_add_f32 v148, 0x41000000, v144
        v_cmp_gt_f32 vcc_lo, v146, v148
        s_cbranch_vccz .Lheld4_3_3
        v_sub_f32 v149, v144, v146
        v_exp_f32 v149, v149
        v_mov_b32 v144, v146
        s_nop 1
        v_mul_f32 v145, v145, v149
        v_mul_f32 v136, v136, v149
        v_mul_f32 v137, v137, v149
        v_mul_f32 v138, v138, v149
        v_mul_f32 v139, v139, v149
        v_mul_f32 v140, v140, v149
        v_mul_f32 v141, v141, v149
        v_mul_f32 v142, v142, v149
        v_mul_f32 v143, v143, v149
.Lheld4_3_3:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_sub_f32 v150, v146, v144
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        v_exp_f32 v150, v150
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_add_f32 v145, v145, v150
        v_fma_mix_f32 v64, v78, v36, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v36, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v36, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v150, v36, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v36, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v36, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v36, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v150, v36, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v37, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v37, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v37, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v150, v37, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v37, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v37, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v37, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v150, v37, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v38, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v38, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v38, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v150, v38, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v38, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v38, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v38, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v150, v38, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v39, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v39, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v39, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v150, v39, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v39, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v39, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v39, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v150, v39, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v128, v40, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v40, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v40, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v40, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v129, v40, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v41, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v41, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v41, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v130, v41, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v41, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v41, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v41, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v131, v41, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v42, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v42, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v42, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v132, v42, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v42, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v42, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v42, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v133, v42, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v43, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v43, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v134, v43, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v43, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v43, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v43, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v135, v43, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        v_readlane_b32 s87, v146, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_mov_b32 v147, s87
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_add_f32 v146, v146, v147
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        v_readlane_b32 s87, v146, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_mov_b32 v146, s87
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld4_4_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld4_4_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld4_4_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld4_4_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld4_4_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld4_4_2:
        v_add_f32 v148, 0x41000000, v144
        v_cmp_gt_f32 vcc_lo, v146, v148
        s_cbranch_vccz .Lheld4_4_3
        v_sub_f32 v149, v144, v146
        v_exp_f32 v149, v149
        v_mov_b32 v144, v146
        s_nop 1
        v_mul_f32 v145, v145, v149
        v_mul_f32 v136, v136, v149
        v_mul_f32 v137, v137, v149
        v_mul_f32 v138, v138, v149
        v_mul_f32 v139, v139, v149
        v_mul_f32 v140, v140, v149
        v_mul_f32 v141, v141, v149
        v_mul_f32 v142, v142, v149
        v_mul_f32 v143, v143, v149
.Lheld4_4_3:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_sub_f32 v150, v146, v144
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        v_exp_f32 v150, v150
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_add_f32 v145, v145, v150
        v_fma_mix_f32 v64, v78, v44, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v44, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v44, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v150, v44, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v44, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v44, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v44, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v150, v44, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v45, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v45, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v45, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v150, v45, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v45, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v45, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v45, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v150, v45, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v46, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v46, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v46, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v150, v46, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v46, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v46, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v46, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v150, v46, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v47, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v47, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v47, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v150, v47, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v47, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v47, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v47, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v150, v47, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v56, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v80, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v104, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v128, v48, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v48, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v48, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v48, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v129, v48, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v49, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v49, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v49, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v130, v49, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v49, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v49, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v49, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v131, v49, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v50, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v50, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v50, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v132, v50, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v50, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v50, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v50, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v133, v50, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v51, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v51, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v51, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v134, v51, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v51, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v51, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v51, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v135, v51, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        v_readlane_b32 s85, v98, 15
        v_readlane_b32 s86, v122, 15
        v_readlane_b32 s87, v146, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_mov_b32 v99, s85
        v_mov_b32 v123, s86
        v_mov_b32 v147, s87
        v_add_f32 v74, v74, v75
        v_add_f32 v98, v98, v99
        v_add_f32 v122, v122, v123
        v_add_f32 v146, v146, v147
        v_readlane_b32 s84, v74, 31
        v_readlane_b32 s85, v98, 31
        v_readlane_b32 s86, v122, 31
        v_readlane_b32 s87, v146, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_mov_b32 v98, s85
        v_mov_b32 v122, s86
        v_mov_b32 v146, s87
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld4_5_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld4_5_0:
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld4_5_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld4_5_1:
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld4_5_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld4_5_2:
        v_add_f32 v148, 0x41000000, v144
        v_cmp_gt_f32 vcc_lo, v146, v148
        s_cbranch_vccz .Lheld4_5_3
        v_sub_f32 v149, v144, v146
        v_exp_f32 v149, v149
        v_mov_b32 v144, v146
        s_nop 1
        v_mul_f32 v145, v145, v149
        v_mul_f32 v136, v136, v149
        v_mul_f32 v137, v137, v149
        v_mul_f32 v138, v138, v149
        v_mul_f32 v139, v139, v149
        v_mul_f32 v140, v140, v149
        v_mul_f32 v141, v141, v149
        v_mul_f32 v142, v142, v149
        v_mul_f32 v143, v143, v149
.Lheld4_5_3:
        v_sub_f32 v78, v74, v72
        v_sub_f32 v102, v98, v96
        v_sub_f32 v126, v122, v120
        v_sub_f32 v150, v146, v144
        v_exp_f32 v78, v78
        v_exp_f32 v102, v102
        v_exp_f32 v126, v126
        v_exp_f32 v150, v150
        s_nop 1
        v_add_f32 v73, v73, v78
        v_add_f32 v97, v97, v102
        v_add_f32 v121, v121, v126
        v_add_f32 v145, v145, v150
        v_fma_mix_f32 v64, v78, v52, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v88, v102, v52, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v126, v52, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v150, v52, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v52, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v52, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v52, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v150, v52, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v53, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v53, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v53, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v150, v53, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v53, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v53, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v53, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v150, v53, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v54, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v54, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v54, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v150, v54, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v54, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v54, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v54, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v150, v54, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v55, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v55, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v55, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v150, v55, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v55, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v55, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v55, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v150, v55, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s30, s30, 48
        s_branch .Lwide4
        // one position at a time, each row stopping at its own reach
.Lposition4:
        s_cmp_ge_u32 s30, s13
        s_cbranch_scc1 .Lmerge
        s_add_u32 s50, s30, 0
        s_lshr_b32 s51, s50, 4
        s_lshl_b32 s51, s51, 2
        s_load_dword s52, s[54:55], s51
        s_and_b32 s53, s50, 15
        s_wait_kmcnt 0x0
        s_lshl_b32 s52, s52, 4
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s53
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        v_mul_lo_u32 v7, s15, v6
        v_add_u32 v7, v5, v7
        v_lshlrev_b32 v7, 1, v7
        global_load_dwordx4 v[8:11], v7, s[8:9]
        global_load_dwordx4 v[12:15], v7, s[10:11]
        s_wait_loadcnt 0x0
        s_cmp_ge_u32 s30, s88
        s_cbranch_scc1 .Lbeyond4_0
        v_fma_mix_f32 v74, v56, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v57, v8, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v58, v9, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v59, v9, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v60, v10, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v61, v10, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v62, v11, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v74, v63, v11, v74 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v74, v74, v74 row_shr:1 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:2 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:4 bound_ctrl:0
        v_add_f32 v74, v74, v74 row_shr:8 bound_ctrl:0
        v_readlane_b32 s84, v74, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v75, s84
        v_add_f32 v74, v74, v75
        v_readlane_b32 s84, v74, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v74, s84
        v_add_f32 v76, 0x41000000, v72
        v_cmp_gt_f32 vcc_lo, v74, v76
        s_cbranch_vccz .Lheld4_tail_0
        v_sub_f32 v77, v72, v74
        v_exp_f32 v77, v77
        v_mov_b32 v72, v74
        s_nop 1
        v_mul_f32 v73, v73, v77
        v_mul_f32 v64, v64, v77
        v_mul_f32 v65, v65, v77
        v_mul_f32 v66, v66, v77
        v_mul_f32 v67, v67, v77
        v_mul_f32 v68, v68, v77
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v77
        v_mul_f32 v71, v71, v77
.Lheld4_tail_0:
        v_sub_f32 v78, v74, v72
        v_exp_f32 v78, v78
        s_nop 1
        v_add_f32 v73, v73, v78
        v_fma_mix_f32 v64, v78, v12, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v65, v78, v12, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v66, v78, v13, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v67, v78, v13, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v68, v78, v14, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v69, v78, v14, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v70, v78, v15, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v71, v78, v15, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond4_0:
        s_cmp_ge_u32 s30, s89
        s_cbranch_scc1 .Lbeyond4_1
        v_fma_mix_f32 v98, v80, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v81, v8, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v82, v9, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v83, v9, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v84, v10, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v85, v10, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v86, v11, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v87, v11, v98 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v98, v98, v98 row_shr:1 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:2 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:4 bound_ctrl:0
        v_add_f32 v98, v98, v98 row_shr:8 bound_ctrl:0
        v_readlane_b32 s85, v98, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v99, s85
        v_add_f32 v98, v98, v99
        v_readlane_b32 s85, v98, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v98, s85
        v_add_f32 v100, 0x41000000, v96
        v_cmp_gt_f32 vcc_lo, v98, v100
        s_cbranch_vccz .Lheld4_tail_1
        v_sub_f32 v101, v96, v98
        v_exp_f32 v101, v101
        v_mov_b32 v96, v98
        s_nop 1
        v_mul_f32 v97, v97, v101
        v_mul_f32 v88, v88, v101
        v_mul_f32 v89, v89, v101
        v_mul_f32 v90, v90, v101
        v_mul_f32 v91, v91, v101
        v_mul_f32 v92, v92, v101
        v_mul_f32 v93, v93, v101
        v_mul_f32 v94, v94, v101
        v_mul_f32 v95, v95, v101
.Lheld4_tail_1:
        v_sub_f32 v102, v98, v96
        v_exp_f32 v102, v102
        s_nop 1
        v_add_f32 v97, v97, v102
        v_fma_mix_f32 v88, v102, v12, v88 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v89, v102, v12, v89 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v90, v102, v13, v90 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v91, v102, v13, v91 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v92, v102, v14, v92 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v93, v102, v14, v93 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v94, v102, v15, v94 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v95, v102, v15, v95 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond4_1:
        s_cmp_ge_u32 s30, s90
        s_cbranch_scc1 .Lbeyond4_2
        v_fma_mix_f32 v122, v104, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v105, v8, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v106, v9, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v107, v9, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v108, v10, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v109, v10, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v110, v11, v122 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v122, v111, v11, v122 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v122, v122, v122 row_shr:1 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:2 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:4 bound_ctrl:0
        v_add_f32 v122, v122, v122 row_shr:8 bound_ctrl:0
        v_readlane_b32 s86, v122, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v123, s86
        v_add_f32 v122, v122, v123
        v_readlane_b32 s86, v122, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v122, s86
        v_add_f32 v124, 0x41000000, v120
        v_cmp_gt_f32 vcc_lo, v122, v124
        s_cbranch_vccz .Lheld4_tail_2
        v_sub_f32 v125, v120, v122
        v_exp_f32 v125, v125
        v_mov_b32 v120, v122
        s_nop 1
        v_mul_f32 v121, v121, v125
        v_mul_f32 v112, v112, v125
        v_mul_f32 v113, v113, v125
        v_mul_f32 v114, v114, v125
        v_mul_f32 v115, v115, v125
        v_mul_f32 v116, v116, v125
        v_mul_f32 v117, v117, v125
        v_mul_f32 v118, v118, v125
        v_mul_f32 v119, v119, v125
.Lheld4_tail_2:
        v_sub_f32 v126, v122, v120
        v_exp_f32 v126, v126
        s_nop 1
        v_add_f32 v121, v121, v126
        v_fma_mix_f32 v112, v126, v12, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v126, v12, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v114, v126, v13, v114 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v115, v126, v13, v115 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v126, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v117, v126, v14, v117 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v118, v126, v15, v118 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v119, v126, v15, v119 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond4_2:
        s_cmp_ge_u32 s30, s91
        s_cbranch_scc1 .Lbeyond4_3
        v_fma_mix_f32 v146, v128, v8, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v129, v8, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v130, v9, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v131, v9, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v132, v10, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v133, v10, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v134, v11, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v135, v11, v146 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v146, v146, v146 row_shr:1 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:2 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:4 bound_ctrl:0
        v_add_f32 v146, v146, v146 row_shr:8 bound_ctrl:0
        v_readlane_b32 s87, v146, 15
        s_wait_alu 0xf1ff
        v_mov_b32 v147, s87
        v_add_f32 v146, v146, v147
        v_readlane_b32 s87, v146, 31
        s_wait_alu 0xf1ff
        v_mov_b32 v146, s87
        v_add_f32 v148, 0x41000000, v144
        v_cmp_gt_f32 vcc_lo, v146, v148
        s_cbranch_vccz .Lheld4_tail_3
        v_sub_f32 v149, v144, v146
        v_exp_f32 v149, v149
        v_mov_b32 v144, v146
        s_nop 1
        v_mul_f32 v145, v145, v149
        v_mul_f32 v136, v136, v149
        v_mul_f32 v137, v137, v149
        v_mul_f32 v138, v138, v149
        v_mul_f32 v139, v139, v149
        v_mul_f32 v140, v140, v149
        v_mul_f32 v141, v141, v149
        v_mul_f32 v142, v142, v149
        v_mul_f32 v143, v143, v149
.Lheld4_tail_3:
        v_sub_f32 v150, v146, v144
        v_exp_f32 v150, v150
        s_nop 1
        v_add_f32 v145, v145, v150
        v_fma_mix_f32 v136, v150, v12, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v150, v12, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v150, v13, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v150, v13, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v150, v14, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v150, v14, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v150, v15, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v150, v15, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lbeyond4_3:
        s_add_u32 s30, s30, 8
        s_branch .Lposition4
.Lmerge:
        // every wave publishes each row's accumulator, maximum and total in the row's slot
        v_lshlrev_b32 v4, 5, v1
        v_lshlrev_b32 v5, 10, v2
        v_add_u32 v5, v4, v5
        v_lshlrev_b32 v6, 2, v2
        ds_store_b128 v5, v[64:67] offset:0
        ds_store_b128 v5, v[68:71] offset:16
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v6, v72 offset:8192
        ds_store_b32 v6, v73 offset:8224
        s_mov_b32 exec_lo, s32
        s_cmp_gt_u32 s37, 1
        s_cbranch_scc0 .Lpublished
        ds_store_b128 v5, v[88:91] offset:8320
        ds_store_b128 v5, v[92:95] offset:8336
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v6, v96 offset:16512
        ds_store_b32 v6, v97 offset:16544
        s_mov_b32 exec_lo, s32
        s_cmp_gt_u32 s37, 2
        s_cbranch_scc0 .Lpublished
        ds_store_b128 v5, v[112:115] offset:16640
        ds_store_b128 v5, v[116:119] offset:16656
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v6, v120 offset:24832
        ds_store_b32 v6, v121 offset:24864
        s_mov_b32 exec_lo, s32
        s_cmp_gt_u32 s37, 3
        s_cbranch_scc0 .Lpublished
        ds_store_b128 v5, v[136:139] offset:24960
        ds_store_b128 v5, v[140:143] offset:24976
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_and_saveexec_b32 s32, vcc_lo
        ds_store_b32 v6, v144 offset:33152
        ds_store_b32 v6, v145 offset:33184
        s_mov_b32 exec_lo, s32
.Lpublished:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // Wave t folds row t: `attention_wide_fold`'s order, its reads issued together.
        s_cmp_lt_u32 s19, s37
        s_cbranch_scc0 .Ldone
        s_mul_i32 s38, s19, 8320
        s_wait_alu 0xfffe
        v_mov_b32 v7, s38
        ds_load_b32 v8, v7 offset:8192
        ds_load_b32 v16, v7 offset:8224
        ds_load_b32 v9, v7 offset:8196
        ds_load_b32 v17, v7 offset:8228
        ds_load_b32 v10, v7 offset:8200
        ds_load_b32 v18, v7 offset:8232
        ds_load_b32 v11, v7 offset:8204
        ds_load_b32 v19, v7 offset:8236
        ds_load_b32 v12, v7 offset:8208
        ds_load_b32 v20, v7 offset:8240
        ds_load_b32 v13, v7 offset:8212
        ds_load_b32 v21, v7 offset:8244
        ds_load_b32 v14, v7 offset:8216
        ds_load_b32 v22, v7 offset:8248
        ds_load_b32 v15, v7 offset:8220
        ds_load_b32 v23, v7 offset:8252
        v_add_u32 v24, v7, v4
        ds_load_b128 v[32:35], v24 offset:0
        ds_load_b128 v[36:39], v24 offset:16
        ds_load_b128 v[40:43], v24 offset:1024
        ds_load_b128 v[44:47], v24 offset:1040
        ds_load_b128 v[48:51], v24 offset:2048
        ds_load_b128 v[52:55], v24 offset:2064
        ds_load_b128 v[56:59], v24 offset:3072
        ds_load_b128 v[60:63], v24 offset:3088
        ds_load_b128 v[64:67], v24 offset:4096
        ds_load_b128 v[68:71], v24 offset:4112
        ds_load_b128 v[72:75], v24 offset:5120
        ds_load_b128 v[76:79], v24 offset:5136
        ds_load_b128 v[80:83], v24 offset:6144
        ds_load_b128 v[84:87], v24 offset:6160
        ds_load_b128 v[88:91], v24 offset:7168
        ds_load_b128 v[92:95], v24 offset:7184
        s_wait_dscnt 0x0
        v_mov_b32 v25, 0xff800000
        v_max_f32 v25, v25, v8
        v_max_f32 v25, v25, v9
        v_max_f32 v25, v25, v10
        v_max_f32 v25, v25, v11
        v_max_f32 v25, v25, v12
        v_max_f32 v25, v25, v13
        v_max_f32 v25, v25, v14
        v_max_f32 v25, v25, v15
        v_max_f32 v25, v25, 0xff7fffff
        v_mov_b32 v26, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_sub_f32 v8, v8, v25
        v_exp_f32 v8, v8
        s_nop 1
        v_fmac_f32 v26, v8, v16
        v_fmac_f32 v96, v8, v32
        v_fmac_f32 v97, v8, v33
        v_fmac_f32 v98, v8, v34
        v_fmac_f32 v99, v8, v35
        v_fmac_f32 v100, v8, v36
        v_fmac_f32 v101, v8, v37
        v_fmac_f32 v102, v8, v38
        v_fmac_f32 v103, v8, v39
        v_sub_f32 v9, v9, v25
        v_exp_f32 v9, v9
        s_nop 1
        v_fmac_f32 v26, v9, v17
        v_fmac_f32 v96, v9, v40
        v_fmac_f32 v97, v9, v41
        v_fmac_f32 v98, v9, v42
        v_fmac_f32 v99, v9, v43
        v_fmac_f32 v100, v9, v44
        v_fmac_f32 v101, v9, v45
        v_fmac_f32 v102, v9, v46
        v_fmac_f32 v103, v9, v47
        v_sub_f32 v10, v10, v25
        v_exp_f32 v10, v10
        s_nop 1
        v_fmac_f32 v26, v10, v18
        v_fmac_f32 v96, v10, v48
        v_fmac_f32 v97, v10, v49
        v_fmac_f32 v98, v10, v50
        v_fmac_f32 v99, v10, v51
        v_fmac_f32 v100, v10, v52
        v_fmac_f32 v101, v10, v53
        v_fmac_f32 v102, v10, v54
        v_fmac_f32 v103, v10, v55
        v_sub_f32 v11, v11, v25
        v_exp_f32 v11, v11
        s_nop 1
        v_fmac_f32 v26, v11, v19
        v_fmac_f32 v96, v11, v56
        v_fmac_f32 v97, v11, v57
        v_fmac_f32 v98, v11, v58
        v_fmac_f32 v99, v11, v59
        v_fmac_f32 v100, v11, v60
        v_fmac_f32 v101, v11, v61
        v_fmac_f32 v102, v11, v62
        v_fmac_f32 v103, v11, v63
        v_sub_f32 v12, v12, v25
        v_exp_f32 v12, v12
        s_nop 1
        v_fmac_f32 v26, v12, v20
        v_fmac_f32 v96, v12, v64
        v_fmac_f32 v97, v12, v65
        v_fmac_f32 v98, v12, v66
        v_fmac_f32 v99, v12, v67
        v_fmac_f32 v100, v12, v68
        v_fmac_f32 v101, v12, v69
        v_fmac_f32 v102, v12, v70
        v_fmac_f32 v103, v12, v71
        v_sub_f32 v13, v13, v25
        v_exp_f32 v13, v13
        s_nop 1
        v_fmac_f32 v26, v13, v21
        v_fmac_f32 v96, v13, v72
        v_fmac_f32 v97, v13, v73
        v_fmac_f32 v98, v13, v74
        v_fmac_f32 v99, v13, v75
        v_fmac_f32 v100, v13, v76
        v_fmac_f32 v101, v13, v77
        v_fmac_f32 v102, v13, v78
        v_fmac_f32 v103, v13, v79
        v_sub_f32 v14, v14, v25
        v_exp_f32 v14, v14
        s_nop 1
        v_fmac_f32 v26, v14, v22
        v_fmac_f32 v96, v14, v80
        v_fmac_f32 v97, v14, v81
        v_fmac_f32 v98, v14, v82
        v_fmac_f32 v99, v14, v83
        v_fmac_f32 v100, v14, v84
        v_fmac_f32 v101, v14, v85
        v_fmac_f32 v102, v14, v86
        v_fmac_f32 v103, v14, v87
        v_sub_f32 v15, v15, v25
        v_exp_f32 v15, v15
        s_nop 1
        v_fmac_f32 v26, v15, v23
        v_fmac_f32 v96, v15, v88
        v_fmac_f32 v97, v15, v89
        v_fmac_f32 v98, v15, v90
        v_fmac_f32 v99, v15, v91
        v_fmac_f32 v100, v15, v92
        v_fmac_f32 v101, v15, v93
        v_fmac_f32 v102, v15, v94
        v_fmac_f32 v103, v15, v95
        s_cmp_le_u32 s70, 1
        s_cbranch_scc1 .Lwhole
        // this row's slice buffers: row zero's, moved by the row's own deltas (slots 4-6)
        s_add_u32 s79, s36, s19
        s_lshl_b32 s79, s79, 7
        s_load_dwordx2 s[60:61], s[0:1], 0x60
        s_wait_kmcnt 0x0
        s_add_u32 s80, s60, s79
        s_addc_u32 s81, s61, 0
        s_load_dwordx2 s[56:57], s[80:81], 0x20
        s_load_dwordx2 s[58:59], s[80:81], 0x28
        s_load_dwordx2 s[62:63], s[80:81], 0x30
        s_wait_kmcnt 0x0
        s_add_u32 s64, s64, s56
        s_addc_u32 s65, s65, s57
        s_add_u32 s66, s66, s58
        s_addc_u32 s67, s67, s59
        s_add_u32 s68, s68, s62
        s_addc_u32 s69, s69, s63
        // this slice's place among the slices of its head
        s_mul_i32 s50, s74, s73
        s_add_u32 s50, s50, s24
        s_lshl_b32 s51, s50, 3
        v_mov_b32 v106, s51
        v_mov_b32 v104, v25
        v_mov_b32 v105, v26
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_mov_b32 s52, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dwordx2 v106, v[104:105], s[66:67] scope:SCOPE_DEV
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s52
        // and the row it accumulated, eight elements a lane
        s_lshl_b32 s51, s50, 10
        s_wait_alu 0xfffe
        v_mov_b32 v107, s51
        v_lshlrev_b32 v108, 5, v1
        v_add_u32 v107, v108, v107
        global_store_dwordx4 v107, v[96:99], s[64:65] scope:SCOPE_DEV
        global_store_dwordx4 v107, v[100:103], s[64:65] offset:16 scope:SCOPE_DEV
        // the row is visible before the announcement: a release at device scope, the
        // vector caches written back and the stores waited for
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        // announce the slice
        v_mov_b32 v109, s24
        v_lshlrev_b32 v109, 2, v109
        v_mov_b32 v110, 1
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_mov_b32 s52, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v111, v109, v110, s[68:69] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s52
        // an acquire at device scope: what the other slices published, not a cached copy
        global_inv scope:SCOPE_DEV
        v_readfirstlane_b32 s53, v111
        s_add_u32 s53, s53, 1
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s53, s70
        s_cbranch_scc1 .Ldone
        // the last slice folds every slice of this head, in slice order
        s_lshl_b32 s56, s24, 3
        s_lshl_b32 s57, s73, 3
        v_mov_b32 v106, s56
        v_mov_b32 v25, 0xff800000
        s_mov_b32 s58, 0
.Lslicemax:
        global_load_dwordx2 v[104:105], v106, s[66:67] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_max_f32 v25, v25, v104
        v_add_u32 v106, s57, v106
        s_add_u32 s58, s58, 1
        s_cmp_lt_u32 s58, s70
        s_cbranch_scc1 .Lslicemax
        // an empty slice holds the maximum this fold starts from; the clamp keeps it finite
        v_max_f32 v25, v25, 0xff7fffff
        v_mov_b32 v26, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v106, s56
        s_lshl_b32 s59, s24, 10
        s_lshl_b32 s62, s73, 10
        v_mov_b32 v107, s59
        v_lshlrev_b32 v108, 5, v1
        v_add_u32 v107, v108, v107
        s_mov_b32 s58, 0
.Lslicefold:
        global_load_dwordx2 v[104:105], v106, s[66:67] scope:SCOPE_DEV
        global_load_dwordx4 v[112:115], v107, s[64:65] scope:SCOPE_DEV
        global_load_dwordx4 v[116:119], v107, s[64:65] offset:16 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_sub_f32 v120, v104, v25
        v_exp_f32 v120, v120
        s_nop 1
        v_fmac_f32 v26, v120, v105
        v_fmac_f32 v96, v120, v112
        v_fmac_f32 v97, v120, v113
        v_fmac_f32 v98, v120, v114
        v_fmac_f32 v99, v120, v115
        v_fmac_f32 v100, v120, v116
        v_fmac_f32 v101, v120, v117
        v_fmac_f32 v102, v120, v118
        v_fmac_f32 v103, v120, v119
        v_add_u32 v106, s57, v106
        v_add_u32 v107, s62, v107
        s_wait_alu 0xfffe
        s_add_u32 s58, s58, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s58, s70
        s_cbranch_scc1 .Lslicefold
        // the counter goes back to zero for the next pass: every other slice has passed it
        v_mov_b32 v110, 0
        v_cmp_eq_u32 vcc_lo, 0, v1
        s_mov_b32 s52, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v109, v110, s[68:69] scope:SCOPE_DEV
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s52
        s_wait_storecnt 0x0
.Lwhole:
        v_rcp_f32 v26, v26
        s_nop 1
        v_mul_f32 v96, v26, v96
        v_mul_f32 v97, v26, v97
        v_mul_f32 v98, v26, v98
        v_mul_f32 v99, v26, v99
        v_mul_f32 v100, v26, v100
        v_mul_f32 v101, v26, v101
        v_mul_f32 v102, v26, v102
        v_mul_f32 v103, v26, v103
        // the answer, at this row's place in the pass and this head's place in the row
        s_add_u32 s38, s36, s19
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, s28
        s_mul_i32 s20, s24, 1024
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s20
        v_lshlrev_b32 v27, 2, v3
        s_wait_alu 0xfffe
        v_add_u32 v27, s38, v27
        global_store_dwordx4 v27, v[96:99], s[4:5]
        global_store_dwordx4 v27, v[100:103], s[4:5] offset:16
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
