// =============================================================================
// File: attention_decode_rows_h12_gfx1201_v1.s
// Description: Project-owned gfx1201 decode attention over runs of a seat's consecutive rows over one card's share of a tensor-parallel group's heads (ADR-0049 S24-7b): 12 heads of one hundred and twenty-eight over 3 key heads, a query row of 1536 and a cache row of 384 elements. The thirty-two-head program emitted at this geometry: one workgroup answers up to three rows of one seat for two query heads and one slice, and every row's arithmetic is the fused single-step program's own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_decode_rows_h12_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] answer, s[6:7] query, s[8:9] keys, s[10:11] values, s[12:13] the slices' rows,
        // s[16:17] where each row stands, s62 a row's scratch stride, s40/s41 the slice shift and
        // mask, s[24:27] the rotary tables, s[44:45] the slices' maxima, s[46:47] the counters,
        // and from 0x60 the run table: a run's first row of the pass and its count
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dwordx2 s[16:17], s[0:1], 0x28
        s_load_dword s62, s[0:1], 0x30
        s_load_dwordx2 s[40:41], s[0:1], 0x38
        s_load_dwordx4 s[24:27], s[0:1], 0x40
        s_load_dwordx4 s[44:47], s[0:1], 0x50
        s_wait_kmcnt 0x0
        // the identifier: the group of heads in the low bits, then the slice, then the run
        s_and_b32 s38, ttmp9, 7
        // a padding group of a share whose groups are no power of two answers nothing
        s_cmp_ge_u32 s38, 6
        s_cbranch_scc1 .Ldone
        v_mov_b32 v3, s38
        v_lshlrev_b32 v3, 1, v3
        s_lshr_b32 s33, ttmp9, 3
        s_and_b32 s39, s33, s41
        s_lshr_b32 s34, s33, s40
        s_lshl_b32 s15, s34, 2
        s_add_u32 s15, s15, 0x60
        s_load_dword s35, s[0:1], s15
        s_wait_kmcnt 0x0
        s_and_b32 s36, s35, 0xffff
        s_lshr_b32 s37, s35, 16
        // every row's position and end, its index clamped to the run's last row so a
        // register set past the count reads a real row and is never folded; the last row's
        // entry names the seat's block table row
        s_sub_u32 s33, s37, 1
        s_min_u32 s38, s33, 0
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 4
        s_load_dword s80, s[16:17], s38
        s_min_u32 s38, s33, 1
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 4
        s_load_dword s81, s[16:17], s38
        s_min_u32 s38, s33, 2
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, 4
        s_load_dword s82, s[16:17], s38
        s_load_dwordx2 s[52:53], s[16:17], s38 offset:0x8
        s_wait_kmcnt 0x0
        s_add_u32 s88, s80, 1
        s_add_u32 s89, s81, 1
        s_add_u32 s90, s82, 1
        s_mov_b32 s15, s90
        s_mov_b64 s[2:3], s[52:53]
        s_mov_b32 s14, s88
        // the lane, the wave, and the addresses every row's query and merge reuse
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s20, v2
        v_lshlrev_b32 v17, 7, v3
        v_lshlrev_b32 v4, 2, v1
        v_lshlrev_b32 v18, 3, v1
        v_and_b32 v5, 7, v1
        // the wave's own block of local memory: four elements a lane in, sixteen out
        v_lshlrev_b32 v19, 10, v2
        v_lshlrev_b32 v15, 4, v1
        v_add_u32 v15, v19, v15
        v_lshrrev_b32 v16, 4, v1
        v_lshlrev_b32 v16, 9, v16
        v_add_u32 v16, v19, v16
        v_lshlrev_b32 v19, 6, v5
        v_add_u32 v16, v16, v19
        // Each row's query, rotated to its own position the way the single step rotates it,
        // then spread through local memory from four elements a lane to sixteen. Every row's
        // reads are in flight together, staged in its own accumulator.
        s_min_u32 s38, s33, 0
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, 1536
        s_wait_alu 0xfffe
        v_add_u32 v72, s38, v17
        v_add_u32 v72, v72, v4
        v_lshlrev_b32 v72, 2, v72
        global_load_dwordx4 v[60:63], v72, s[6:7]
        global_load_dwordx4 v[64:67], v72, s[6:7] offset:512
        s_mul_i32 s38, s80, 256
        s_wait_alu 0xfffe
        v_add_u32 v73, s38, v18
        global_load_dwordx2 v[68:69], v73, s[24:25]
        global_load_dwordx2 v[70:71], v73, s[26:27]
        s_min_u32 s38, s33, 1
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, 1536
        s_wait_alu 0xfffe
        v_add_u32 v110, s38, v17
        v_add_u32 v110, v110, v4
        v_lshlrev_b32 v110, 2, v110
        global_load_dwordx4 v[98:101], v110, s[6:7]
        global_load_dwordx4 v[102:105], v110, s[6:7] offset:512
        s_mul_i32 s38, s81, 256
        s_wait_alu 0xfffe
        v_add_u32 v111, s38, v18
        global_load_dwordx2 v[106:107], v111, s[24:25]
        global_load_dwordx2 v[108:109], v111, s[26:27]
        s_min_u32 s38, s33, 2
        s_wait_alu 0xfffe
        s_add_u32 s38, s38, s36
        s_wait_alu 0xfffe
        s_mul_i32 s38, s38, 1536
        s_wait_alu 0xfffe
        v_add_u32 v148, s38, v17
        v_add_u32 v148, v148, v4
        v_lshlrev_b32 v148, 2, v148
        global_load_dwordx4 v[136:139], v148, s[6:7]
        global_load_dwordx4 v[140:143], v148, s[6:7] offset:512
        s_mul_i32 s38, s82, 256
        s_wait_alu 0xfffe
        v_add_u32 v149, s38, v18
        global_load_dwordx2 v[144:145], v149, s[24:25]
        global_load_dwordx2 v[146:147], v149, s[26:27]
        s_wait_loadcnt 0x0
        v_mul_f32 v12, v60, v68
        v_mul_f32 v13, v61, v70
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v60, v70
        v_mul_f32 v61, v61, v68
        v_add_f32 v61, v13, v61
        v_mov_b32 v60, v12
        v_mul_f32 v12, v62, v69
        v_mul_f32 v13, v63, v71
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v62, v71
        v_mul_f32 v63, v63, v69
        v_add_f32 v63, v13, v63
        v_mov_b32 v62, v12
        v_mul_f32 v12, v64, v68
        v_mul_f32 v13, v65, v70
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v64, v70
        v_mul_f32 v65, v65, v68
        v_add_f32 v65, v13, v65
        v_mov_b32 v64, v12
        v_mul_f32 v12, v66, v69
        v_mul_f32 v13, v67, v71
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v66, v71
        v_mul_f32 v67, v67, v69
        v_add_f32 v67, v13, v67
        v_mov_b32 v66, v12
        ds_store_b128 v15, v[60:63] offset:0
        ds_store_b128 v15, v[64:67] offset:512
        v_mul_f32 v12, v98, v106
        v_mul_f32 v13, v99, v108
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v98, v108
        v_mul_f32 v99, v99, v106
        v_add_f32 v99, v13, v99
        v_mov_b32 v98, v12
        v_mul_f32 v12, v100, v107
        v_mul_f32 v13, v101, v109
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v100, v109
        v_mul_f32 v101, v101, v107
        v_add_f32 v101, v13, v101
        v_mov_b32 v100, v12
        v_mul_f32 v12, v102, v106
        v_mul_f32 v13, v103, v108
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v102, v108
        v_mul_f32 v103, v103, v106
        v_add_f32 v103, v13, v103
        v_mov_b32 v102, v12
        v_mul_f32 v12, v104, v107
        v_mul_f32 v13, v105, v109
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v104, v109
        v_mul_f32 v105, v105, v107
        v_add_f32 v105, v13, v105
        v_mov_b32 v104, v12
        ds_store_b128 v15, v[98:101] offset:16640
        ds_store_b128 v15, v[102:105] offset:17152
        v_mul_f32 v12, v136, v144
        v_mul_f32 v13, v137, v146
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v136, v146
        v_mul_f32 v137, v137, v144
        v_add_f32 v137, v13, v137
        v_mov_b32 v136, v12
        v_mul_f32 v12, v138, v145
        v_mul_f32 v13, v139, v147
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v138, v147
        v_mul_f32 v139, v139, v145
        v_add_f32 v139, v13, v139
        v_mov_b32 v138, v12
        v_mul_f32 v12, v140, v144
        v_mul_f32 v13, v141, v146
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v140, v146
        v_mul_f32 v141, v141, v144
        v_add_f32 v141, v13, v141
        v_mov_b32 v140, v12
        v_mul_f32 v12, v142, v145
        v_mul_f32 v13, v143, v147
        v_sub_f32 v12, v12, v13
        v_mul_f32 v13, v142, v147
        v_mul_f32 v143, v143, v145
        v_add_f32 v143, v13, v143
        v_mov_b32 v142, v12
        ds_store_b128 v15, v[136:139] offset:33280
        ds_store_b128 v15, v[140:143] offset:33792
        s_wait_dscnt 0x0
        ds_load_b128 v[44:47], v16 offset:0
        ds_load_b128 v[48:51], v16 offset:16
        ds_load_b128 v[52:55], v16 offset:32
        ds_load_b128 v[56:59], v16 offset:48
        ds_load_b128 v[82:85], v16 offset:16640
        ds_load_b128 v[86:89], v16 offset:16656
        ds_load_b128 v[90:93], v16 offset:16672
        ds_load_b128 v[94:97], v16 offset:16688
        ds_load_b128 v[120:123], v16 offset:33280
        ds_load_b128 v[124:127], v16 offset:33296
        ds_load_b128 v[128:131], v16 offset:33312
        ds_load_b128 v[132:135], v16 offset:33328
        s_wait_dscnt 0x0
        v_mov_b32 v76, 0xff800000
        v_mov_b32 v77, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v114, 0xff800000
        v_mov_b32 v115, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v152, 0xff800000
        v_mov_b32 v153, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_mov_b32 v144, 0
        v_mov_b32 v145, 0
        v_mov_b32 v146, 0
        v_mov_b32 v147, 0
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        // where this lane reads the cache, as the single step reads it
        v_lshrrev_b32 v9, 2, v3
        v_lshlrev_b32 v9, 7, v9
        v_lshrrev_b32 v10, 3, v1
        v_and_b32 v10, 1, v10
        v_mul_u32_u24 v19, 384, v10
        v_add_u32 v9, v9, v19
        v_lshlrev_b32 v19, 4, v5
        v_add_u32 v9, v9, v19
        s_mov_b32 s48, 32
        s_lshl_b32 s48, s48, s40
        s_lshl_b32 s49, s48, 1
        s_add_u32 s50, s48, 2
        s_lshl_b32 s43, s39, 5
        s_lshl_b32 s22, s20, 1
        s_add_u32 s22, s43, s22
        // the run's last position, which every block-table read is clamped to
        s_sub_u32 s61, s15, 1
        s_cmp_eq_u32 s37, 1
        s_cbranch_scc1 .Lwide1
        s_cmp_eq_u32 s37, 2
        s_cbranch_scc1 .Lwide2
        s_branch .Lwide3
.Lwide1:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s15
        s_cbranch_scc1 .Lmerge
        s_add_u32 s55, s22, s48
        s_lshr_b32 s52, s22, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_min_u32 s58, s55, s61
        s_wait_alu 0xfffe
        s_lshr_b32 s58, s58, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s58, s58, 2
        s_load_dword s59, s[2:3], s58
        s_and_b32 s54, s22, 15
        s_wait_alu 0xfffe
        s_mul_i32 s54, s54, 384
        s_wait_kmcnt 0x0
        s_mul_i32 s53, s53, 6144
        s_wait_alu 0xfffe
        s_add_u32 s53, s53, s54
        s_wait_alu 0xfffe
        v_mov_b32 v7, s53
        v_add_u32 v7, v9, v7
        v_lshlrev_b32 v7, 1, v7
        s_and_b32 s54, s55, 15
        s_wait_alu 0xfffe
        s_mul_i32 s54, s54, 384
        s_mul_i32 s59, s59, 6144
        s_wait_alu 0xfffe
        s_add_u32 s59, s59, s54
        s_wait_alu 0xfffe
        v_mov_b32 v8, s59
        v_add_u32 v8, v9, v8
        v_lshlrev_b32 v8, 1, v8
        s_add_u32 s38, s22, s50
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s38, s14
        s_cbranch_scc1 .Lpartial1
        global_load_dwordx4 v[12:15], v7, s[8:9]
        global_load_dwordx4 v[16:19], v7, s[8:9] offset:16
        global_load_dwordx4 v[20:23], v7, s[10:11]
        global_load_dwordx4 v[24:27], v7, s[10:11] offset:16
        global_load_dwordx4 v[28:31], v8, s[8:9]
        global_load_dwordx4 v[32:35], v8, s[8:9] offset:16
        global_load_dwordx4 v[36:39], v8, s[10:11]
        global_load_dwordx4 v[40:43], v8, s[10:11] offset:16
        s_wait_loadcnt 0x4
        v_fma_mix_f32 v78, v44, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v12, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v13, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v13, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v14, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v14, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v15, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v15, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v16, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v16, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v17, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v17, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v18, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v18, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v19, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v19, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v20, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v20, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v21, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v21, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v22, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v22, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v23, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v23, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v24, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v24, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v25, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v25, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v26, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v26, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v27, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_wait_loadcnt 0x0
        v_fma_mix_f32 v78, v44, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v28, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v29, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v29, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v30, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v30, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v31, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v31, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v32, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v32, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v33, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v33, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v34, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v34, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v35, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v35, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v36, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v36, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v37, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v37, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v38, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v38, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v39, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v39, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v40, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v40, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v41, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v41, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v42, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v42, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v43, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s22, s22, s49
        s_branch .Lwide1
        // A turn some row does not wholly reach: both banks read at once, each under the
        // mask of the positions any row reaches, then each row folded under its own mask —
        // bank before bank, so every lane group still walks its positions in order.
.Lpartial1:
        s_mov_b32 s56, exec_lo
        v_mov_b32 v6, s22
        v_add_u32 v6, v10, v6
        v_cmp_lt_u32 vcc_lo, v6, s15
        s_and_b32 exec_lo, s56, vcc_lo
        global_load_dwordx4 v[12:15], v7, s[8:9]
        global_load_dwordx4 v[16:19], v7, s[8:9] offset:16
        global_load_dwordx4 v[20:23], v7, s[10:11]
        global_load_dwordx4 v[24:27], v7, s[10:11] offset:16
        s_mov_b32 exec_lo, s56
        v_mov_b32 v11, s55
        v_add_u32 v11, v10, v11
        v_cmp_lt_u32 vcc_lo, v11, s15
        s_and_b32 exec_lo, s56, vcc_lo
        global_load_dwordx4 v[28:31], v8, s[8:9]
        global_load_dwordx4 v[32:35], v8, s[8:9] offset:16
        global_load_dwordx4 v[36:39], v8, s[10:11]
        global_load_dwordx4 v[40:43], v8, s[10:11] offset:16
        s_mov_b32 exec_lo, s56
        s_wait_loadcnt 0x0
        v_cmp_lt_u32 vcc_lo, v6, s88
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip1_12_0
        v_fma_mix_f32 v78, v44, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v12, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v13, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v13, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v14, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v14, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v15, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v15, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v16, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v16, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v17, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v17, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v18, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v18, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v19, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v19, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v20, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v20, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v21, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v21, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v22, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v22, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v23, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v23, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v24, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v24, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v25, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v25, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v26, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v26, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v27, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip1_12_0:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v11, s88
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip1_28_0
        v_fma_mix_f32 v78, v44, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v28, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v29, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v29, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v30, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v30, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v31, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v31, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v32, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v32, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v33, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v33, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v34, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v34, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v35, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v35, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v36, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v36, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v37, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v37, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v38, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v38, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v39, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v39, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v40, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v40, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v41, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v41, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v42, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v42, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v43, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip1_28_0:
        s_mov_b32 exec_lo, s56
        s_add_u32 s22, s22, s49
        s_branch .Lwide1
.Lwide2:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s15
        s_cbranch_scc1 .Lmerge
        s_add_u32 s55, s22, s48
        s_lshr_b32 s52, s22, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_min_u32 s58, s55, s61
        s_wait_alu 0xfffe
        s_lshr_b32 s58, s58, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s58, s58, 2
        s_load_dword s59, s[2:3], s58
        s_and_b32 s54, s22, 15
        s_wait_alu 0xfffe
        s_mul_i32 s54, s54, 384
        s_wait_kmcnt 0x0
        s_mul_i32 s53, s53, 6144
        s_wait_alu 0xfffe
        s_add_u32 s53, s53, s54
        s_wait_alu 0xfffe
        v_mov_b32 v7, s53
        v_add_u32 v7, v9, v7
        v_lshlrev_b32 v7, 1, v7
        s_and_b32 s54, s55, 15
        s_wait_alu 0xfffe
        s_mul_i32 s54, s54, 384
        s_mul_i32 s59, s59, 6144
        s_wait_alu 0xfffe
        s_add_u32 s59, s59, s54
        s_wait_alu 0xfffe
        v_mov_b32 v8, s59
        v_add_u32 v8, v9, v8
        v_lshlrev_b32 v8, 1, v8
        s_add_u32 s38, s22, s50
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s38, s14
        s_cbranch_scc1 .Lpartial2
        global_load_dwordx4 v[12:15], v7, s[8:9]
        global_load_dwordx4 v[16:19], v7, s[8:9] offset:16
        global_load_dwordx4 v[20:23], v7, s[10:11]
        global_load_dwordx4 v[24:27], v7, s[10:11] offset:16
        global_load_dwordx4 v[28:31], v8, s[8:9]
        global_load_dwordx4 v[32:35], v8, s[8:9] offset:16
        global_load_dwordx4 v[36:39], v8, s[10:11]
        global_load_dwordx4 v[40:43], v8, s[10:11] offset:16
        s_wait_loadcnt 0x4
        v_fma_mix_f32 v78, v44, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v82, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v12, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v12, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v13, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v13, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v13, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v13, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v14, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v14, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v14, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v15, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v15, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v15, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v15, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v16, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v16, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v16, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v16, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v17, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v17, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v17, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v17, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v18, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v18, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v18, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v18, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v19, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v19, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v19, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v19, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_mul_f32 v116, 0x3db504f3, v116
        v_max_f32 v79, v76, v78
        v_max_f32 v117, v114, v116
        v_sub_f32 v80, v76, v79
        v_sub_f32 v118, v114, v117
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_exp_f32 v80, v80
        v_exp_f32 v118, v118
        v_sub_f32 v81, v78, v79
        v_sub_f32 v119, v116, v117
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_exp_f32 v81, v81
        v_exp_f32 v119, v119
        v_mov_b32 v76, v79
        v_mov_b32 v114, v117
        v_mul_f32 v77, v77, v80
        v_mul_f32 v115, v115, v118
        v_add_f32 v77, v77, v81
        v_add_f32 v115, v115, v119
        v_mul_f32 v60, v60, v80
        v_mul_f32 v98, v98, v118
        v_fma_mix_f32 v60, v81, v20, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v119, v20, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_mul_f32 v99, v99, v118
        v_fma_mix_f32 v61, v81, v20, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v99, v119, v20, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_mul_f32 v100, v100, v118
        v_fma_mix_f32 v62, v81, v21, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v100, v119, v21, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_mul_f32 v101, v101, v118
        v_fma_mix_f32 v63, v81, v21, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v101, v119, v21, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_mul_f32 v102, v102, v118
        v_fma_mix_f32 v64, v81, v22, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v102, v119, v22, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_mul_f32 v103, v103, v118
        v_fma_mix_f32 v65, v81, v22, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v103, v119, v22, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_mul_f32 v104, v104, v118
        v_fma_mix_f32 v66, v81, v23, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v104, v119, v23, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_mul_f32 v105, v105, v118
        v_fma_mix_f32 v67, v81, v23, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v105, v119, v23, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_mul_f32 v106, v106, v118
        v_fma_mix_f32 v68, v81, v24, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v106, v119, v24, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_mul_f32 v107, v107, v118
        v_fma_mix_f32 v69, v81, v24, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v107, v119, v24, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_mul_f32 v108, v108, v118
        v_fma_mix_f32 v70, v81, v25, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v108, v119, v25, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_mul_f32 v109, v109, v118
        v_fma_mix_f32 v71, v81, v25, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v109, v119, v25, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_mul_f32 v110, v110, v118
        v_fma_mix_f32 v72, v81, v26, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v110, v119, v26, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_mul_f32 v111, v111, v118
        v_fma_mix_f32 v73, v81, v26, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v111, v119, v26, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_mul_f32 v112, v112, v118
        v_fma_mix_f32 v74, v81, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v119, v27, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_mul_f32 v113, v113, v118
        v_fma_mix_f32 v75, v81, v27, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v119, v27, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_wait_loadcnt 0x0
        v_fma_mix_f32 v78, v44, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v82, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v28, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v28, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v29, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v29, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v29, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v29, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v30, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v30, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v30, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v30, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v31, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v31, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v31, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v31, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v32, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v32, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v32, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v32, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v33, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v33, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v33, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v33, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v34, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v34, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v34, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v34, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v35, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v35, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v35, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v35, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_mul_f32 v116, 0x3db504f3, v116
        v_max_f32 v79, v76, v78
        v_max_f32 v117, v114, v116
        v_sub_f32 v80, v76, v79
        v_sub_f32 v118, v114, v117
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_exp_f32 v80, v80
        v_exp_f32 v118, v118
        v_sub_f32 v81, v78, v79
        v_sub_f32 v119, v116, v117
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_exp_f32 v81, v81
        v_exp_f32 v119, v119
        v_mov_b32 v76, v79
        v_mov_b32 v114, v117
        v_mul_f32 v77, v77, v80
        v_mul_f32 v115, v115, v118
        v_add_f32 v77, v77, v81
        v_add_f32 v115, v115, v119
        v_mul_f32 v60, v60, v80
        v_mul_f32 v98, v98, v118
        v_fma_mix_f32 v60, v81, v36, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v119, v36, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_mul_f32 v99, v99, v118
        v_fma_mix_f32 v61, v81, v36, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v99, v119, v36, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_mul_f32 v100, v100, v118
        v_fma_mix_f32 v62, v81, v37, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v100, v119, v37, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_mul_f32 v101, v101, v118
        v_fma_mix_f32 v63, v81, v37, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v101, v119, v37, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_mul_f32 v102, v102, v118
        v_fma_mix_f32 v64, v81, v38, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v102, v119, v38, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_mul_f32 v103, v103, v118
        v_fma_mix_f32 v65, v81, v38, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v103, v119, v38, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_mul_f32 v104, v104, v118
        v_fma_mix_f32 v66, v81, v39, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v104, v119, v39, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_mul_f32 v105, v105, v118
        v_fma_mix_f32 v67, v81, v39, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v105, v119, v39, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_mul_f32 v106, v106, v118
        v_fma_mix_f32 v68, v81, v40, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v106, v119, v40, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_mul_f32 v107, v107, v118
        v_fma_mix_f32 v69, v81, v40, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v107, v119, v40, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_mul_f32 v108, v108, v118
        v_fma_mix_f32 v70, v81, v41, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v108, v119, v41, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_mul_f32 v109, v109, v118
        v_fma_mix_f32 v71, v81, v41, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v109, v119, v41, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_mul_f32 v110, v110, v118
        v_fma_mix_f32 v72, v81, v42, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v110, v119, v42, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_mul_f32 v111, v111, v118
        v_fma_mix_f32 v73, v81, v42, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v111, v119, v42, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_mul_f32 v112, v112, v118
        v_fma_mix_f32 v74, v81, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v119, v43, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_mul_f32 v113, v113, v118
        v_fma_mix_f32 v75, v81, v43, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v119, v43, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s22, s22, s49
        s_branch .Lwide2
        // A turn some row does not wholly reach: both banks read at once, each under the
        // mask of the positions any row reaches, then each row folded under its own mask —
        // bank before bank, so every lane group still walks its positions in order.
.Lpartial2:
        s_mov_b32 s56, exec_lo
        v_mov_b32 v6, s22
        v_add_u32 v6, v10, v6
        v_cmp_lt_u32 vcc_lo, v6, s15
        s_and_b32 exec_lo, s56, vcc_lo
        global_load_dwordx4 v[12:15], v7, s[8:9]
        global_load_dwordx4 v[16:19], v7, s[8:9] offset:16
        global_load_dwordx4 v[20:23], v7, s[10:11]
        global_load_dwordx4 v[24:27], v7, s[10:11] offset:16
        s_mov_b32 exec_lo, s56
        v_mov_b32 v11, s55
        v_add_u32 v11, v10, v11
        v_cmp_lt_u32 vcc_lo, v11, s15
        s_and_b32 exec_lo, s56, vcc_lo
        global_load_dwordx4 v[28:31], v8, s[8:9]
        global_load_dwordx4 v[32:35], v8, s[8:9] offset:16
        global_load_dwordx4 v[36:39], v8, s[10:11]
        global_load_dwordx4 v[40:43], v8, s[10:11] offset:16
        s_mov_b32 exec_lo, s56
        s_wait_loadcnt 0x0
        v_cmp_lt_u32 vcc_lo, v6, s88
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip2_12_0
        v_fma_mix_f32 v78, v44, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v12, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v13, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v13, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v14, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v14, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v15, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v15, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v16, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v16, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v17, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v17, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v18, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v18, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v19, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v19, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v20, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v20, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v21, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v21, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v22, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v22, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v23, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v23, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v24, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v24, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v25, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v25, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v26, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v26, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v27, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip2_12_0:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v6, s89
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip2_12_1
        v_fma_mix_f32 v116, v82, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v12, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v13, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v13, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v14, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v15, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v15, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v16, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v16, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v17, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v17, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v18, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v18, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v19, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v19, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v116, 0x3db504f3, v116
        v_max_f32 v117, v114, v116
        v_sub_f32 v118, v114, v117
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_exp_f32 v118, v118
        v_sub_f32 v119, v116, v117
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_exp_f32 v119, v119
        v_mov_b32 v114, v117
        v_mul_f32 v115, v115, v118
        v_add_f32 v115, v115, v119
        v_mul_f32 v98, v98, v118
        v_fma_mix_f32 v98, v119, v20, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v99, v99, v118
        v_fma_mix_f32 v99, v119, v20, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v100, v100, v118
        v_fma_mix_f32 v100, v119, v21, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v101, v101, v118
        v_fma_mix_f32 v101, v119, v21, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v102, v102, v118
        v_fma_mix_f32 v102, v119, v22, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v103, v103, v118
        v_fma_mix_f32 v103, v119, v22, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v104, v104, v118
        v_fma_mix_f32 v104, v119, v23, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v105, v105, v118
        v_fma_mix_f32 v105, v119, v23, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v106, v106, v118
        v_fma_mix_f32 v106, v119, v24, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v107, v107, v118
        v_fma_mix_f32 v107, v119, v24, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v108, v108, v118
        v_fma_mix_f32 v108, v119, v25, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v109, v109, v118
        v_fma_mix_f32 v109, v119, v25, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v110, v110, v118
        v_fma_mix_f32 v110, v119, v26, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v111, v111, v118
        v_fma_mix_f32 v111, v119, v26, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v112, v112, v118
        v_fma_mix_f32 v112, v119, v27, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v113, v113, v118
        v_fma_mix_f32 v113, v119, v27, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip2_12_1:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v11, s88
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip2_28_0
        v_fma_mix_f32 v78, v44, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v28, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v29, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v29, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v30, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v30, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v31, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v31, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v32, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v32, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v33, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v33, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v34, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v34, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v35, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v35, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v36, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v36, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v37, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v37, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v38, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v38, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v39, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v39, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v40, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v40, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v41, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v41, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v42, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v42, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v43, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip2_28_0:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v11, s89
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip2_28_1
        v_fma_mix_f32 v116, v82, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v28, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v29, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v29, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v30, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v30, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v31, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v31, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v32, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v32, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v33, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v33, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v34, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v34, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v35, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v35, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v116, 0x3db504f3, v116
        v_max_f32 v117, v114, v116
        v_sub_f32 v118, v114, v117
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_exp_f32 v118, v118
        v_sub_f32 v119, v116, v117
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_exp_f32 v119, v119
        v_mov_b32 v114, v117
        v_mul_f32 v115, v115, v118
        v_add_f32 v115, v115, v119
        v_mul_f32 v98, v98, v118
        v_fma_mix_f32 v98, v119, v36, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v99, v99, v118
        v_fma_mix_f32 v99, v119, v36, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v100, v100, v118
        v_fma_mix_f32 v100, v119, v37, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v101, v101, v118
        v_fma_mix_f32 v101, v119, v37, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v102, v102, v118
        v_fma_mix_f32 v102, v119, v38, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v103, v103, v118
        v_fma_mix_f32 v103, v119, v38, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v104, v104, v118
        v_fma_mix_f32 v104, v119, v39, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v105, v105, v118
        v_fma_mix_f32 v105, v119, v39, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v106, v106, v118
        v_fma_mix_f32 v106, v119, v40, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v107, v107, v118
        v_fma_mix_f32 v107, v119, v40, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v108, v108, v118
        v_fma_mix_f32 v108, v119, v41, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v109, v109, v118
        v_fma_mix_f32 v109, v119, v41, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v110, v110, v118
        v_fma_mix_f32 v110, v119, v42, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v111, v111, v118
        v_fma_mix_f32 v111, v119, v42, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v112, v112, v118
        v_fma_mix_f32 v112, v119, v43, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v113, v113, v118
        v_fma_mix_f32 v113, v119, v43, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip2_28_1:
        s_mov_b32 exec_lo, s56
        s_add_u32 s22, s22, s49
        s_branch .Lwide2
.Lwide3:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s22, s15
        s_cbranch_scc1 .Lmerge
        s_add_u32 s55, s22, s48
        s_lshr_b32 s52, s22, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s52, s52, 2
        s_load_dword s53, s[2:3], s52
        s_min_u32 s58, s55, s61
        s_wait_alu 0xfffe
        s_lshr_b32 s58, s58, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s58, s58, 2
        s_load_dword s59, s[2:3], s58
        s_and_b32 s54, s22, 15
        s_wait_alu 0xfffe
        s_mul_i32 s54, s54, 384
        s_wait_kmcnt 0x0
        s_mul_i32 s53, s53, 6144
        s_wait_alu 0xfffe
        s_add_u32 s53, s53, s54
        s_wait_alu 0xfffe
        v_mov_b32 v7, s53
        v_add_u32 v7, v9, v7
        v_lshlrev_b32 v7, 1, v7
        s_and_b32 s54, s55, 15
        s_wait_alu 0xfffe
        s_mul_i32 s54, s54, 384
        s_mul_i32 s59, s59, 6144
        s_wait_alu 0xfffe
        s_add_u32 s59, s59, s54
        s_wait_alu 0xfffe
        v_mov_b32 v8, s59
        v_add_u32 v8, v9, v8
        v_lshlrev_b32 v8, 1, v8
        s_add_u32 s38, s22, s50
        s_wait_alu 0xfffe
        s_cmp_gt_u32 s38, s14
        s_cbranch_scc1 .Lpartial3
        global_load_dwordx4 v[12:15], v7, s[8:9]
        global_load_dwordx4 v[16:19], v7, s[8:9] offset:16
        global_load_dwordx4 v[20:23], v7, s[10:11]
        global_load_dwordx4 v[24:27], v7, s[10:11] offset:16
        global_load_dwordx4 v[28:31], v8, s[8:9]
        global_load_dwordx4 v[32:35], v8, s[8:9] offset:16
        global_load_dwordx4 v[36:39], v8, s[10:11]
        global_load_dwordx4 v[40:43], v8, s[10:11] offset:16
        s_wait_loadcnt 0x4
        v_fma_mix_f32 v78, v44, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v82, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v120, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v12, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v12, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v121, v12, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v13, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v13, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v122, v13, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v13, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v13, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v123, v13, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v14, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v124, v14, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v14, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v14, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v125, v14, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v15, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v15, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v126, v15, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v15, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v15, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v127, v15, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v16, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v16, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v128, v16, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v16, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v16, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v129, v16, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v17, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v17, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v130, v17, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v17, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v17, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v131, v17, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v18, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v18, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v132, v18, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v18, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v18, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v133, v18, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v19, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v19, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v134, v19, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v19, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v19, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v135, v19, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_mul_f32 v116, 0x3db504f3, v116
        v_mul_f32 v154, 0x3db504f3, v154
        v_max_f32 v79, v76, v78
        v_max_f32 v117, v114, v116
        v_max_f32 v155, v152, v154
        v_sub_f32 v80, v76, v79
        v_sub_f32 v118, v114, v117
        v_sub_f32 v156, v152, v155
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_mul_f32 v156, 0x3fb8aa3b, v156
        v_exp_f32 v80, v80
        v_exp_f32 v118, v118
        v_exp_f32 v156, v156
        v_sub_f32 v81, v78, v79
        v_sub_f32 v119, v116, v117
        v_sub_f32 v157, v154, v155
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_mul_f32 v157, 0x3fb8aa3b, v157
        v_exp_f32 v81, v81
        v_exp_f32 v119, v119
        v_exp_f32 v157, v157
        v_mov_b32 v76, v79
        v_mov_b32 v114, v117
        v_mov_b32 v152, v155
        v_mul_f32 v77, v77, v80
        v_mul_f32 v115, v115, v118
        v_mul_f32 v153, v153, v156
        v_add_f32 v77, v77, v81
        v_add_f32 v115, v115, v119
        v_add_f32 v153, v153, v157
        v_mul_f32 v60, v60, v80
        v_mul_f32 v98, v98, v118
        v_mul_f32 v136, v136, v156
        v_fma_mix_f32 v60, v81, v20, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v119, v20, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v157, v20, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_mul_f32 v99, v99, v118
        v_mul_f32 v137, v137, v156
        v_fma_mix_f32 v61, v81, v20, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v99, v119, v20, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v157, v20, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_mul_f32 v100, v100, v118
        v_mul_f32 v138, v138, v156
        v_fma_mix_f32 v62, v81, v21, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v100, v119, v21, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v157, v21, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_mul_f32 v101, v101, v118
        v_mul_f32 v139, v139, v156
        v_fma_mix_f32 v63, v81, v21, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v101, v119, v21, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v157, v21, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_mul_f32 v102, v102, v118
        v_mul_f32 v140, v140, v156
        v_fma_mix_f32 v64, v81, v22, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v102, v119, v22, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v157, v22, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_mul_f32 v103, v103, v118
        v_mul_f32 v141, v141, v156
        v_fma_mix_f32 v65, v81, v22, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v103, v119, v22, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v157, v22, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_mul_f32 v104, v104, v118
        v_mul_f32 v142, v142, v156
        v_fma_mix_f32 v66, v81, v23, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v104, v119, v23, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v157, v23, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_mul_f32 v105, v105, v118
        v_mul_f32 v143, v143, v156
        v_fma_mix_f32 v67, v81, v23, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v105, v119, v23, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v157, v23, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_mul_f32 v106, v106, v118
        v_mul_f32 v144, v144, v156
        v_fma_mix_f32 v68, v81, v24, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v106, v119, v24, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v144, v157, v24, v144 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_mul_f32 v107, v107, v118
        v_mul_f32 v145, v145, v156
        v_fma_mix_f32 v69, v81, v24, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v107, v119, v24, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v145, v157, v24, v145 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_mul_f32 v108, v108, v118
        v_mul_f32 v146, v146, v156
        v_fma_mix_f32 v70, v81, v25, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v108, v119, v25, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v157, v25, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_mul_f32 v109, v109, v118
        v_mul_f32 v147, v147, v156
        v_fma_mix_f32 v71, v81, v25, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v109, v119, v25, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v147, v157, v25, v147 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_mul_f32 v110, v110, v118
        v_mul_f32 v148, v148, v156
        v_fma_mix_f32 v72, v81, v26, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v110, v119, v26, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v148, v157, v26, v148 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_mul_f32 v111, v111, v118
        v_mul_f32 v149, v149, v156
        v_fma_mix_f32 v73, v81, v26, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v111, v119, v26, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v149, v157, v26, v149 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_mul_f32 v112, v112, v118
        v_mul_f32 v150, v150, v156
        v_fma_mix_f32 v74, v81, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v119, v27, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v150, v157, v27, v150 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_mul_f32 v113, v113, v118
        v_mul_f32 v151, v151, v156
        v_fma_mix_f32 v75, v81, v27, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v119, v27, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v151, v157, v27, v151 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_wait_loadcnt 0x0
        v_fma_mix_f32 v78, v44, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v82, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v120, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v28, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v28, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v121, v28, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v29, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v29, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v122, v29, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v29, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v29, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v123, v29, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v30, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v30, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v124, v30, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v30, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v30, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v125, v30, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v31, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v31, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v126, v31, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v31, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v31, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v127, v31, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v32, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v32, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v128, v32, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v32, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v32, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v129, v32, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v33, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v33, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v130, v33, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v33, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v33, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v131, v33, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v34, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v34, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v132, v34, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v34, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v34, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v133, v34, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v35, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v35, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v134, v35, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v35, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v35, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v135, v35, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_mul_f32 v116, 0x3db504f3, v116
        v_mul_f32 v154, 0x3db504f3, v154
        v_max_f32 v79, v76, v78
        v_max_f32 v117, v114, v116
        v_max_f32 v155, v152, v154
        v_sub_f32 v80, v76, v79
        v_sub_f32 v118, v114, v117
        v_sub_f32 v156, v152, v155
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_mul_f32 v156, 0x3fb8aa3b, v156
        v_exp_f32 v80, v80
        v_exp_f32 v118, v118
        v_exp_f32 v156, v156
        v_sub_f32 v81, v78, v79
        v_sub_f32 v119, v116, v117
        v_sub_f32 v157, v154, v155
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_mul_f32 v157, 0x3fb8aa3b, v157
        v_exp_f32 v81, v81
        v_exp_f32 v119, v119
        v_exp_f32 v157, v157
        v_mov_b32 v76, v79
        v_mov_b32 v114, v117
        v_mov_b32 v152, v155
        v_mul_f32 v77, v77, v80
        v_mul_f32 v115, v115, v118
        v_mul_f32 v153, v153, v156
        v_add_f32 v77, v77, v81
        v_add_f32 v115, v115, v119
        v_add_f32 v153, v153, v157
        v_mul_f32 v60, v60, v80
        v_mul_f32 v98, v98, v118
        v_mul_f32 v136, v136, v156
        v_fma_mix_f32 v60, v81, v36, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v98, v119, v36, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v136, v157, v36, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_mul_f32 v99, v99, v118
        v_mul_f32 v137, v137, v156
        v_fma_mix_f32 v61, v81, v36, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v99, v119, v36, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v137, v157, v36, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_mul_f32 v100, v100, v118
        v_mul_f32 v138, v138, v156
        v_fma_mix_f32 v62, v81, v37, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v100, v119, v37, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v138, v157, v37, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_mul_f32 v101, v101, v118
        v_mul_f32 v139, v139, v156
        v_fma_mix_f32 v63, v81, v37, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v101, v119, v37, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v139, v157, v37, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_mul_f32 v102, v102, v118
        v_mul_f32 v140, v140, v156
        v_fma_mix_f32 v64, v81, v38, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v102, v119, v38, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v140, v157, v38, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_mul_f32 v103, v103, v118
        v_mul_f32 v141, v141, v156
        v_fma_mix_f32 v65, v81, v38, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v103, v119, v38, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v141, v157, v38, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_mul_f32 v104, v104, v118
        v_mul_f32 v142, v142, v156
        v_fma_mix_f32 v66, v81, v39, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v104, v119, v39, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v142, v157, v39, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_mul_f32 v105, v105, v118
        v_mul_f32 v143, v143, v156
        v_fma_mix_f32 v67, v81, v39, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v105, v119, v39, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v143, v157, v39, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_mul_f32 v106, v106, v118
        v_mul_f32 v144, v144, v156
        v_fma_mix_f32 v68, v81, v40, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v106, v119, v40, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v144, v157, v40, v144 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_mul_f32 v107, v107, v118
        v_mul_f32 v145, v145, v156
        v_fma_mix_f32 v69, v81, v40, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v107, v119, v40, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v145, v157, v40, v145 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_mul_f32 v108, v108, v118
        v_mul_f32 v146, v146, v156
        v_fma_mix_f32 v70, v81, v41, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v108, v119, v41, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v146, v157, v41, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_mul_f32 v109, v109, v118
        v_mul_f32 v147, v147, v156
        v_fma_mix_f32 v71, v81, v41, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v109, v119, v41, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v147, v157, v41, v147 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_mul_f32 v110, v110, v118
        v_mul_f32 v148, v148, v156
        v_fma_mix_f32 v72, v81, v42, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v110, v119, v42, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v148, v157, v42, v148 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_mul_f32 v111, v111, v118
        v_mul_f32 v149, v149, v156
        v_fma_mix_f32 v73, v81, v42, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v111, v119, v42, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v149, v157, v42, v149 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_mul_f32 v112, v112, v118
        v_mul_f32 v150, v150, v156
        v_fma_mix_f32 v74, v81, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v112, v119, v43, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v150, v157, v43, v150 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_mul_f32 v113, v113, v118
        v_mul_f32 v151, v151, v156
        v_fma_mix_f32 v75, v81, v43, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v113, v119, v43, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v151, v157, v43, v151 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_add_u32 s22, s22, s49
        s_branch .Lwide3
        // A turn some row does not wholly reach: both banks read at once, each under the
        // mask of the positions any row reaches, then each row folded under its own mask —
        // bank before bank, so every lane group still walks its positions in order.
.Lpartial3:
        s_mov_b32 s56, exec_lo
        v_mov_b32 v6, s22
        v_add_u32 v6, v10, v6
        v_cmp_lt_u32 vcc_lo, v6, s15
        s_and_b32 exec_lo, s56, vcc_lo
        global_load_dwordx4 v[12:15], v7, s[8:9]
        global_load_dwordx4 v[16:19], v7, s[8:9] offset:16
        global_load_dwordx4 v[20:23], v7, s[10:11]
        global_load_dwordx4 v[24:27], v7, s[10:11] offset:16
        s_mov_b32 exec_lo, s56
        v_mov_b32 v11, s55
        v_add_u32 v11, v10, v11
        v_cmp_lt_u32 vcc_lo, v11, s15
        s_and_b32 exec_lo, s56, vcc_lo
        global_load_dwordx4 v[28:31], v8, s[8:9]
        global_load_dwordx4 v[32:35], v8, s[8:9] offset:16
        global_load_dwordx4 v[36:39], v8, s[10:11]
        global_load_dwordx4 v[40:43], v8, s[10:11] offset:16
        s_mov_b32 exec_lo, s56
        s_wait_loadcnt 0x0
        v_cmp_lt_u32 vcc_lo, v6, s88
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip3_12_0
        v_fma_mix_f32 v78, v44, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v12, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v13, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v13, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v14, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v14, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v15, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v15, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v16, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v16, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v17, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v17, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v18, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v18, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v19, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v19, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v20, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v20, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v21, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v21, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v22, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v22, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v23, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v23, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v24, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v24, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v25, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v25, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v26, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v26, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v27, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v27, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip3_12_0:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v6, s89
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip3_12_1
        v_fma_mix_f32 v116, v82, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v12, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v13, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v13, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v14, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v14, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v15, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v15, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v16, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v16, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v17, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v17, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v18, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v18, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v19, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v19, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v116, 0x3db504f3, v116
        v_max_f32 v117, v114, v116
        v_sub_f32 v118, v114, v117
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_exp_f32 v118, v118
        v_sub_f32 v119, v116, v117
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_exp_f32 v119, v119
        v_mov_b32 v114, v117
        v_mul_f32 v115, v115, v118
        v_add_f32 v115, v115, v119
        v_mul_f32 v98, v98, v118
        v_fma_mix_f32 v98, v119, v20, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v99, v99, v118
        v_fma_mix_f32 v99, v119, v20, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v100, v100, v118
        v_fma_mix_f32 v100, v119, v21, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v101, v101, v118
        v_fma_mix_f32 v101, v119, v21, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v102, v102, v118
        v_fma_mix_f32 v102, v119, v22, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v103, v103, v118
        v_fma_mix_f32 v103, v119, v22, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v104, v104, v118
        v_fma_mix_f32 v104, v119, v23, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v105, v105, v118
        v_fma_mix_f32 v105, v119, v23, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v106, v106, v118
        v_fma_mix_f32 v106, v119, v24, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v107, v107, v118
        v_fma_mix_f32 v107, v119, v24, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v108, v108, v118
        v_fma_mix_f32 v108, v119, v25, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v109, v109, v118
        v_fma_mix_f32 v109, v119, v25, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v110, v110, v118
        v_fma_mix_f32 v110, v119, v26, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v111, v111, v118
        v_fma_mix_f32 v111, v119, v26, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v112, v112, v118
        v_fma_mix_f32 v112, v119, v27, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v113, v113, v118
        v_fma_mix_f32 v113, v119, v27, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip3_12_1:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v6, s90
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip3_12_2
        v_fma_mix_f32 v154, v120, v12, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v121, v12, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v122, v13, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v123, v13, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v124, v14, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v125, v14, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v126, v15, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v127, v15, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v128, v16, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v129, v16, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v130, v17, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v131, v17, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v132, v18, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v133, v18, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v134, v19, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v135, v19, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v154, v154, v154 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v154, 0x3db504f3, v154
        v_max_f32 v155, v152, v154
        v_sub_f32 v156, v152, v155
        v_mul_f32 v156, 0x3fb8aa3b, v156
        v_exp_f32 v156, v156
        v_sub_f32 v157, v154, v155
        v_mul_f32 v157, 0x3fb8aa3b, v157
        v_exp_f32 v157, v157
        v_mov_b32 v152, v155
        v_mul_f32 v153, v153, v156
        v_add_f32 v153, v153, v157
        v_mul_f32 v136, v136, v156
        v_fma_mix_f32 v136, v157, v20, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v137, v137, v156
        v_fma_mix_f32 v137, v157, v20, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v138, v138, v156
        v_fma_mix_f32 v138, v157, v21, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v139, v139, v156
        v_fma_mix_f32 v139, v157, v21, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v140, v140, v156
        v_fma_mix_f32 v140, v157, v22, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v141, v141, v156
        v_fma_mix_f32 v141, v157, v22, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v142, v142, v156
        v_fma_mix_f32 v142, v157, v23, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v143, v143, v156
        v_fma_mix_f32 v143, v157, v23, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v144, v144, v156
        v_fma_mix_f32 v144, v157, v24, v144 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v145, v145, v156
        v_fma_mix_f32 v145, v157, v24, v145 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v146, v146, v156
        v_fma_mix_f32 v146, v157, v25, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v147, v147, v156
        v_fma_mix_f32 v147, v157, v25, v147 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v148, v148, v156
        v_fma_mix_f32 v148, v157, v26, v148 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v149, v149, v156
        v_fma_mix_f32 v149, v157, v26, v149 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v150, v150, v156
        v_fma_mix_f32 v150, v157, v27, v150 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v151, v151, v156
        v_fma_mix_f32 v151, v157, v27, v151 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip3_12_2:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v11, s88
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip3_28_0
        v_fma_mix_f32 v78, v44, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v45, v28, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v46, v29, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v47, v29, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v48, v30, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v49, v30, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v50, v31, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v51, v31, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v52, v32, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v53, v32, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v54, v33, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v55, v33, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v56, v34, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v57, v34, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v58, v35, v78 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v78, v59, v35, v78 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v78, v78, v78 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v78, v78, v78 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v78, 0x3db504f3, v78
        v_max_f32 v79, v76, v78
        v_sub_f32 v80, v76, v79
        v_mul_f32 v80, 0x3fb8aa3b, v80
        v_exp_f32 v80, v80
        v_sub_f32 v81, v78, v79
        v_mul_f32 v81, 0x3fb8aa3b, v81
        v_exp_f32 v81, v81
        v_mov_b32 v76, v79
        v_mul_f32 v77, v77, v80
        v_add_f32 v77, v77, v81
        v_mul_f32 v60, v60, v80
        v_fma_mix_f32 v60, v81, v36, v60 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v61, v61, v80
        v_fma_mix_f32 v61, v81, v36, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v62, v62, v80
        v_fma_mix_f32 v62, v81, v37, v62 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v63, v63, v80
        v_fma_mix_f32 v63, v81, v37, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v64, v64, v80
        v_fma_mix_f32 v64, v81, v38, v64 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v65, v65, v80
        v_fma_mix_f32 v65, v81, v38, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v66, v66, v80
        v_fma_mix_f32 v66, v81, v39, v66 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v67, v67, v80
        v_fma_mix_f32 v67, v81, v39, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v68, v68, v80
        v_fma_mix_f32 v68, v81, v40, v68 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v69, v69, v80
        v_fma_mix_f32 v69, v81, v40, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v70, v70, v80
        v_fma_mix_f32 v70, v81, v41, v70 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v71, v71, v80
        v_fma_mix_f32 v71, v81, v41, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v72, v72, v80
        v_fma_mix_f32 v72, v81, v42, v72 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v73, v73, v80
        v_fma_mix_f32 v73, v81, v42, v73 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v74, v74, v80
        v_fma_mix_f32 v74, v81, v43, v74 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v75, v75, v80
        v_fma_mix_f32 v75, v81, v43, v75 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip3_28_0:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v11, s89
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip3_28_1
        v_fma_mix_f32 v116, v82, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v83, v28, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v84, v29, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v85, v29, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v86, v30, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v87, v30, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v88, v31, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v89, v31, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v90, v32, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v91, v32, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v92, v33, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v93, v33, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v94, v34, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v95, v34, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v96, v35, v116 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v116, v97, v35, v116 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v116, v116, v116 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v116, v116, v116 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v116, 0x3db504f3, v116
        v_max_f32 v117, v114, v116
        v_sub_f32 v118, v114, v117
        v_mul_f32 v118, 0x3fb8aa3b, v118
        v_exp_f32 v118, v118
        v_sub_f32 v119, v116, v117
        v_mul_f32 v119, 0x3fb8aa3b, v119
        v_exp_f32 v119, v119
        v_mov_b32 v114, v117
        v_mul_f32 v115, v115, v118
        v_add_f32 v115, v115, v119
        v_mul_f32 v98, v98, v118
        v_fma_mix_f32 v98, v119, v36, v98 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v99, v99, v118
        v_fma_mix_f32 v99, v119, v36, v99 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v100, v100, v118
        v_fma_mix_f32 v100, v119, v37, v100 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v101, v101, v118
        v_fma_mix_f32 v101, v119, v37, v101 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v102, v102, v118
        v_fma_mix_f32 v102, v119, v38, v102 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v103, v103, v118
        v_fma_mix_f32 v103, v119, v38, v103 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v104, v104, v118
        v_fma_mix_f32 v104, v119, v39, v104 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v105, v105, v118
        v_fma_mix_f32 v105, v119, v39, v105 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v106, v106, v118
        v_fma_mix_f32 v106, v119, v40, v106 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v107, v107, v118
        v_fma_mix_f32 v107, v119, v40, v107 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v108, v108, v118
        v_fma_mix_f32 v108, v119, v41, v108 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v109, v109, v118
        v_fma_mix_f32 v109, v119, v41, v109 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v110, v110, v118
        v_fma_mix_f32 v110, v119, v42, v110 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v111, v111, v118
        v_fma_mix_f32 v111, v119, v42, v111 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v112, v112, v118
        v_fma_mix_f32 v112, v119, v43, v112 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v113, v113, v118
        v_fma_mix_f32 v113, v119, v43, v113 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip3_28_1:
        s_mov_b32 exec_lo, s56
        v_cmp_lt_u32 vcc_lo, v11, s90
        s_and_b32 exec_lo, s56, vcc_lo
        s_cbranch_execz .Lskip3_28_2
        v_fma_mix_f32 v154, v120, v28, 0 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v121, v28, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v122, v29, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v123, v29, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v124, v30, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v125, v30, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v126, v31, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v127, v31, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v128, v32, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v129, v32, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v130, v33, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v131, v33, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v132, v34, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v133, v34, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v134, v35, v154 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_fma_mix_f32 v154, v135, v35, v154 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        s_nop 1
        v_add_f32 v154, v154, v154 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v154, v154, v154 row_half_mirror row_mask:0xf bank_mask:0xf
        v_mul_f32 v154, 0x3db504f3, v154
        v_max_f32 v155, v152, v154
        v_sub_f32 v156, v152, v155
        v_mul_f32 v156, 0x3fb8aa3b, v156
        v_exp_f32 v156, v156
        v_sub_f32 v157, v154, v155
        v_mul_f32 v157, 0x3fb8aa3b, v157
        v_exp_f32 v157, v157
        v_mov_b32 v152, v155
        v_mul_f32 v153, v153, v156
        v_add_f32 v153, v153, v157
        v_mul_f32 v136, v136, v156
        v_fma_mix_f32 v136, v157, v36, v136 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v137, v137, v156
        v_fma_mix_f32 v137, v157, v36, v137 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v138, v138, v156
        v_fma_mix_f32 v138, v157, v37, v138 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v139, v139, v156
        v_fma_mix_f32 v139, v157, v37, v139 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v140, v140, v156
        v_fma_mix_f32 v140, v157, v38, v140 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v141, v141, v156
        v_fma_mix_f32 v141, v157, v38, v141 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v142, v142, v156
        v_fma_mix_f32 v142, v157, v39, v142 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v143, v143, v156
        v_fma_mix_f32 v143, v157, v39, v143 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v144, v144, v156
        v_fma_mix_f32 v144, v157, v40, v144 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v145, v145, v156
        v_fma_mix_f32 v145, v157, v40, v145 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v146, v146, v156
        v_fma_mix_f32 v146, v157, v41, v146 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v147, v147, v156
        v_fma_mix_f32 v147, v157, v41, v147 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v148, v148, v156
        v_fma_mix_f32 v148, v157, v42, v148 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v149, v149, v156
        v_fma_mix_f32 v149, v157, v42, v149 op_sel:[0,1,0] op_sel_hi:[0,1,0]
        v_mul_f32 v150, v150, v156
        v_fma_mix_f32 v150, v157, v43, v150 op_sel:[0,0,0] op_sel_hi:[0,1,0]
        v_mul_f32 v151, v151, v156
        v_fma_mix_f32 v151, v157, v43, v151 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lskip3_28_2:
        s_mov_b32 exec_lo, s56
        s_add_u32 s22, s22, s49
        s_branch .Lwide3
.Lmerge:
        // where a row's partial sums go in its slot: the single step's own addresses
        v_lshrrev_b32 v20, 4, v1
        v_lshlrev_b32 v18, 10, v2
        v_lshlrev_b32 v19, 9, v20
        v_add_u32 v18, v18, v19
        v_lshlrev_b32 v19, 6, v5
        v_add_u32 v18, v18, v19
        v_lshlrev_b32 v19, 1, v2
        v_add_u32 v19, v19, v20
        v_lshlrev_b32 v19, 2, v19
        v_and_b32 v20, 15, v1
        v_mov_b32 v12, v76 row_ror:8 row_mask:0xf bank_mask:0xf
        v_max_f32 v13, v76, v12
        v_max_f32 v13, v13, 0xff7fffff
        v_sub_f32 v14, v76, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_exp_f32 v14, v14
        v_sub_f32 v15, v12, v13
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v15, v15
        v_mov_b32 v76, v13
        v_mov_b32 v16, v77 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v77, v77, v14
        v_fmac_f32 v77, v16, v15
        v_mov_b32 v17, v60 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v60, v60, v14
        v_fmac_f32 v60, v17, v15
        v_mov_b32 v17, v61 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v61, v61, v14
        v_fmac_f32 v61, v17, v15
        v_mov_b32 v17, v62 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v62, v62, v14
        v_fmac_f32 v62, v17, v15
        v_mov_b32 v17, v63 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v63, v63, v14
        v_fmac_f32 v63, v17, v15
        v_mov_b32 v17, v64 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v64, v64, v14
        v_fmac_f32 v64, v17, v15
        v_mov_b32 v17, v65 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v65, v65, v14
        v_fmac_f32 v65, v17, v15
        v_mov_b32 v17, v66 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v66, v66, v14
        v_fmac_f32 v66, v17, v15
        v_mov_b32 v17, v67 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v67, v67, v14
        v_fmac_f32 v67, v17, v15
        v_mov_b32 v17, v68 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v68, v68, v14
        v_fmac_f32 v68, v17, v15
        v_mov_b32 v17, v69 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v69, v69, v14
        v_fmac_f32 v69, v17, v15
        v_mov_b32 v17, v70 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v70, v70, v14
        v_fmac_f32 v70, v17, v15
        v_mov_b32 v17, v71 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v71, v71, v14
        v_fmac_f32 v71, v17, v15
        v_mov_b32 v17, v72 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v72, v72, v14
        v_fmac_f32 v72, v17, v15
        v_mov_b32 v17, v73 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v73, v73, v14
        v_fmac_f32 v73, v17, v15
        v_mov_b32 v17, v74 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v74, v74, v14
        v_fmac_f32 v74, v17, v15
        v_mov_b32 v17, v75 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v75, v75, v14
        v_fmac_f32 v75, v17, v15
        // the first eight lanes of each half hold that half's whole row
        v_cmp_gt_u32 vcc_lo, 8, v20
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_store_b128 v18, v[60:63] offset:0
        ds_store_b128 v18, v[64:67] offset:16
        ds_store_b128 v18, v[68:71] offset:32
        ds_store_b128 v18, v[72:75] offset:48
        s_mov_b32 exec_lo, s56
        v_cmp_eq_u32_e32 vcc_lo, 0, v20
        s_and_saveexec_b32 s56, vcc_lo
        ds_store_b32 v19, v76 offset:16384
        ds_store_b32 v19, v77 offset:16512
        s_mov_b32 exec_lo, s56
        s_cmp_gt_u32 s37, 1
        s_cbranch_scc0 .Lpublished
        v_mov_b32 v12, v114 row_ror:8 row_mask:0xf bank_mask:0xf
        v_max_f32 v13, v114, v12
        v_max_f32 v13, v13, 0xff7fffff
        v_sub_f32 v14, v114, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_exp_f32 v14, v14
        v_sub_f32 v15, v12, v13
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v15, v15
        v_mov_b32 v114, v13
        v_mov_b32 v16, v115 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v115, v115, v14
        v_fmac_f32 v115, v16, v15
        v_mov_b32 v17, v98 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v98, v98, v14
        v_fmac_f32 v98, v17, v15
        v_mov_b32 v17, v99 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v99, v99, v14
        v_fmac_f32 v99, v17, v15
        v_mov_b32 v17, v100 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v100, v100, v14
        v_fmac_f32 v100, v17, v15
        v_mov_b32 v17, v101 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v101, v101, v14
        v_fmac_f32 v101, v17, v15
        v_mov_b32 v17, v102 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v102, v102, v14
        v_fmac_f32 v102, v17, v15
        v_mov_b32 v17, v103 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v103, v103, v14
        v_fmac_f32 v103, v17, v15
        v_mov_b32 v17, v104 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v104, v104, v14
        v_fmac_f32 v104, v17, v15
        v_mov_b32 v17, v105 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v105, v105, v14
        v_fmac_f32 v105, v17, v15
        v_mov_b32 v17, v106 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v106, v106, v14
        v_fmac_f32 v106, v17, v15
        v_mov_b32 v17, v107 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v107, v107, v14
        v_fmac_f32 v107, v17, v15
        v_mov_b32 v17, v108 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v108, v108, v14
        v_fmac_f32 v108, v17, v15
        v_mov_b32 v17, v109 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v109, v109, v14
        v_fmac_f32 v109, v17, v15
        v_mov_b32 v17, v110 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v110, v110, v14
        v_fmac_f32 v110, v17, v15
        v_mov_b32 v17, v111 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v111, v111, v14
        v_fmac_f32 v111, v17, v15
        v_mov_b32 v17, v112 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v112, v112, v14
        v_fmac_f32 v112, v17, v15
        v_mov_b32 v17, v113 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v113, v113, v14
        v_fmac_f32 v113, v17, v15
        // the first eight lanes of each half hold that half's whole row
        v_cmp_gt_u32 vcc_lo, 8, v20
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_store_b128 v18, v[98:101] offset:16640
        ds_store_b128 v18, v[102:105] offset:16656
        ds_store_b128 v18, v[106:109] offset:16672
        ds_store_b128 v18, v[110:113] offset:16688
        s_mov_b32 exec_lo, s56
        v_cmp_eq_u32_e32 vcc_lo, 0, v20
        s_and_saveexec_b32 s56, vcc_lo
        ds_store_b32 v19, v114 offset:33024
        ds_store_b32 v19, v115 offset:33152
        s_mov_b32 exec_lo, s56
        s_cmp_gt_u32 s37, 2
        s_cbranch_scc0 .Lpublished
        v_mov_b32 v12, v152 row_ror:8 row_mask:0xf bank_mask:0xf
        v_max_f32 v13, v152, v12
        v_max_f32 v13, v13, 0xff7fffff
        v_sub_f32 v14, v152, v13
        v_mul_f32 v14, 0x3fb8aa3b, v14
        v_exp_f32 v14, v14
        v_sub_f32 v15, v12, v13
        v_mul_f32 v15, 0x3fb8aa3b, v15
        v_exp_f32 v15, v15
        v_mov_b32 v152, v13
        v_mov_b32 v16, v153 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v153, v153, v14
        v_fmac_f32 v153, v16, v15
        v_mov_b32 v17, v136 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v136, v136, v14
        v_fmac_f32 v136, v17, v15
        v_mov_b32 v17, v137 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v137, v137, v14
        v_fmac_f32 v137, v17, v15
        v_mov_b32 v17, v138 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v138, v138, v14
        v_fmac_f32 v138, v17, v15
        v_mov_b32 v17, v139 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v139, v139, v14
        v_fmac_f32 v139, v17, v15
        v_mov_b32 v17, v140 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v140, v140, v14
        v_fmac_f32 v140, v17, v15
        v_mov_b32 v17, v141 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v141, v141, v14
        v_fmac_f32 v141, v17, v15
        v_mov_b32 v17, v142 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v142, v142, v14
        v_fmac_f32 v142, v17, v15
        v_mov_b32 v17, v143 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v143, v143, v14
        v_fmac_f32 v143, v17, v15
        v_mov_b32 v17, v144 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v144, v144, v14
        v_fmac_f32 v144, v17, v15
        v_mov_b32 v17, v145 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v145, v145, v14
        v_fmac_f32 v145, v17, v15
        v_mov_b32 v17, v146 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v146, v146, v14
        v_fmac_f32 v146, v17, v15
        v_mov_b32 v17, v147 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v147, v147, v14
        v_fmac_f32 v147, v17, v15
        v_mov_b32 v17, v148 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v148, v148, v14
        v_fmac_f32 v148, v17, v15
        v_mov_b32 v17, v149 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v149, v149, v14
        v_fmac_f32 v149, v17, v15
        v_mov_b32 v17, v150 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v150, v150, v14
        v_fmac_f32 v150, v17, v15
        v_mov_b32 v17, v151 row_ror:8 row_mask:0xf bank_mask:0xf
        v_mul_f32 v151, v151, v14
        v_fmac_f32 v151, v17, v15
        // the first eight lanes of each half hold that half's whole row
        v_cmp_gt_u32 vcc_lo, 8, v20
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        ds_store_b128 v18, v[136:139] offset:33280
        ds_store_b128 v18, v[140:143] offset:33296
        ds_store_b128 v18, v[144:147] offset:33312
        ds_store_b128 v18, v[148:151] offset:33328
        s_mov_b32 exec_lo, s56
        v_cmp_eq_u32_e32 vcc_lo, 0, v20
        s_and_saveexec_b32 s56, vcc_lo
        ds_store_b32 v19, v152 offset:49664
        ds_store_b32 v19, v153 offset:49792
        s_mov_b32 exec_lo, s56
.Lpublished:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_lshr_b32 s58, s20, 1
        s_and_b32 s59, s20, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s58, s37
        s_cbranch_scc0 .Ldone
        // this wave's row of the pass and its head
        s_add_u32 s61, s36, s58
        v_add_u32 v21, s59, v3
        s_mul_i32 s63, s61, 1536
        v_lshlrev_b32 v22, 7, v21
        v_add_u32 v22, s63, v22
        v_add_u32 v22, v22, v4
        // its slot of local memory, and where its head's maxima and row sit in it
        s_mul_i32 s64, s58, 16640
        s_lshl_b32 s65, s59, 2
        v_mov_b32 v28, s64
        v_add_u32 v28, s65, v28
        // Every wave's maximum and total in flight at once, then the fused program's fold in
        // its own order: the maximum over the waves, each wave's weight, and the weighted sum
        // wave after wave. Only when the reads are waited for moves; no rounding does.
        ds_load_b32 v36, v28 offset:16384
        ds_load_b32 v37, v28 offset:16392
        ds_load_b32 v38, v28 offset:16400
        ds_load_b32 v39, v28 offset:16408
        ds_load_b32 v40, v28 offset:16416
        ds_load_b32 v41, v28 offset:16424
        ds_load_b32 v42, v28 offset:16432
        ds_load_b32 v43, v28 offset:16440
        ds_load_b32 v44, v28 offset:16448
        ds_load_b32 v45, v28 offset:16456
        ds_load_b32 v46, v28 offset:16464
        ds_load_b32 v47, v28 offset:16472
        ds_load_b32 v48, v28 offset:16480
        ds_load_b32 v49, v28 offset:16488
        ds_load_b32 v50, v28 offset:16496
        ds_load_b32 v51, v28 offset:16504
        ds_load_b32 v52, v28 offset:16512
        ds_load_b32 v53, v28 offset:16520
        ds_load_b32 v54, v28 offset:16528
        ds_load_b32 v55, v28 offset:16536
        ds_load_b32 v56, v28 offset:16544
        ds_load_b32 v57, v28 offset:16552
        ds_load_b32 v58, v28 offset:16560
        ds_load_b32 v59, v28 offset:16568
        ds_load_b32 v60, v28 offset:16576
        ds_load_b32 v61, v28 offset:16584
        ds_load_b32 v62, v28 offset:16592
        ds_load_b32 v63, v28 offset:16600
        ds_load_b32 v64, v28 offset:16608
        ds_load_b32 v65, v28 offset:16616
        ds_load_b32 v66, v28 offset:16624
        ds_load_b32 v67, v28 offset:16632
        s_wait_dscnt 0x0
        v_mov_b32 v29, 0xff800000
        v_max_f32 v29, v29, v36
        v_max_f32 v29, v29, v37
        v_max_f32 v29, v29, v38
        v_max_f32 v29, v29, v39
        v_max_f32 v29, v29, v40
        v_max_f32 v29, v29, v41
        v_max_f32 v29, v29, v42
        v_max_f32 v29, v29, v43
        v_max_f32 v29, v29, v44
        v_max_f32 v29, v29, v45
        v_max_f32 v29, v29, v46
        v_max_f32 v29, v29, v47
        v_max_f32 v29, v29, v48
        v_max_f32 v29, v29, v49
        v_max_f32 v29, v29, v50
        v_max_f32 v29, v29, v51
        // an empty slice holds the starting maximum; clamping turns its weight into zero
        v_max_f32 v29, v29, 0xff7fffff
        v_mov_b32 v31, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_sub_f32 v36, v36, v29
        v_mul_f32 v36, 0x3fb8aa3b, v36
        v_exp_f32 v36, v36
        v_sub_f32 v37, v37, v29
        v_mul_f32 v37, 0x3fb8aa3b, v37
        v_exp_f32 v37, v37
        v_sub_f32 v38, v38, v29
        v_mul_f32 v38, 0x3fb8aa3b, v38
        v_exp_f32 v38, v38
        v_sub_f32 v39, v39, v29
        v_mul_f32 v39, 0x3fb8aa3b, v39
        v_exp_f32 v39, v39
        v_sub_f32 v40, v40, v29
        v_mul_f32 v40, 0x3fb8aa3b, v40
        v_exp_f32 v40, v40
        v_sub_f32 v41, v41, v29
        v_mul_f32 v41, 0x3fb8aa3b, v41
        v_exp_f32 v41, v41
        v_sub_f32 v42, v42, v29
        v_mul_f32 v42, 0x3fb8aa3b, v42
        v_exp_f32 v42, v42
        v_sub_f32 v43, v43, v29
        v_mul_f32 v43, 0x3fb8aa3b, v43
        v_exp_f32 v43, v43
        v_sub_f32 v44, v44, v29
        v_mul_f32 v44, 0x3fb8aa3b, v44
        v_exp_f32 v44, v44
        v_sub_f32 v45, v45, v29
        v_mul_f32 v45, 0x3fb8aa3b, v45
        v_exp_f32 v45, v45
        v_sub_f32 v46, v46, v29
        v_mul_f32 v46, 0x3fb8aa3b, v46
        v_exp_f32 v46, v46
        v_sub_f32 v47, v47, v29
        v_mul_f32 v47, 0x3fb8aa3b, v47
        v_exp_f32 v47, v47
        v_sub_f32 v48, v48, v29
        v_mul_f32 v48, 0x3fb8aa3b, v48
        v_exp_f32 v48, v48
        v_sub_f32 v49, v49, v29
        v_mul_f32 v49, 0x3fb8aa3b, v49
        v_exp_f32 v49, v49
        v_sub_f32 v50, v50, v29
        v_mul_f32 v50, 0x3fb8aa3b, v50
        v_exp_f32 v50, v50
        v_sub_f32 v51, v51, v29
        v_mul_f32 v51, 0x3fb8aa3b, v51
        v_exp_f32 v51, v51
        v_lshlrev_b32 v32, 4, v1
        s_lshl_b32 s65, s59, 9
        s_wait_alu 0xfffe
        s_add_u32 s65, s65, s64
        s_wait_alu 0xfffe
        v_add_u32 v32, s65, v32
        ds_load_b128 v[68:71], v32 offset:0
        ds_load_b128 v[72:75], v32 offset:1024
        ds_load_b128 v[76:79], v32 offset:2048
        ds_load_b128 v[80:83], v32 offset:3072
        s_wait_dscnt 0x0
        v_fmac_f32 v31, v52, v36
        v_fmac_f32 v24, v68, v36
        v_fmac_f32 v25, v69, v36
        v_fmac_f32 v26, v70, v36
        v_fmac_f32 v27, v71, v36
        v_fmac_f32 v31, v53, v37
        v_fmac_f32 v24, v72, v37
        v_fmac_f32 v25, v73, v37
        v_fmac_f32 v26, v74, v37
        v_fmac_f32 v27, v75, v37
        v_fmac_f32 v31, v54, v38
        v_fmac_f32 v24, v76, v38
        v_fmac_f32 v25, v77, v38
        v_fmac_f32 v26, v78, v38
        v_fmac_f32 v27, v79, v38
        v_fmac_f32 v31, v55, v39
        v_fmac_f32 v24, v80, v39
        v_fmac_f32 v25, v81, v39
        v_fmac_f32 v26, v82, v39
        v_fmac_f32 v27, v83, v39
        ds_load_b128 v[68:71], v32 offset:4096
        ds_load_b128 v[72:75], v32 offset:5120
        ds_load_b128 v[76:79], v32 offset:6144
        ds_load_b128 v[80:83], v32 offset:7168
        s_wait_dscnt 0x0
        v_fmac_f32 v31, v56, v40
        v_fmac_f32 v24, v68, v40
        v_fmac_f32 v25, v69, v40
        v_fmac_f32 v26, v70, v40
        v_fmac_f32 v27, v71, v40
        v_fmac_f32 v31, v57, v41
        v_fmac_f32 v24, v72, v41
        v_fmac_f32 v25, v73, v41
        v_fmac_f32 v26, v74, v41
        v_fmac_f32 v27, v75, v41
        v_fmac_f32 v31, v58, v42
        v_fmac_f32 v24, v76, v42
        v_fmac_f32 v25, v77, v42
        v_fmac_f32 v26, v78, v42
        v_fmac_f32 v27, v79, v42
        v_fmac_f32 v31, v59, v43
        v_fmac_f32 v24, v80, v43
        v_fmac_f32 v25, v81, v43
        v_fmac_f32 v26, v82, v43
        v_fmac_f32 v27, v83, v43
        ds_load_b128 v[68:71], v32 offset:8192
        ds_load_b128 v[72:75], v32 offset:9216
        ds_load_b128 v[76:79], v32 offset:10240
        ds_load_b128 v[80:83], v32 offset:11264
        s_wait_dscnt 0x0
        v_fmac_f32 v31, v60, v44
        v_fmac_f32 v24, v68, v44
        v_fmac_f32 v25, v69, v44
        v_fmac_f32 v26, v70, v44
        v_fmac_f32 v27, v71, v44
        v_fmac_f32 v31, v61, v45
        v_fmac_f32 v24, v72, v45
        v_fmac_f32 v25, v73, v45
        v_fmac_f32 v26, v74, v45
        v_fmac_f32 v27, v75, v45
        v_fmac_f32 v31, v62, v46
        v_fmac_f32 v24, v76, v46
        v_fmac_f32 v25, v77, v46
        v_fmac_f32 v26, v78, v46
        v_fmac_f32 v27, v79, v46
        v_fmac_f32 v31, v63, v47
        v_fmac_f32 v24, v80, v47
        v_fmac_f32 v25, v81, v47
        v_fmac_f32 v26, v82, v47
        v_fmac_f32 v27, v83, v47
        ds_load_b128 v[68:71], v32 offset:12288
        ds_load_b128 v[72:75], v32 offset:13312
        ds_load_b128 v[76:79], v32 offset:14336
        ds_load_b128 v[80:83], v32 offset:15360
        s_wait_dscnt 0x0
        v_fmac_f32 v31, v64, v48
        v_fmac_f32 v24, v68, v48
        v_fmac_f32 v25, v69, v48
        v_fmac_f32 v26, v70, v48
        v_fmac_f32 v27, v71, v48
        v_fmac_f32 v31, v65, v49
        v_fmac_f32 v24, v72, v49
        v_fmac_f32 v25, v73, v49
        v_fmac_f32 v26, v74, v49
        v_fmac_f32 v27, v75, v49
        v_fmac_f32 v31, v66, v50
        v_fmac_f32 v24, v76, v50
        v_fmac_f32 v25, v77, v50
        v_fmac_f32 v26, v78, v50
        v_fmac_f32 v27, v79, v50
        v_fmac_f32 v31, v67, v51
        v_fmac_f32 v24, v80, v51
        v_fmac_f32 v25, v81, v51
        v_fmac_f32 v26, v82, v51
        v_fmac_f32 v27, v83, v51
        s_cmp_eq_u32 s41, 0
        s_cbranch_scc1 .Lwhole
        // this row's own scratch block: its maxima and totals, its rows and its counters
        s_mul_i32 s66, s62, s61
        s_add_u32 s68, s12, s66
        s_addc_u32 s69, s13, 0
        s_add_u32 s70, s44, s66
        s_addc_u32 s71, s45, 0
        s_add_u32 s72, s46, s66
        s_addc_u32 s73, s47, 0
        v_readfirstlane_b32 s52, v21
        s_lshl_b32 s53, s52, s40
        s_wait_alu 0xfffe
        s_add_u32 s54, s53, s39
        s_add_u32 s74, s41, 1
        v_lshlrev_b32 v33, 4, v1
        // this slice's maximum and total
        s_wait_alu 0xfffe
        s_lshl_b32 s55, s54, 4
        s_wait_alu 0xfffe
        v_mov_b32 v86, s55
        v_mov_b32 v84, v29
        v_mov_b32 v85, v31
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dwordx2 v86, v[84:85], s[70:71] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s56
        // and the row it accumulated, four elements a lane
        s_lshl_b32 s55, s54, 9
        s_wait_alu 0xfffe
        v_mov_b32 v87, s55
        v_add_u32 v87, v33, v87
        global_store_dwordx4 v87, v[24:27], s[68:69] scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // announce the slice
        s_wait_alu 0xf1ff
        v_mov_b32 v88, s52
        v_lshlrev_b32 v88, 2, v88
        v_mov_b32 v89, 1
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_atomic_add_u32 v90, v88, v89, s[72:73] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s56
        v_readfirstlane_b32 s75, v90
        s_add_u32 s75, s75, 1
        s_cmp_lg_u32 s75, s74
        s_cbranch_scc1 .Ldone
        // the last slice folds every slice of this head: every slice's maximum, total and
        // row in flight at once, then the fused program's fold in its own order
        s_lshl_b32 s76, s53, 4
        s_lshl_b32 s77, s53, 9
        v_mov_b32 v91, s76
        v_mov_b32 v92, s77
        v_add_u32 v92, v33, v92
        s_cmp_eq_u32 s74, 4
        s_cbranch_scc1 .Lfourslices
        s_cmp_eq_u32 s74, 8
        s_cbranch_scc1 .Leightslices
        global_load_dwordx2 v[36:37], v91, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[68:71], v92, s[68:69] offset:0 scope:SCOPE_DEV
        global_load_dwordx2 v[38:39], v91, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[72:75], v92, s[68:69] offset:512 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mov_b32 v29, 0xff800000
        v_max_f32 v29, v29, v36
        v_max_f32 v29, v29, v38
        v_max_f32 v29, v29, 0xff7fffff
        v_mov_b32 v31, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_sub_f32 v30, v36, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v37, v30
        v_fmac_f32 v24, v68, v30
        v_fmac_f32 v25, v69, v30
        v_fmac_f32 v26, v70, v30
        v_fmac_f32 v27, v71, v30
        v_sub_f32 v30, v38, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v39, v30
        v_fmac_f32 v24, v72, v30
        v_fmac_f32 v25, v73, v30
        v_fmac_f32 v26, v74, v30
        v_fmac_f32 v27, v75, v30
        s_branch .Lslicesfolded
.Lfourslices:
        global_load_dwordx2 v[36:37], v91, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[68:71], v92, s[68:69] offset:0 scope:SCOPE_DEV
        global_load_dwordx2 v[38:39], v91, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[72:75], v92, s[68:69] offset:512 scope:SCOPE_DEV
        global_load_dwordx2 v[40:41], v91, s[70:71] offset:32 scope:SCOPE_DEV
        global_load_dwordx4 v[76:79], v92, s[68:69] offset:1024 scope:SCOPE_DEV
        global_load_dwordx2 v[42:43], v91, s[70:71] offset:48 scope:SCOPE_DEV
        global_load_dwordx4 v[80:83], v92, s[68:69] offset:1536 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mov_b32 v29, 0xff800000
        v_max_f32 v29, v29, v36
        v_max_f32 v29, v29, v38
        v_max_f32 v29, v29, v40
        v_max_f32 v29, v29, v42
        v_max_f32 v29, v29, 0xff7fffff
        v_mov_b32 v31, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_sub_f32 v30, v36, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v37, v30
        v_fmac_f32 v24, v68, v30
        v_fmac_f32 v25, v69, v30
        v_fmac_f32 v26, v70, v30
        v_fmac_f32 v27, v71, v30
        v_sub_f32 v30, v38, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v39, v30
        v_fmac_f32 v24, v72, v30
        v_fmac_f32 v25, v73, v30
        v_fmac_f32 v26, v74, v30
        v_fmac_f32 v27, v75, v30
        v_sub_f32 v30, v40, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v41, v30
        v_fmac_f32 v24, v76, v30
        v_fmac_f32 v25, v77, v30
        v_fmac_f32 v26, v78, v30
        v_fmac_f32 v27, v79, v30
        v_sub_f32 v30, v42, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v43, v30
        v_fmac_f32 v24, v80, v30
        v_fmac_f32 v25, v81, v30
        v_fmac_f32 v26, v82, v30
        v_fmac_f32 v27, v83, v30
        s_branch .Lslicesfolded
.Leightslices:
        global_load_dwordx2 v[36:37], v91, s[70:71] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[68:71], v92, s[68:69] offset:0 scope:SCOPE_DEV
        global_load_dwordx2 v[38:39], v91, s[70:71] offset:16 scope:SCOPE_DEV
        global_load_dwordx4 v[72:75], v92, s[68:69] offset:512 scope:SCOPE_DEV
        global_load_dwordx2 v[40:41], v91, s[70:71] offset:32 scope:SCOPE_DEV
        global_load_dwordx4 v[76:79], v92, s[68:69] offset:1024 scope:SCOPE_DEV
        global_load_dwordx2 v[42:43], v91, s[70:71] offset:48 scope:SCOPE_DEV
        global_load_dwordx4 v[80:83], v92, s[68:69] offset:1536 scope:SCOPE_DEV
        global_load_dwordx2 v[44:45], v91, s[70:71] offset:64 scope:SCOPE_DEV
        global_load_dwordx4 v[52:55], v92, s[68:69] offset:2048 scope:SCOPE_DEV
        global_load_dwordx2 v[46:47], v91, s[70:71] offset:80 scope:SCOPE_DEV
        global_load_dwordx4 v[56:59], v92, s[68:69] offset:2560 scope:SCOPE_DEV
        global_load_dwordx2 v[48:49], v91, s[70:71] offset:96 scope:SCOPE_DEV
        global_load_dwordx4 v[60:63], v92, s[68:69] offset:3072 scope:SCOPE_DEV
        global_load_dwordx2 v[50:51], v91, s[70:71] offset:112 scope:SCOPE_DEV
        global_load_dwordx4 v[64:67], v92, s[68:69] offset:3584 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_mov_b32 v29, 0xff800000
        v_max_f32 v29, v29, v36
        v_max_f32 v29, v29, v38
        v_max_f32 v29, v29, v40
        v_max_f32 v29, v29, v42
        v_max_f32 v29, v29, v44
        v_max_f32 v29, v29, v46
        v_max_f32 v29, v29, v48
        v_max_f32 v29, v29, v50
        v_max_f32 v29, v29, 0xff7fffff
        v_mov_b32 v31, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_sub_f32 v30, v36, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v37, v30
        v_fmac_f32 v24, v68, v30
        v_fmac_f32 v25, v69, v30
        v_fmac_f32 v26, v70, v30
        v_fmac_f32 v27, v71, v30
        v_sub_f32 v30, v38, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v39, v30
        v_fmac_f32 v24, v72, v30
        v_fmac_f32 v25, v73, v30
        v_fmac_f32 v26, v74, v30
        v_fmac_f32 v27, v75, v30
        v_sub_f32 v30, v40, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v41, v30
        v_fmac_f32 v24, v76, v30
        v_fmac_f32 v25, v77, v30
        v_fmac_f32 v26, v78, v30
        v_fmac_f32 v27, v79, v30
        v_sub_f32 v30, v42, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v43, v30
        v_fmac_f32 v24, v80, v30
        v_fmac_f32 v25, v81, v30
        v_fmac_f32 v26, v82, v30
        v_fmac_f32 v27, v83, v30
        v_sub_f32 v30, v44, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v45, v30
        v_fmac_f32 v24, v52, v30
        v_fmac_f32 v25, v53, v30
        v_fmac_f32 v26, v54, v30
        v_fmac_f32 v27, v55, v30
        v_sub_f32 v30, v46, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v47, v30
        v_fmac_f32 v24, v56, v30
        v_fmac_f32 v25, v57, v30
        v_fmac_f32 v26, v58, v30
        v_fmac_f32 v27, v59, v30
        v_sub_f32 v30, v48, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v49, v30
        v_fmac_f32 v24, v60, v30
        v_fmac_f32 v25, v61, v30
        v_fmac_f32 v26, v62, v30
        v_fmac_f32 v27, v63, v30
        v_sub_f32 v30, v50, v29
        v_mul_f32 v30, 0x3fb8aa3b, v30
        v_exp_f32 v30, v30
        s_nop 1
        v_fmac_f32 v31, v51, v30
        v_fmac_f32 v24, v64, v30
        v_fmac_f32 v25, v65, v30
        v_fmac_f32 v26, v66, v30
        v_fmac_f32 v27, v67, v30
        s_branch .Lslicesfolded
.Lslicesfolded:
        // the counter goes back to zero for the next step; every other slice has passed it
        v_mov_b32 v89, 0
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_mov_b32 s56, exec_lo
        s_and_b32 exec_lo, exec_lo, vcc_lo
        global_store_dword v88, v89, s[72:73] scope:SCOPE_DEV
        s_wait_storecnt 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s56
.Lwhole:
        v_rcp_f32 v31, v31
        s_nop 1
        v_mul_f32 v24, v24, v31
        v_mul_f32 v25, v25, v31
        v_mul_f32 v26, v26, v31
        v_mul_f32 v27, v27, v31
        v_lshlrev_b32 v23, 2, v22
        global_store_dwordx4 v23, v[24:27], s[4:5]
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
