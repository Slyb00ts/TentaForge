// =============================================================================
// File: nano_rows_visit_gfx1201_v1.s
// Description: The update of Nano's three residual streams in BF16, and one or two normalized reads with their codes, two waves a row.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_rows_visit_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx8 s[12:19], s[0:1], 0x20
        s_load_dwordx8 s[20:27], s[0:1], 0x40
        v_and_b32 v1, 0x3ff, v0
        v_and_b32 v0, 31, v0
        v_lshrrev_b32 v1, 5, v1
        v_readfirstlane_b32 s46, v1
        s_mov_b32 s76, 0x76543210
        s_mov_b32 s77, 0xfedcba98
        s_mov_b32 s78, 0x07060302
        s_mov_b32 s79, 0x4b400000
        s_wait_kmcnt 0x0
        s_load_dwordx16 s[28:43], s[14:15], 0x0
        s_load_dwordx2 s[44:45], s[14:15], 0x40
        s_and_b32 s48, s46, 1
        s_lshr_b32 s49, s46, 1
        s_lshl_b32 s47, ttmp9, 3
        s_add_u32 s47, s47, s49
        // s47 the row, s48 its half, s49 its place in the workgroup; the places of a lane in a stream, a row and a tile
        v_lshlrev_b32 v1, 4, v0
        v_lshlrev_b32 v2, 5, v0
        s_and_b32 s50, s47, 15
        v_lshrrev_b32 v4, 2, v0
        v_mul_u32_u24 v4, 576, v4
        v_and_b32 v5, 1, v0
        v_lshlrev_b32 v5, 8, v5
        v_bfe_u32 v3, v0, 1, 1
        v_lshlrev_b32 v3, 3, v3
        v_add3_u32 v3, v3, v4, v5
        s_lshl_b32 s51, s50, 4
        s_add_u32 s51, s51, 64
        v_add_nc_u32 v3, s51, v3
        s_lshl_b32 s51, s50, 2
        s_wait_alu 0xfffe
        v_add_nc_u32 v4, s51, v4
        s_lshr_b32 s50, s47, 4
        s_wait_alu 0xfffe
        s_mul_hi_u32 s53, s50, 55296
        s_mul_i32 s52, s50, 55296
        s_mul_i32 s51, s48, 27648
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s51
        s_addc_u32 s53, s53, 0
        s_cmp_eq_u64 s[24:25], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s24, s24, s54
        s_addc_u32 s25, s25, s55
        s_cmp_eq_u64 s[26:27], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s26, s26, s54
        s_addc_u32 s27, s27, s55
        s_cmp_ge_u32 s47, s22
        s_cbranch_scc1 .Lblank
        s_mul_hi_u32 s53, s47, 18432
        s_mul_i32 s52, s47, 18432
        s_mul_i32 s51, s48, 9216
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s51
        s_addc_u32 s53, s53, 0
        s_cmp_eq_u64 s[4:5], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s4, s4, s54
        s_addc_u32 s5, s5, s55
        s_mul_hi_u32 s53, s47, 12288
        s_mul_i32 s52, s47, 12288
        s_mul_i32 s51, s48, 6144
        s_wait_alu 0xfffe
        s_add_u32 s52, s52, s51
        s_addc_u32 s53, s53, 0
        s_cmp_eq_u64 s[6:7], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s6, s6, s54
        s_addc_u32 s7, s7, s55
        s_cmp_eq_u64 s[8:9], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s8, s8, s54
        s_addc_u32 s9, s9, s55
        s_cmp_eq_u64 s[10:11], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s10, s10, s54
        s_addc_u32 s11, s11, s55
        s_cmp_eq_u64 s[12:13], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s12, s12, s54
        s_addc_u32 s13, s13, s55
        s_mul_i32 s52, s48, 6144
        s_mov_b32 s53, 0
        s_cmp_eq_u64 s[16:17], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s16, s16, s54
        s_addc_u32 s17, s17, s55
        s_cmp_eq_u64 s[18:19], 0
        s_cselect_b32 s54, 0, s52
        s_cselect_b32 s55, 0, s53
        s_add_u32 s18, s18, s54
        s_addc_u32 s19, s19, s55
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc0 .Lboth
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:0
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:512
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:1024
        global_load_dwordx4 v[172:175], v2, s[6:7] offset:0
        global_load_dwordx4 v[176:179], v2, s[6:7] offset:16
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:1536
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:2048
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:2560
        global_load_dwordx4 v[200:203], v2, s[6:7] offset:1024
        global_load_dwordx4 v[204:207], v2, s[6:7] offset:1040
        s_wait_loadcnt 5
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one0
        v_mov_b32 v40, v172
        v_mov_b32 v41, v173
        v_mov_b32 v42, v174
        v_mov_b32 v43, v175
        v_mov_b32 v44, v176
        v_mov_b32 v45, v177
        v_mov_b32 v46, v178
        v_mov_b32 v47, v179
        v_mov_b32 v48, v172
        v_mov_b32 v49, v173
        v_mov_b32 v50, v174
        v_mov_b32 v51, v175
        v_mov_b32 v52, v176
        v_mov_b32 v53, v177
        v_mov_b32 v54, v178
        v_mov_b32 v55, v179
        v_mov_b32 v56, v172
        v_mov_b32 v57, v173
        v_mov_b32 v58, v174
        v_mov_b32 v59, v175
        v_mov_b32 v60, v176
        v_mov_b32 v61, v177
        v_mov_b32 v62, v178
        v_mov_b32 v63, v179
        s_branch .Lmixed_one0
.Lmix_one0:
        v_lshlrev_b32 v16, 16, v160
        v_and_b32 v17, 0xffff0000, v160
        v_lshlrev_b32 v18, 16, v161
        v_and_b32 v19, 0xffff0000, v161
        v_lshlrev_b32 v20, 16, v162
        v_and_b32 v21, 0xffff0000, v162
        v_lshlrev_b32 v22, 16, v163
        v_and_b32 v23, 0xffff0000, v163
        v_lshlrev_b32 v24, 16, v164
        v_and_b32 v25, 0xffff0000, v164
        v_lshlrev_b32 v26, 16, v165
        v_and_b32 v27, 0xffff0000, v165
        v_lshlrev_b32 v28, 16, v166
        v_and_b32 v29, 0xffff0000, v166
        v_lshlrev_b32 v30, 16, v167
        v_and_b32 v31, 0xffff0000, v167
        v_lshlrev_b32 v32, 16, v168
        v_and_b32 v33, 0xffff0000, v168
        v_lshlrev_b32 v34, 16, v169
        v_and_b32 v35, 0xffff0000, v169
        v_lshlrev_b32 v36, 16, v170
        v_and_b32 v37, 0xffff0000, v170
        v_lshlrev_b32 v38, 16, v171
        v_and_b32 v39, 0xffff0000, v171
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v172
        v_fmac_f32 v41, s37, v173
        v_fmac_f32 v42, s37, v174
        v_fmac_f32 v43, s37, v175
        v_fmac_f32 v44, s37, v176
        v_fmac_f32 v45, s37, v177
        v_fmac_f32 v46, s37, v178
        v_fmac_f32 v47, s37, v179
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v172
        v_fmac_f32 v49, s38, v173
        v_fmac_f32 v50, s38, v174
        v_fmac_f32 v51, s38, v175
        v_fmac_f32 v52, s38, v176
        v_fmac_f32 v53, s38, v177
        v_fmac_f32 v54, s38, v178
        v_fmac_f32 v55, s38, v179
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v172
        v_fmac_f32 v57, s39, v173
        v_fmac_f32 v58, s39, v174
        v_fmac_f32 v59, s39, v175
        v_fmac_f32 v60, s39, v176
        v_fmac_f32 v61, s39, v177
        v_fmac_f32 v62, s39, v178
        v_fmac_f32 v63, s39, v179
.Lmixed_one0:
        v_mul_f32 v64, s40, v40
        v_mul_f32 v65, s40, v41
        v_mul_f32 v66, s40, v42
        v_mul_f32 v67, s40, v43
        v_mul_f32 v68, s40, v44
        v_mul_f32 v69, s40, v45
        v_mul_f32 v70, s40, v46
        v_mul_f32 v71, s40, v47
        v_fmac_f32 v64, s41, v48
        v_fmac_f32 v65, s41, v49
        v_fmac_f32 v66, s41, v50
        v_fmac_f32 v67, s41, v51
        v_fmac_f32 v68, s41, v52
        v_fmac_f32 v69, s41, v53
        v_fmac_f32 v70, s41, v54
        v_fmac_f32 v71, s41, v55
        v_fmac_f32 v64, s42, v56
        v_fmac_f32 v65, s42, v57
        v_fmac_f32 v66, s42, v58
        v_fmac_f32 v67, s42, v59
        v_fmac_f32 v68, s42, v60
        v_fmac_f32 v69, s42, v61
        v_fmac_f32 v70, s42, v62
        v_fmac_f32 v71, s42, v63
        v_fmac_f32 v14, v64, v64
        v_fmac_f32 v14, v65, v65
        v_fmac_f32 v14, v66, v66
        v_fmac_f32 v14, v67, v67
        v_fmac_f32 v14, v68, v68
        v_fmac_f32 v14, v69, v69
        v_fmac_f32 v14, v70, v70
        v_fmac_f32 v14, v71, v71
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_one0
        v_mul_f32 v112, s43, v40
        v_mul_f32 v113, s43, v41
        v_mul_f32 v114, s43, v42
        v_mul_f32 v115, s43, v43
        v_mul_f32 v116, s43, v44
        v_mul_f32 v117, s43, v45
        v_mul_f32 v118, s43, v46
        v_mul_f32 v119, s43, v47
        v_fmac_f32 v112, s44, v48
        v_fmac_f32 v113, s44, v49
        v_fmac_f32 v114, s44, v50
        v_fmac_f32 v115, s44, v51
        v_fmac_f32 v116, s44, v52
        v_fmac_f32 v117, s44, v53
        v_fmac_f32 v118, s44, v54
        v_fmac_f32 v119, s44, v55
        v_fmac_f32 v112, s45, v56
        v_fmac_f32 v113, s45, v57
        v_fmac_f32 v114, s45, v58
        v_fmac_f32 v115, s45, v59
        v_fmac_f32 v116, s45, v60
        v_fmac_f32 v117, s45, v61
        v_fmac_f32 v118, s45, v62
        v_fmac_f32 v119, s45, v63
        v_fmac_f32 v15, v112, v112
        v_fmac_f32 v15, v113, v113
        v_fmac_f32 v15, v114, v114
        v_fmac_f32 v15, v115, v115
        v_fmac_f32 v15, v116, v116
        v_fmac_f32 v15, v117, v117
        v_fmac_f32 v15, v118, v118
        v_fmac_f32 v15, v119, v119
.Lnext_one0:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:0
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:512
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:1024
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:3072
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:3584
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:4096
        global_load_dwordx4 v[172:175], v2, s[6:7] offset:2048
        global_load_dwordx4 v[176:179], v2, s[6:7] offset:2064
        s_wait_loadcnt 5
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one1
        v_mov_b32 v40, v200
        v_mov_b32 v41, v201
        v_mov_b32 v42, v202
        v_mov_b32 v43, v203
        v_mov_b32 v44, v204
        v_mov_b32 v45, v205
        v_mov_b32 v46, v206
        v_mov_b32 v47, v207
        v_mov_b32 v48, v200
        v_mov_b32 v49, v201
        v_mov_b32 v50, v202
        v_mov_b32 v51, v203
        v_mov_b32 v52, v204
        v_mov_b32 v53, v205
        v_mov_b32 v54, v206
        v_mov_b32 v55, v207
        v_mov_b32 v56, v200
        v_mov_b32 v57, v201
        v_mov_b32 v58, v202
        v_mov_b32 v59, v203
        v_mov_b32 v60, v204
        v_mov_b32 v61, v205
        v_mov_b32 v62, v206
        v_mov_b32 v63, v207
        s_branch .Lmixed_one1
.Lmix_one1:
        v_lshlrev_b32 v16, 16, v188
        v_and_b32 v17, 0xffff0000, v188
        v_lshlrev_b32 v18, 16, v189
        v_and_b32 v19, 0xffff0000, v189
        v_lshlrev_b32 v20, 16, v190
        v_and_b32 v21, 0xffff0000, v190
        v_lshlrev_b32 v22, 16, v191
        v_and_b32 v23, 0xffff0000, v191
        v_lshlrev_b32 v24, 16, v192
        v_and_b32 v25, 0xffff0000, v192
        v_lshlrev_b32 v26, 16, v193
        v_and_b32 v27, 0xffff0000, v193
        v_lshlrev_b32 v28, 16, v194
        v_and_b32 v29, 0xffff0000, v194
        v_lshlrev_b32 v30, 16, v195
        v_and_b32 v31, 0xffff0000, v195
        v_lshlrev_b32 v32, 16, v196
        v_and_b32 v33, 0xffff0000, v196
        v_lshlrev_b32 v34, 16, v197
        v_and_b32 v35, 0xffff0000, v197
        v_lshlrev_b32 v36, 16, v198
        v_and_b32 v37, 0xffff0000, v198
        v_lshlrev_b32 v38, 16, v199
        v_and_b32 v39, 0xffff0000, v199
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v200
        v_fmac_f32 v41, s37, v201
        v_fmac_f32 v42, s37, v202
        v_fmac_f32 v43, s37, v203
        v_fmac_f32 v44, s37, v204
        v_fmac_f32 v45, s37, v205
        v_fmac_f32 v46, s37, v206
        v_fmac_f32 v47, s37, v207
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v200
        v_fmac_f32 v49, s38, v201
        v_fmac_f32 v50, s38, v202
        v_fmac_f32 v51, s38, v203
        v_fmac_f32 v52, s38, v204
        v_fmac_f32 v53, s38, v205
        v_fmac_f32 v54, s38, v206
        v_fmac_f32 v55, s38, v207
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v200
        v_fmac_f32 v57, s39, v201
        v_fmac_f32 v58, s39, v202
        v_fmac_f32 v59, s39, v203
        v_fmac_f32 v60, s39, v204
        v_fmac_f32 v61, s39, v205
        v_fmac_f32 v62, s39, v206
        v_fmac_f32 v63, s39, v207
.Lmixed_one1:
        v_mul_f32 v72, s40, v40
        v_mul_f32 v73, s40, v41
        v_mul_f32 v74, s40, v42
        v_mul_f32 v75, s40, v43
        v_mul_f32 v76, s40, v44
        v_mul_f32 v77, s40, v45
        v_mul_f32 v78, s40, v46
        v_mul_f32 v79, s40, v47
        v_fmac_f32 v72, s41, v48
        v_fmac_f32 v73, s41, v49
        v_fmac_f32 v74, s41, v50
        v_fmac_f32 v75, s41, v51
        v_fmac_f32 v76, s41, v52
        v_fmac_f32 v77, s41, v53
        v_fmac_f32 v78, s41, v54
        v_fmac_f32 v79, s41, v55
        v_fmac_f32 v72, s42, v56
        v_fmac_f32 v73, s42, v57
        v_fmac_f32 v74, s42, v58
        v_fmac_f32 v75, s42, v59
        v_fmac_f32 v76, s42, v60
        v_fmac_f32 v77, s42, v61
        v_fmac_f32 v78, s42, v62
        v_fmac_f32 v79, s42, v63
        v_fmac_f32 v14, v72, v72
        v_fmac_f32 v14, v73, v73
        v_fmac_f32 v14, v74, v74
        v_fmac_f32 v14, v75, v75
        v_fmac_f32 v14, v76, v76
        v_fmac_f32 v14, v77, v77
        v_fmac_f32 v14, v78, v78
        v_fmac_f32 v14, v79, v79
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_one1
        v_mul_f32 v120, s43, v40
        v_mul_f32 v121, s43, v41
        v_mul_f32 v122, s43, v42
        v_mul_f32 v123, s43, v43
        v_mul_f32 v124, s43, v44
        v_mul_f32 v125, s43, v45
        v_mul_f32 v126, s43, v46
        v_mul_f32 v127, s43, v47
        v_fmac_f32 v120, s44, v48
        v_fmac_f32 v121, s44, v49
        v_fmac_f32 v122, s44, v50
        v_fmac_f32 v123, s44, v51
        v_fmac_f32 v124, s44, v52
        v_fmac_f32 v125, s44, v53
        v_fmac_f32 v126, s44, v54
        v_fmac_f32 v127, s44, v55
        v_fmac_f32 v120, s45, v56
        v_fmac_f32 v121, s45, v57
        v_fmac_f32 v122, s45, v58
        v_fmac_f32 v123, s45, v59
        v_fmac_f32 v124, s45, v60
        v_fmac_f32 v125, s45, v61
        v_fmac_f32 v126, s45, v62
        v_fmac_f32 v127, s45, v63
        v_fmac_f32 v15, v120, v120
        v_fmac_f32 v15, v121, v121
        v_fmac_f32 v15, v122, v122
        v_fmac_f32 v15, v123, v123
        v_fmac_f32 v15, v124, v124
        v_fmac_f32 v15, v125, v125
        v_fmac_f32 v15, v126, v126
        v_fmac_f32 v15, v127, v127
.Lnext_one1:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:1536
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:2048
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:2560
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:4608
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:5120
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:5632
        global_load_dwordx4 v[200:203], v2, s[6:7] offset:3072
        global_load_dwordx4 v[204:207], v2, s[6:7] offset:3088
        s_wait_loadcnt 5
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one2
        v_mov_b32 v40, v172
        v_mov_b32 v41, v173
        v_mov_b32 v42, v174
        v_mov_b32 v43, v175
        v_mov_b32 v44, v176
        v_mov_b32 v45, v177
        v_mov_b32 v46, v178
        v_mov_b32 v47, v179
        v_mov_b32 v48, v172
        v_mov_b32 v49, v173
        v_mov_b32 v50, v174
        v_mov_b32 v51, v175
        v_mov_b32 v52, v176
        v_mov_b32 v53, v177
        v_mov_b32 v54, v178
        v_mov_b32 v55, v179
        v_mov_b32 v56, v172
        v_mov_b32 v57, v173
        v_mov_b32 v58, v174
        v_mov_b32 v59, v175
        v_mov_b32 v60, v176
        v_mov_b32 v61, v177
        v_mov_b32 v62, v178
        v_mov_b32 v63, v179
        s_branch .Lmixed_one2
.Lmix_one2:
        v_lshlrev_b32 v16, 16, v160
        v_and_b32 v17, 0xffff0000, v160
        v_lshlrev_b32 v18, 16, v161
        v_and_b32 v19, 0xffff0000, v161
        v_lshlrev_b32 v20, 16, v162
        v_and_b32 v21, 0xffff0000, v162
        v_lshlrev_b32 v22, 16, v163
        v_and_b32 v23, 0xffff0000, v163
        v_lshlrev_b32 v24, 16, v164
        v_and_b32 v25, 0xffff0000, v164
        v_lshlrev_b32 v26, 16, v165
        v_and_b32 v27, 0xffff0000, v165
        v_lshlrev_b32 v28, 16, v166
        v_and_b32 v29, 0xffff0000, v166
        v_lshlrev_b32 v30, 16, v167
        v_and_b32 v31, 0xffff0000, v167
        v_lshlrev_b32 v32, 16, v168
        v_and_b32 v33, 0xffff0000, v168
        v_lshlrev_b32 v34, 16, v169
        v_and_b32 v35, 0xffff0000, v169
        v_lshlrev_b32 v36, 16, v170
        v_and_b32 v37, 0xffff0000, v170
        v_lshlrev_b32 v38, 16, v171
        v_and_b32 v39, 0xffff0000, v171
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v172
        v_fmac_f32 v41, s37, v173
        v_fmac_f32 v42, s37, v174
        v_fmac_f32 v43, s37, v175
        v_fmac_f32 v44, s37, v176
        v_fmac_f32 v45, s37, v177
        v_fmac_f32 v46, s37, v178
        v_fmac_f32 v47, s37, v179
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v172
        v_fmac_f32 v49, s38, v173
        v_fmac_f32 v50, s38, v174
        v_fmac_f32 v51, s38, v175
        v_fmac_f32 v52, s38, v176
        v_fmac_f32 v53, s38, v177
        v_fmac_f32 v54, s38, v178
        v_fmac_f32 v55, s38, v179
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v172
        v_fmac_f32 v57, s39, v173
        v_fmac_f32 v58, s39, v174
        v_fmac_f32 v59, s39, v175
        v_fmac_f32 v60, s39, v176
        v_fmac_f32 v61, s39, v177
        v_fmac_f32 v62, s39, v178
        v_fmac_f32 v63, s39, v179
.Lmixed_one2:
        v_mul_f32 v80, s40, v40
        v_mul_f32 v81, s40, v41
        v_mul_f32 v82, s40, v42
        v_mul_f32 v83, s40, v43
        v_mul_f32 v84, s40, v44
        v_mul_f32 v85, s40, v45
        v_mul_f32 v86, s40, v46
        v_mul_f32 v87, s40, v47
        v_fmac_f32 v80, s41, v48
        v_fmac_f32 v81, s41, v49
        v_fmac_f32 v82, s41, v50
        v_fmac_f32 v83, s41, v51
        v_fmac_f32 v84, s41, v52
        v_fmac_f32 v85, s41, v53
        v_fmac_f32 v86, s41, v54
        v_fmac_f32 v87, s41, v55
        v_fmac_f32 v80, s42, v56
        v_fmac_f32 v81, s42, v57
        v_fmac_f32 v82, s42, v58
        v_fmac_f32 v83, s42, v59
        v_fmac_f32 v84, s42, v60
        v_fmac_f32 v85, s42, v61
        v_fmac_f32 v86, s42, v62
        v_fmac_f32 v87, s42, v63
        v_fmac_f32 v14, v80, v80
        v_fmac_f32 v14, v81, v81
        v_fmac_f32 v14, v82, v82
        v_fmac_f32 v14, v83, v83
        v_fmac_f32 v14, v84, v84
        v_fmac_f32 v14, v85, v85
        v_fmac_f32 v14, v86, v86
        v_fmac_f32 v14, v87, v87
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_one2
        v_mul_f32 v128, s43, v40
        v_mul_f32 v129, s43, v41
        v_mul_f32 v130, s43, v42
        v_mul_f32 v131, s43, v43
        v_mul_f32 v132, s43, v44
        v_mul_f32 v133, s43, v45
        v_mul_f32 v134, s43, v46
        v_mul_f32 v135, s43, v47
        v_fmac_f32 v128, s44, v48
        v_fmac_f32 v129, s44, v49
        v_fmac_f32 v130, s44, v50
        v_fmac_f32 v131, s44, v51
        v_fmac_f32 v132, s44, v52
        v_fmac_f32 v133, s44, v53
        v_fmac_f32 v134, s44, v54
        v_fmac_f32 v135, s44, v55
        v_fmac_f32 v128, s45, v56
        v_fmac_f32 v129, s45, v57
        v_fmac_f32 v130, s45, v58
        v_fmac_f32 v131, s45, v59
        v_fmac_f32 v132, s45, v60
        v_fmac_f32 v133, s45, v61
        v_fmac_f32 v134, s45, v62
        v_fmac_f32 v135, s45, v63
        v_fmac_f32 v15, v128, v128
        v_fmac_f32 v15, v129, v129
        v_fmac_f32 v15, v130, v130
        v_fmac_f32 v15, v131, v131
        v_fmac_f32 v15, v132, v132
        v_fmac_f32 v15, v133, v133
        v_fmac_f32 v15, v134, v134
        v_fmac_f32 v15, v135, v135
.Lnext_one2:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:3072
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:3584
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:4096
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:6144
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:6656
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:7168
        global_load_dwordx4 v[172:175], v2, s[6:7] offset:4096
        global_load_dwordx4 v[176:179], v2, s[6:7] offset:4112
        s_wait_loadcnt 5
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one3
        v_mov_b32 v40, v200
        v_mov_b32 v41, v201
        v_mov_b32 v42, v202
        v_mov_b32 v43, v203
        v_mov_b32 v44, v204
        v_mov_b32 v45, v205
        v_mov_b32 v46, v206
        v_mov_b32 v47, v207
        v_mov_b32 v48, v200
        v_mov_b32 v49, v201
        v_mov_b32 v50, v202
        v_mov_b32 v51, v203
        v_mov_b32 v52, v204
        v_mov_b32 v53, v205
        v_mov_b32 v54, v206
        v_mov_b32 v55, v207
        v_mov_b32 v56, v200
        v_mov_b32 v57, v201
        v_mov_b32 v58, v202
        v_mov_b32 v59, v203
        v_mov_b32 v60, v204
        v_mov_b32 v61, v205
        v_mov_b32 v62, v206
        v_mov_b32 v63, v207
        s_branch .Lmixed_one3
.Lmix_one3:
        v_lshlrev_b32 v16, 16, v188
        v_and_b32 v17, 0xffff0000, v188
        v_lshlrev_b32 v18, 16, v189
        v_and_b32 v19, 0xffff0000, v189
        v_lshlrev_b32 v20, 16, v190
        v_and_b32 v21, 0xffff0000, v190
        v_lshlrev_b32 v22, 16, v191
        v_and_b32 v23, 0xffff0000, v191
        v_lshlrev_b32 v24, 16, v192
        v_and_b32 v25, 0xffff0000, v192
        v_lshlrev_b32 v26, 16, v193
        v_and_b32 v27, 0xffff0000, v193
        v_lshlrev_b32 v28, 16, v194
        v_and_b32 v29, 0xffff0000, v194
        v_lshlrev_b32 v30, 16, v195
        v_and_b32 v31, 0xffff0000, v195
        v_lshlrev_b32 v32, 16, v196
        v_and_b32 v33, 0xffff0000, v196
        v_lshlrev_b32 v34, 16, v197
        v_and_b32 v35, 0xffff0000, v197
        v_lshlrev_b32 v36, 16, v198
        v_and_b32 v37, 0xffff0000, v198
        v_lshlrev_b32 v38, 16, v199
        v_and_b32 v39, 0xffff0000, v199
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v200
        v_fmac_f32 v41, s37, v201
        v_fmac_f32 v42, s37, v202
        v_fmac_f32 v43, s37, v203
        v_fmac_f32 v44, s37, v204
        v_fmac_f32 v45, s37, v205
        v_fmac_f32 v46, s37, v206
        v_fmac_f32 v47, s37, v207
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v200
        v_fmac_f32 v49, s38, v201
        v_fmac_f32 v50, s38, v202
        v_fmac_f32 v51, s38, v203
        v_fmac_f32 v52, s38, v204
        v_fmac_f32 v53, s38, v205
        v_fmac_f32 v54, s38, v206
        v_fmac_f32 v55, s38, v207
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v200
        v_fmac_f32 v57, s39, v201
        v_fmac_f32 v58, s39, v202
        v_fmac_f32 v59, s39, v203
        v_fmac_f32 v60, s39, v204
        v_fmac_f32 v61, s39, v205
        v_fmac_f32 v62, s39, v206
        v_fmac_f32 v63, s39, v207
.Lmixed_one3:
        v_mul_f32 v88, s40, v40
        v_mul_f32 v89, s40, v41
        v_mul_f32 v90, s40, v42
        v_mul_f32 v91, s40, v43
        v_mul_f32 v92, s40, v44
        v_mul_f32 v93, s40, v45
        v_mul_f32 v94, s40, v46
        v_mul_f32 v95, s40, v47
        v_fmac_f32 v88, s41, v48
        v_fmac_f32 v89, s41, v49
        v_fmac_f32 v90, s41, v50
        v_fmac_f32 v91, s41, v51
        v_fmac_f32 v92, s41, v52
        v_fmac_f32 v93, s41, v53
        v_fmac_f32 v94, s41, v54
        v_fmac_f32 v95, s41, v55
        v_fmac_f32 v88, s42, v56
        v_fmac_f32 v89, s42, v57
        v_fmac_f32 v90, s42, v58
        v_fmac_f32 v91, s42, v59
        v_fmac_f32 v92, s42, v60
        v_fmac_f32 v93, s42, v61
        v_fmac_f32 v94, s42, v62
        v_fmac_f32 v95, s42, v63
        v_fmac_f32 v14, v88, v88
        v_fmac_f32 v14, v89, v89
        v_fmac_f32 v14, v90, v90
        v_fmac_f32 v14, v91, v91
        v_fmac_f32 v14, v92, v92
        v_fmac_f32 v14, v93, v93
        v_fmac_f32 v14, v94, v94
        v_fmac_f32 v14, v95, v95
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_one3
        v_mul_f32 v136, s43, v40
        v_mul_f32 v137, s43, v41
        v_mul_f32 v138, s43, v42
        v_mul_f32 v139, s43, v43
        v_mul_f32 v140, s43, v44
        v_mul_f32 v141, s43, v45
        v_mul_f32 v142, s43, v46
        v_mul_f32 v143, s43, v47
        v_fmac_f32 v136, s44, v48
        v_fmac_f32 v137, s44, v49
        v_fmac_f32 v138, s44, v50
        v_fmac_f32 v139, s44, v51
        v_fmac_f32 v140, s44, v52
        v_fmac_f32 v141, s44, v53
        v_fmac_f32 v142, s44, v54
        v_fmac_f32 v143, s44, v55
        v_fmac_f32 v136, s45, v56
        v_fmac_f32 v137, s45, v57
        v_fmac_f32 v138, s45, v58
        v_fmac_f32 v139, s45, v59
        v_fmac_f32 v140, s45, v60
        v_fmac_f32 v141, s45, v61
        v_fmac_f32 v142, s45, v62
        v_fmac_f32 v143, s45, v63
        v_fmac_f32 v15, v136, v136
        v_fmac_f32 v15, v137, v137
        v_fmac_f32 v15, v138, v138
        v_fmac_f32 v15, v139, v139
        v_fmac_f32 v15, v140, v140
        v_fmac_f32 v15, v141, v141
        v_fmac_f32 v15, v142, v142
        v_fmac_f32 v15, v143, v143
.Lnext_one3:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:4608
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:5120
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:5632
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:7680
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:8192
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:8704
        global_load_dwordx4 v[200:203], v2, s[6:7] offset:5120
        global_load_dwordx4 v[204:207], v2, s[6:7] offset:5136
        s_wait_loadcnt 5
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one4
        v_mov_b32 v40, v172
        v_mov_b32 v41, v173
        v_mov_b32 v42, v174
        v_mov_b32 v43, v175
        v_mov_b32 v44, v176
        v_mov_b32 v45, v177
        v_mov_b32 v46, v178
        v_mov_b32 v47, v179
        v_mov_b32 v48, v172
        v_mov_b32 v49, v173
        v_mov_b32 v50, v174
        v_mov_b32 v51, v175
        v_mov_b32 v52, v176
        v_mov_b32 v53, v177
        v_mov_b32 v54, v178
        v_mov_b32 v55, v179
        v_mov_b32 v56, v172
        v_mov_b32 v57, v173
        v_mov_b32 v58, v174
        v_mov_b32 v59, v175
        v_mov_b32 v60, v176
        v_mov_b32 v61, v177
        v_mov_b32 v62, v178
        v_mov_b32 v63, v179
        s_branch .Lmixed_one4
.Lmix_one4:
        v_lshlrev_b32 v16, 16, v160
        v_and_b32 v17, 0xffff0000, v160
        v_lshlrev_b32 v18, 16, v161
        v_and_b32 v19, 0xffff0000, v161
        v_lshlrev_b32 v20, 16, v162
        v_and_b32 v21, 0xffff0000, v162
        v_lshlrev_b32 v22, 16, v163
        v_and_b32 v23, 0xffff0000, v163
        v_lshlrev_b32 v24, 16, v164
        v_and_b32 v25, 0xffff0000, v164
        v_lshlrev_b32 v26, 16, v165
        v_and_b32 v27, 0xffff0000, v165
        v_lshlrev_b32 v28, 16, v166
        v_and_b32 v29, 0xffff0000, v166
        v_lshlrev_b32 v30, 16, v167
        v_and_b32 v31, 0xffff0000, v167
        v_lshlrev_b32 v32, 16, v168
        v_and_b32 v33, 0xffff0000, v168
        v_lshlrev_b32 v34, 16, v169
        v_and_b32 v35, 0xffff0000, v169
        v_lshlrev_b32 v36, 16, v170
        v_and_b32 v37, 0xffff0000, v170
        v_lshlrev_b32 v38, 16, v171
        v_and_b32 v39, 0xffff0000, v171
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v172
        v_fmac_f32 v41, s37, v173
        v_fmac_f32 v42, s37, v174
        v_fmac_f32 v43, s37, v175
        v_fmac_f32 v44, s37, v176
        v_fmac_f32 v45, s37, v177
        v_fmac_f32 v46, s37, v178
        v_fmac_f32 v47, s37, v179
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v172
        v_fmac_f32 v49, s38, v173
        v_fmac_f32 v50, s38, v174
        v_fmac_f32 v51, s38, v175
        v_fmac_f32 v52, s38, v176
        v_fmac_f32 v53, s38, v177
        v_fmac_f32 v54, s38, v178
        v_fmac_f32 v55, s38, v179
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v172
        v_fmac_f32 v57, s39, v173
        v_fmac_f32 v58, s39, v174
        v_fmac_f32 v59, s39, v175
        v_fmac_f32 v60, s39, v176
        v_fmac_f32 v61, s39, v177
        v_fmac_f32 v62, s39, v178
        v_fmac_f32 v63, s39, v179
.Lmixed_one4:
        v_mul_f32 v96, s40, v40
        v_mul_f32 v97, s40, v41
        v_mul_f32 v98, s40, v42
        v_mul_f32 v99, s40, v43
        v_mul_f32 v100, s40, v44
        v_mul_f32 v101, s40, v45
        v_mul_f32 v102, s40, v46
        v_mul_f32 v103, s40, v47
        v_fmac_f32 v96, s41, v48
        v_fmac_f32 v97, s41, v49
        v_fmac_f32 v98, s41, v50
        v_fmac_f32 v99, s41, v51
        v_fmac_f32 v100, s41, v52
        v_fmac_f32 v101, s41, v53
        v_fmac_f32 v102, s41, v54
        v_fmac_f32 v103, s41, v55
        v_fmac_f32 v96, s42, v56
        v_fmac_f32 v97, s42, v57
        v_fmac_f32 v98, s42, v58
        v_fmac_f32 v99, s42, v59
        v_fmac_f32 v100, s42, v60
        v_fmac_f32 v101, s42, v61
        v_fmac_f32 v102, s42, v62
        v_fmac_f32 v103, s42, v63
        v_fmac_f32 v14, v96, v96
        v_fmac_f32 v14, v97, v97
        v_fmac_f32 v14, v98, v98
        v_fmac_f32 v14, v99, v99
        v_fmac_f32 v14, v100, v100
        v_fmac_f32 v14, v101, v101
        v_fmac_f32 v14, v102, v102
        v_fmac_f32 v14, v103, v103
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_one4
        v_mul_f32 v144, s43, v40
        v_mul_f32 v145, s43, v41
        v_mul_f32 v146, s43, v42
        v_mul_f32 v147, s43, v43
        v_mul_f32 v148, s43, v44
        v_mul_f32 v149, s43, v45
        v_mul_f32 v150, s43, v46
        v_mul_f32 v151, s43, v47
        v_fmac_f32 v144, s44, v48
        v_fmac_f32 v145, s44, v49
        v_fmac_f32 v146, s44, v50
        v_fmac_f32 v147, s44, v51
        v_fmac_f32 v148, s44, v52
        v_fmac_f32 v149, s44, v53
        v_fmac_f32 v150, s44, v54
        v_fmac_f32 v151, s44, v55
        v_fmac_f32 v144, s45, v56
        v_fmac_f32 v145, s45, v57
        v_fmac_f32 v146, s45, v58
        v_fmac_f32 v147, s45, v59
        v_fmac_f32 v148, s45, v60
        v_fmac_f32 v149, s45, v61
        v_fmac_f32 v150, s45, v62
        v_fmac_f32 v151, s45, v63
        v_fmac_f32 v15, v144, v144
        v_fmac_f32 v15, v145, v145
        v_fmac_f32 v15, v146, v146
        v_fmac_f32 v15, v147, v147
        v_fmac_f32 v15, v148, v148
        v_fmac_f32 v15, v149, v149
        v_fmac_f32 v15, v150, v150
        v_fmac_f32 v15, v151, v151
.Lnext_one4:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:6144
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:6656
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:7168
        s_wait_loadcnt 0
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_one5
        v_mov_b32 v40, v200
        v_mov_b32 v41, v201
        v_mov_b32 v42, v202
        v_mov_b32 v43, v203
        v_mov_b32 v44, v204
        v_mov_b32 v45, v205
        v_mov_b32 v46, v206
        v_mov_b32 v47, v207
        v_mov_b32 v48, v200
        v_mov_b32 v49, v201
        v_mov_b32 v50, v202
        v_mov_b32 v51, v203
        v_mov_b32 v52, v204
        v_mov_b32 v53, v205
        v_mov_b32 v54, v206
        v_mov_b32 v55, v207
        v_mov_b32 v56, v200
        v_mov_b32 v57, v201
        v_mov_b32 v58, v202
        v_mov_b32 v59, v203
        v_mov_b32 v60, v204
        v_mov_b32 v61, v205
        v_mov_b32 v62, v206
        v_mov_b32 v63, v207
        s_branch .Lmixed_one5
.Lmix_one5:
        v_lshlrev_b32 v16, 16, v188
        v_and_b32 v17, 0xffff0000, v188
        v_lshlrev_b32 v18, 16, v189
        v_and_b32 v19, 0xffff0000, v189
        v_lshlrev_b32 v20, 16, v190
        v_and_b32 v21, 0xffff0000, v190
        v_lshlrev_b32 v22, 16, v191
        v_and_b32 v23, 0xffff0000, v191
        v_lshlrev_b32 v24, 16, v192
        v_and_b32 v25, 0xffff0000, v192
        v_lshlrev_b32 v26, 16, v193
        v_and_b32 v27, 0xffff0000, v193
        v_lshlrev_b32 v28, 16, v194
        v_and_b32 v29, 0xffff0000, v194
        v_lshlrev_b32 v30, 16, v195
        v_and_b32 v31, 0xffff0000, v195
        v_lshlrev_b32 v32, 16, v196
        v_and_b32 v33, 0xffff0000, v196
        v_lshlrev_b32 v34, 16, v197
        v_and_b32 v35, 0xffff0000, v197
        v_lshlrev_b32 v36, 16, v198
        v_and_b32 v37, 0xffff0000, v198
        v_lshlrev_b32 v38, 16, v199
        v_and_b32 v39, 0xffff0000, v199
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v200
        v_fmac_f32 v41, s37, v201
        v_fmac_f32 v42, s37, v202
        v_fmac_f32 v43, s37, v203
        v_fmac_f32 v44, s37, v204
        v_fmac_f32 v45, s37, v205
        v_fmac_f32 v46, s37, v206
        v_fmac_f32 v47, s37, v207
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v200
        v_fmac_f32 v49, s38, v201
        v_fmac_f32 v50, s38, v202
        v_fmac_f32 v51, s38, v203
        v_fmac_f32 v52, s38, v204
        v_fmac_f32 v53, s38, v205
        v_fmac_f32 v54, s38, v206
        v_fmac_f32 v55, s38, v207
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v200
        v_fmac_f32 v57, s39, v201
        v_fmac_f32 v58, s39, v202
        v_fmac_f32 v59, s39, v203
        v_fmac_f32 v60, s39, v204
        v_fmac_f32 v61, s39, v205
        v_fmac_f32 v62, s39, v206
        v_fmac_f32 v63, s39, v207
.Lmixed_one5:
        v_mul_f32 v104, s40, v40
        v_mul_f32 v105, s40, v41
        v_mul_f32 v106, s40, v42
        v_mul_f32 v107, s40, v43
        v_mul_f32 v108, s40, v44
        v_mul_f32 v109, s40, v45
        v_mul_f32 v110, s40, v46
        v_mul_f32 v111, s40, v47
        v_fmac_f32 v104, s41, v48
        v_fmac_f32 v105, s41, v49
        v_fmac_f32 v106, s41, v50
        v_fmac_f32 v107, s41, v51
        v_fmac_f32 v108, s41, v52
        v_fmac_f32 v109, s41, v53
        v_fmac_f32 v110, s41, v54
        v_fmac_f32 v111, s41, v55
        v_fmac_f32 v104, s42, v56
        v_fmac_f32 v105, s42, v57
        v_fmac_f32 v106, s42, v58
        v_fmac_f32 v107, s42, v59
        v_fmac_f32 v108, s42, v60
        v_fmac_f32 v109, s42, v61
        v_fmac_f32 v110, s42, v62
        v_fmac_f32 v111, s42, v63
        v_fmac_f32 v14, v104, v104
        v_fmac_f32 v14, v105, v105
        v_fmac_f32 v14, v106, v106
        v_fmac_f32 v14, v107, v107
        v_fmac_f32 v14, v108, v108
        v_fmac_f32 v14, v109, v109
        v_fmac_f32 v14, v110, v110
        v_fmac_f32 v14, v111, v111
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_one5
        v_mul_f32 v152, s43, v40
        v_mul_f32 v153, s43, v41
        v_mul_f32 v154, s43, v42
        v_mul_f32 v155, s43, v43
        v_mul_f32 v156, s43, v44
        v_mul_f32 v157, s43, v45
        v_mul_f32 v158, s43, v46
        v_mul_f32 v159, s43, v47
        v_fmac_f32 v152, s44, v48
        v_fmac_f32 v153, s44, v49
        v_fmac_f32 v154, s44, v50
        v_fmac_f32 v155, s44, v51
        v_fmac_f32 v156, s44, v52
        v_fmac_f32 v157, s44, v53
        v_fmac_f32 v158, s44, v54
        v_fmac_f32 v159, s44, v55
        v_fmac_f32 v152, s45, v56
        v_fmac_f32 v153, s45, v57
        v_fmac_f32 v154, s45, v58
        v_fmac_f32 v155, s45, v59
        v_fmac_f32 v156, s45, v60
        v_fmac_f32 v157, s45, v61
        v_fmac_f32 v158, s45, v62
        v_fmac_f32 v159, s45, v63
        v_fmac_f32 v15, v152, v152
        v_fmac_f32 v15, v153, v153
        v_fmac_f32 v15, v154, v154
        v_fmac_f32 v15, v155, v155
        v_fmac_f32 v15, v156, v156
        v_fmac_f32 v15, v157, v157
        v_fmac_f32 v15, v158, v158
        v_fmac_f32 v15, v159, v159
.Lnext_one5:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:7680
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:8192
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:8704
        s_branch .Lread
.Lboth:
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:0
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:512
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:1024
        global_load_dwordx4 v[172:175], v2, s[6:7] offset:0
        global_load_dwordx4 v[176:179], v2, s[6:7] offset:16
        global_load_dwordx4 v[180:183], v2, s[8:9] offset:0
        global_load_dwordx4 v[184:187], v2, s[8:9] offset:16
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:1536
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:2048
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:2560
        global_load_dwordx4 v[200:203], v2, s[6:7] offset:1024
        global_load_dwordx4 v[204:207], v2, s[6:7] offset:1040
        global_load_dwordx4 v[208:211], v2, s[8:9] offset:1024
        global_load_dwordx4 v[212:215], v2, s[8:9] offset:1040
        s_wait_loadcnt 7
        v_add_f32 v172, v172, v180
        v_add_f32 v173, v173, v181
        v_add_f32 v174, v174, v182
        v_add_f32 v175, v175, v183
        v_add_f32 v176, v176, v184
        v_add_f32 v177, v177, v185
        v_add_f32 v178, v178, v186
        v_add_f32 v179, v179, v187
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both0
        v_mov_b32 v40, v172
        v_mov_b32 v41, v173
        v_mov_b32 v42, v174
        v_mov_b32 v43, v175
        v_mov_b32 v44, v176
        v_mov_b32 v45, v177
        v_mov_b32 v46, v178
        v_mov_b32 v47, v179
        v_mov_b32 v48, v172
        v_mov_b32 v49, v173
        v_mov_b32 v50, v174
        v_mov_b32 v51, v175
        v_mov_b32 v52, v176
        v_mov_b32 v53, v177
        v_mov_b32 v54, v178
        v_mov_b32 v55, v179
        v_mov_b32 v56, v172
        v_mov_b32 v57, v173
        v_mov_b32 v58, v174
        v_mov_b32 v59, v175
        v_mov_b32 v60, v176
        v_mov_b32 v61, v177
        v_mov_b32 v62, v178
        v_mov_b32 v63, v179
        s_branch .Lmixed_both0
.Lmix_both0:
        v_lshlrev_b32 v16, 16, v160
        v_and_b32 v17, 0xffff0000, v160
        v_lshlrev_b32 v18, 16, v161
        v_and_b32 v19, 0xffff0000, v161
        v_lshlrev_b32 v20, 16, v162
        v_and_b32 v21, 0xffff0000, v162
        v_lshlrev_b32 v22, 16, v163
        v_and_b32 v23, 0xffff0000, v163
        v_lshlrev_b32 v24, 16, v164
        v_and_b32 v25, 0xffff0000, v164
        v_lshlrev_b32 v26, 16, v165
        v_and_b32 v27, 0xffff0000, v165
        v_lshlrev_b32 v28, 16, v166
        v_and_b32 v29, 0xffff0000, v166
        v_lshlrev_b32 v30, 16, v167
        v_and_b32 v31, 0xffff0000, v167
        v_lshlrev_b32 v32, 16, v168
        v_and_b32 v33, 0xffff0000, v168
        v_lshlrev_b32 v34, 16, v169
        v_and_b32 v35, 0xffff0000, v169
        v_lshlrev_b32 v36, 16, v170
        v_and_b32 v37, 0xffff0000, v170
        v_lshlrev_b32 v38, 16, v171
        v_and_b32 v39, 0xffff0000, v171
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v172
        v_fmac_f32 v41, s37, v173
        v_fmac_f32 v42, s37, v174
        v_fmac_f32 v43, s37, v175
        v_fmac_f32 v44, s37, v176
        v_fmac_f32 v45, s37, v177
        v_fmac_f32 v46, s37, v178
        v_fmac_f32 v47, s37, v179
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v172
        v_fmac_f32 v49, s38, v173
        v_fmac_f32 v50, s38, v174
        v_fmac_f32 v51, s38, v175
        v_fmac_f32 v52, s38, v176
        v_fmac_f32 v53, s38, v177
        v_fmac_f32 v54, s38, v178
        v_fmac_f32 v55, s38, v179
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v172
        v_fmac_f32 v57, s39, v173
        v_fmac_f32 v58, s39, v174
        v_fmac_f32 v59, s39, v175
        v_fmac_f32 v60, s39, v176
        v_fmac_f32 v61, s39, v177
        v_fmac_f32 v62, s39, v178
        v_fmac_f32 v63, s39, v179
.Lmixed_both0:
        v_mul_f32 v64, s40, v40
        v_mul_f32 v65, s40, v41
        v_mul_f32 v66, s40, v42
        v_mul_f32 v67, s40, v43
        v_mul_f32 v68, s40, v44
        v_mul_f32 v69, s40, v45
        v_mul_f32 v70, s40, v46
        v_mul_f32 v71, s40, v47
        v_fmac_f32 v64, s41, v48
        v_fmac_f32 v65, s41, v49
        v_fmac_f32 v66, s41, v50
        v_fmac_f32 v67, s41, v51
        v_fmac_f32 v68, s41, v52
        v_fmac_f32 v69, s41, v53
        v_fmac_f32 v70, s41, v54
        v_fmac_f32 v71, s41, v55
        v_fmac_f32 v64, s42, v56
        v_fmac_f32 v65, s42, v57
        v_fmac_f32 v66, s42, v58
        v_fmac_f32 v67, s42, v59
        v_fmac_f32 v68, s42, v60
        v_fmac_f32 v69, s42, v61
        v_fmac_f32 v70, s42, v62
        v_fmac_f32 v71, s42, v63
        v_fmac_f32 v14, v64, v64
        v_fmac_f32 v14, v65, v65
        v_fmac_f32 v14, v66, v66
        v_fmac_f32 v14, v67, v67
        v_fmac_f32 v14, v68, v68
        v_fmac_f32 v14, v69, v69
        v_fmac_f32 v14, v70, v70
        v_fmac_f32 v14, v71, v71
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_both0
        v_mul_f32 v112, s43, v40
        v_mul_f32 v113, s43, v41
        v_mul_f32 v114, s43, v42
        v_mul_f32 v115, s43, v43
        v_mul_f32 v116, s43, v44
        v_mul_f32 v117, s43, v45
        v_mul_f32 v118, s43, v46
        v_mul_f32 v119, s43, v47
        v_fmac_f32 v112, s44, v48
        v_fmac_f32 v113, s44, v49
        v_fmac_f32 v114, s44, v50
        v_fmac_f32 v115, s44, v51
        v_fmac_f32 v116, s44, v52
        v_fmac_f32 v117, s44, v53
        v_fmac_f32 v118, s44, v54
        v_fmac_f32 v119, s44, v55
        v_fmac_f32 v112, s45, v56
        v_fmac_f32 v113, s45, v57
        v_fmac_f32 v114, s45, v58
        v_fmac_f32 v115, s45, v59
        v_fmac_f32 v116, s45, v60
        v_fmac_f32 v117, s45, v61
        v_fmac_f32 v118, s45, v62
        v_fmac_f32 v119, s45, v63
        v_fmac_f32 v15, v112, v112
        v_fmac_f32 v15, v113, v113
        v_fmac_f32 v15, v114, v114
        v_fmac_f32 v15, v115, v115
        v_fmac_f32 v15, v116, v116
        v_fmac_f32 v15, v117, v117
        v_fmac_f32 v15, v118, v118
        v_fmac_f32 v15, v119, v119
.Lnext_both0:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:0
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:512
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:1024
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:3072
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:3584
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:4096
        global_load_dwordx4 v[172:175], v2, s[6:7] offset:2048
        global_load_dwordx4 v[176:179], v2, s[6:7] offset:2064
        global_load_dwordx4 v[180:183], v2, s[8:9] offset:2048
        global_load_dwordx4 v[184:187], v2, s[8:9] offset:2064
        s_wait_loadcnt 7
        v_add_f32 v200, v200, v208
        v_add_f32 v201, v201, v209
        v_add_f32 v202, v202, v210
        v_add_f32 v203, v203, v211
        v_add_f32 v204, v204, v212
        v_add_f32 v205, v205, v213
        v_add_f32 v206, v206, v214
        v_add_f32 v207, v207, v215
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both1
        v_mov_b32 v40, v200
        v_mov_b32 v41, v201
        v_mov_b32 v42, v202
        v_mov_b32 v43, v203
        v_mov_b32 v44, v204
        v_mov_b32 v45, v205
        v_mov_b32 v46, v206
        v_mov_b32 v47, v207
        v_mov_b32 v48, v200
        v_mov_b32 v49, v201
        v_mov_b32 v50, v202
        v_mov_b32 v51, v203
        v_mov_b32 v52, v204
        v_mov_b32 v53, v205
        v_mov_b32 v54, v206
        v_mov_b32 v55, v207
        v_mov_b32 v56, v200
        v_mov_b32 v57, v201
        v_mov_b32 v58, v202
        v_mov_b32 v59, v203
        v_mov_b32 v60, v204
        v_mov_b32 v61, v205
        v_mov_b32 v62, v206
        v_mov_b32 v63, v207
        s_branch .Lmixed_both1
.Lmix_both1:
        v_lshlrev_b32 v16, 16, v188
        v_and_b32 v17, 0xffff0000, v188
        v_lshlrev_b32 v18, 16, v189
        v_and_b32 v19, 0xffff0000, v189
        v_lshlrev_b32 v20, 16, v190
        v_and_b32 v21, 0xffff0000, v190
        v_lshlrev_b32 v22, 16, v191
        v_and_b32 v23, 0xffff0000, v191
        v_lshlrev_b32 v24, 16, v192
        v_and_b32 v25, 0xffff0000, v192
        v_lshlrev_b32 v26, 16, v193
        v_and_b32 v27, 0xffff0000, v193
        v_lshlrev_b32 v28, 16, v194
        v_and_b32 v29, 0xffff0000, v194
        v_lshlrev_b32 v30, 16, v195
        v_and_b32 v31, 0xffff0000, v195
        v_lshlrev_b32 v32, 16, v196
        v_and_b32 v33, 0xffff0000, v196
        v_lshlrev_b32 v34, 16, v197
        v_and_b32 v35, 0xffff0000, v197
        v_lshlrev_b32 v36, 16, v198
        v_and_b32 v37, 0xffff0000, v198
        v_lshlrev_b32 v38, 16, v199
        v_and_b32 v39, 0xffff0000, v199
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v200
        v_fmac_f32 v41, s37, v201
        v_fmac_f32 v42, s37, v202
        v_fmac_f32 v43, s37, v203
        v_fmac_f32 v44, s37, v204
        v_fmac_f32 v45, s37, v205
        v_fmac_f32 v46, s37, v206
        v_fmac_f32 v47, s37, v207
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v200
        v_fmac_f32 v49, s38, v201
        v_fmac_f32 v50, s38, v202
        v_fmac_f32 v51, s38, v203
        v_fmac_f32 v52, s38, v204
        v_fmac_f32 v53, s38, v205
        v_fmac_f32 v54, s38, v206
        v_fmac_f32 v55, s38, v207
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v200
        v_fmac_f32 v57, s39, v201
        v_fmac_f32 v58, s39, v202
        v_fmac_f32 v59, s39, v203
        v_fmac_f32 v60, s39, v204
        v_fmac_f32 v61, s39, v205
        v_fmac_f32 v62, s39, v206
        v_fmac_f32 v63, s39, v207
.Lmixed_both1:
        v_mul_f32 v72, s40, v40
        v_mul_f32 v73, s40, v41
        v_mul_f32 v74, s40, v42
        v_mul_f32 v75, s40, v43
        v_mul_f32 v76, s40, v44
        v_mul_f32 v77, s40, v45
        v_mul_f32 v78, s40, v46
        v_mul_f32 v79, s40, v47
        v_fmac_f32 v72, s41, v48
        v_fmac_f32 v73, s41, v49
        v_fmac_f32 v74, s41, v50
        v_fmac_f32 v75, s41, v51
        v_fmac_f32 v76, s41, v52
        v_fmac_f32 v77, s41, v53
        v_fmac_f32 v78, s41, v54
        v_fmac_f32 v79, s41, v55
        v_fmac_f32 v72, s42, v56
        v_fmac_f32 v73, s42, v57
        v_fmac_f32 v74, s42, v58
        v_fmac_f32 v75, s42, v59
        v_fmac_f32 v76, s42, v60
        v_fmac_f32 v77, s42, v61
        v_fmac_f32 v78, s42, v62
        v_fmac_f32 v79, s42, v63
        v_fmac_f32 v14, v72, v72
        v_fmac_f32 v14, v73, v73
        v_fmac_f32 v14, v74, v74
        v_fmac_f32 v14, v75, v75
        v_fmac_f32 v14, v76, v76
        v_fmac_f32 v14, v77, v77
        v_fmac_f32 v14, v78, v78
        v_fmac_f32 v14, v79, v79
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_both1
        v_mul_f32 v120, s43, v40
        v_mul_f32 v121, s43, v41
        v_mul_f32 v122, s43, v42
        v_mul_f32 v123, s43, v43
        v_mul_f32 v124, s43, v44
        v_mul_f32 v125, s43, v45
        v_mul_f32 v126, s43, v46
        v_mul_f32 v127, s43, v47
        v_fmac_f32 v120, s44, v48
        v_fmac_f32 v121, s44, v49
        v_fmac_f32 v122, s44, v50
        v_fmac_f32 v123, s44, v51
        v_fmac_f32 v124, s44, v52
        v_fmac_f32 v125, s44, v53
        v_fmac_f32 v126, s44, v54
        v_fmac_f32 v127, s44, v55
        v_fmac_f32 v120, s45, v56
        v_fmac_f32 v121, s45, v57
        v_fmac_f32 v122, s45, v58
        v_fmac_f32 v123, s45, v59
        v_fmac_f32 v124, s45, v60
        v_fmac_f32 v125, s45, v61
        v_fmac_f32 v126, s45, v62
        v_fmac_f32 v127, s45, v63
        v_fmac_f32 v15, v120, v120
        v_fmac_f32 v15, v121, v121
        v_fmac_f32 v15, v122, v122
        v_fmac_f32 v15, v123, v123
        v_fmac_f32 v15, v124, v124
        v_fmac_f32 v15, v125, v125
        v_fmac_f32 v15, v126, v126
        v_fmac_f32 v15, v127, v127
.Lnext_both1:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:1536
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:2048
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:2560
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:4608
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:5120
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:5632
        global_load_dwordx4 v[200:203], v2, s[6:7] offset:3072
        global_load_dwordx4 v[204:207], v2, s[6:7] offset:3088
        global_load_dwordx4 v[208:211], v2, s[8:9] offset:3072
        global_load_dwordx4 v[212:215], v2, s[8:9] offset:3088
        s_wait_loadcnt 7
        v_add_f32 v172, v172, v180
        v_add_f32 v173, v173, v181
        v_add_f32 v174, v174, v182
        v_add_f32 v175, v175, v183
        v_add_f32 v176, v176, v184
        v_add_f32 v177, v177, v185
        v_add_f32 v178, v178, v186
        v_add_f32 v179, v179, v187
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both2
        v_mov_b32 v40, v172
        v_mov_b32 v41, v173
        v_mov_b32 v42, v174
        v_mov_b32 v43, v175
        v_mov_b32 v44, v176
        v_mov_b32 v45, v177
        v_mov_b32 v46, v178
        v_mov_b32 v47, v179
        v_mov_b32 v48, v172
        v_mov_b32 v49, v173
        v_mov_b32 v50, v174
        v_mov_b32 v51, v175
        v_mov_b32 v52, v176
        v_mov_b32 v53, v177
        v_mov_b32 v54, v178
        v_mov_b32 v55, v179
        v_mov_b32 v56, v172
        v_mov_b32 v57, v173
        v_mov_b32 v58, v174
        v_mov_b32 v59, v175
        v_mov_b32 v60, v176
        v_mov_b32 v61, v177
        v_mov_b32 v62, v178
        v_mov_b32 v63, v179
        s_branch .Lmixed_both2
.Lmix_both2:
        v_lshlrev_b32 v16, 16, v160
        v_and_b32 v17, 0xffff0000, v160
        v_lshlrev_b32 v18, 16, v161
        v_and_b32 v19, 0xffff0000, v161
        v_lshlrev_b32 v20, 16, v162
        v_and_b32 v21, 0xffff0000, v162
        v_lshlrev_b32 v22, 16, v163
        v_and_b32 v23, 0xffff0000, v163
        v_lshlrev_b32 v24, 16, v164
        v_and_b32 v25, 0xffff0000, v164
        v_lshlrev_b32 v26, 16, v165
        v_and_b32 v27, 0xffff0000, v165
        v_lshlrev_b32 v28, 16, v166
        v_and_b32 v29, 0xffff0000, v166
        v_lshlrev_b32 v30, 16, v167
        v_and_b32 v31, 0xffff0000, v167
        v_lshlrev_b32 v32, 16, v168
        v_and_b32 v33, 0xffff0000, v168
        v_lshlrev_b32 v34, 16, v169
        v_and_b32 v35, 0xffff0000, v169
        v_lshlrev_b32 v36, 16, v170
        v_and_b32 v37, 0xffff0000, v170
        v_lshlrev_b32 v38, 16, v171
        v_and_b32 v39, 0xffff0000, v171
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v172
        v_fmac_f32 v41, s37, v173
        v_fmac_f32 v42, s37, v174
        v_fmac_f32 v43, s37, v175
        v_fmac_f32 v44, s37, v176
        v_fmac_f32 v45, s37, v177
        v_fmac_f32 v46, s37, v178
        v_fmac_f32 v47, s37, v179
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v172
        v_fmac_f32 v49, s38, v173
        v_fmac_f32 v50, s38, v174
        v_fmac_f32 v51, s38, v175
        v_fmac_f32 v52, s38, v176
        v_fmac_f32 v53, s38, v177
        v_fmac_f32 v54, s38, v178
        v_fmac_f32 v55, s38, v179
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v172
        v_fmac_f32 v57, s39, v173
        v_fmac_f32 v58, s39, v174
        v_fmac_f32 v59, s39, v175
        v_fmac_f32 v60, s39, v176
        v_fmac_f32 v61, s39, v177
        v_fmac_f32 v62, s39, v178
        v_fmac_f32 v63, s39, v179
.Lmixed_both2:
        v_mul_f32 v80, s40, v40
        v_mul_f32 v81, s40, v41
        v_mul_f32 v82, s40, v42
        v_mul_f32 v83, s40, v43
        v_mul_f32 v84, s40, v44
        v_mul_f32 v85, s40, v45
        v_mul_f32 v86, s40, v46
        v_mul_f32 v87, s40, v47
        v_fmac_f32 v80, s41, v48
        v_fmac_f32 v81, s41, v49
        v_fmac_f32 v82, s41, v50
        v_fmac_f32 v83, s41, v51
        v_fmac_f32 v84, s41, v52
        v_fmac_f32 v85, s41, v53
        v_fmac_f32 v86, s41, v54
        v_fmac_f32 v87, s41, v55
        v_fmac_f32 v80, s42, v56
        v_fmac_f32 v81, s42, v57
        v_fmac_f32 v82, s42, v58
        v_fmac_f32 v83, s42, v59
        v_fmac_f32 v84, s42, v60
        v_fmac_f32 v85, s42, v61
        v_fmac_f32 v86, s42, v62
        v_fmac_f32 v87, s42, v63
        v_fmac_f32 v14, v80, v80
        v_fmac_f32 v14, v81, v81
        v_fmac_f32 v14, v82, v82
        v_fmac_f32 v14, v83, v83
        v_fmac_f32 v14, v84, v84
        v_fmac_f32 v14, v85, v85
        v_fmac_f32 v14, v86, v86
        v_fmac_f32 v14, v87, v87
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_both2
        v_mul_f32 v128, s43, v40
        v_mul_f32 v129, s43, v41
        v_mul_f32 v130, s43, v42
        v_mul_f32 v131, s43, v43
        v_mul_f32 v132, s43, v44
        v_mul_f32 v133, s43, v45
        v_mul_f32 v134, s43, v46
        v_mul_f32 v135, s43, v47
        v_fmac_f32 v128, s44, v48
        v_fmac_f32 v129, s44, v49
        v_fmac_f32 v130, s44, v50
        v_fmac_f32 v131, s44, v51
        v_fmac_f32 v132, s44, v52
        v_fmac_f32 v133, s44, v53
        v_fmac_f32 v134, s44, v54
        v_fmac_f32 v135, s44, v55
        v_fmac_f32 v128, s45, v56
        v_fmac_f32 v129, s45, v57
        v_fmac_f32 v130, s45, v58
        v_fmac_f32 v131, s45, v59
        v_fmac_f32 v132, s45, v60
        v_fmac_f32 v133, s45, v61
        v_fmac_f32 v134, s45, v62
        v_fmac_f32 v135, s45, v63
        v_fmac_f32 v15, v128, v128
        v_fmac_f32 v15, v129, v129
        v_fmac_f32 v15, v130, v130
        v_fmac_f32 v15, v131, v131
        v_fmac_f32 v15, v132, v132
        v_fmac_f32 v15, v133, v133
        v_fmac_f32 v15, v134, v134
        v_fmac_f32 v15, v135, v135
.Lnext_both2:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:3072
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:3584
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:4096
        global_load_dwordx4 v[160:163], v1, s[4:5] offset:6144
        global_load_dwordx4 v[164:167], v1, s[4:5] offset:6656
        global_load_dwordx4 v[168:171], v1, s[4:5] offset:7168
        global_load_dwordx4 v[172:175], v2, s[6:7] offset:4096
        global_load_dwordx4 v[176:179], v2, s[6:7] offset:4112
        global_load_dwordx4 v[180:183], v2, s[8:9] offset:4096
        global_load_dwordx4 v[184:187], v2, s[8:9] offset:4112
        s_wait_loadcnt 7
        v_add_f32 v200, v200, v208
        v_add_f32 v201, v201, v209
        v_add_f32 v202, v202, v210
        v_add_f32 v203, v203, v211
        v_add_f32 v204, v204, v212
        v_add_f32 v205, v205, v213
        v_add_f32 v206, v206, v214
        v_add_f32 v207, v207, v215
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both3
        v_mov_b32 v40, v200
        v_mov_b32 v41, v201
        v_mov_b32 v42, v202
        v_mov_b32 v43, v203
        v_mov_b32 v44, v204
        v_mov_b32 v45, v205
        v_mov_b32 v46, v206
        v_mov_b32 v47, v207
        v_mov_b32 v48, v200
        v_mov_b32 v49, v201
        v_mov_b32 v50, v202
        v_mov_b32 v51, v203
        v_mov_b32 v52, v204
        v_mov_b32 v53, v205
        v_mov_b32 v54, v206
        v_mov_b32 v55, v207
        v_mov_b32 v56, v200
        v_mov_b32 v57, v201
        v_mov_b32 v58, v202
        v_mov_b32 v59, v203
        v_mov_b32 v60, v204
        v_mov_b32 v61, v205
        v_mov_b32 v62, v206
        v_mov_b32 v63, v207
        s_branch .Lmixed_both3
.Lmix_both3:
        v_lshlrev_b32 v16, 16, v188
        v_and_b32 v17, 0xffff0000, v188
        v_lshlrev_b32 v18, 16, v189
        v_and_b32 v19, 0xffff0000, v189
        v_lshlrev_b32 v20, 16, v190
        v_and_b32 v21, 0xffff0000, v190
        v_lshlrev_b32 v22, 16, v191
        v_and_b32 v23, 0xffff0000, v191
        v_lshlrev_b32 v24, 16, v192
        v_and_b32 v25, 0xffff0000, v192
        v_lshlrev_b32 v26, 16, v193
        v_and_b32 v27, 0xffff0000, v193
        v_lshlrev_b32 v28, 16, v194
        v_and_b32 v29, 0xffff0000, v194
        v_lshlrev_b32 v30, 16, v195
        v_and_b32 v31, 0xffff0000, v195
        v_lshlrev_b32 v32, 16, v196
        v_and_b32 v33, 0xffff0000, v196
        v_lshlrev_b32 v34, 16, v197
        v_and_b32 v35, 0xffff0000, v197
        v_lshlrev_b32 v36, 16, v198
        v_and_b32 v37, 0xffff0000, v198
        v_lshlrev_b32 v38, 16, v199
        v_and_b32 v39, 0xffff0000, v199
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v200
        v_fmac_f32 v41, s37, v201
        v_fmac_f32 v42, s37, v202
        v_fmac_f32 v43, s37, v203
        v_fmac_f32 v44, s37, v204
        v_fmac_f32 v45, s37, v205
        v_fmac_f32 v46, s37, v206
        v_fmac_f32 v47, s37, v207
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v200
        v_fmac_f32 v49, s38, v201
        v_fmac_f32 v50, s38, v202
        v_fmac_f32 v51, s38, v203
        v_fmac_f32 v52, s38, v204
        v_fmac_f32 v53, s38, v205
        v_fmac_f32 v54, s38, v206
        v_fmac_f32 v55, s38, v207
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v200
        v_fmac_f32 v57, s39, v201
        v_fmac_f32 v58, s39, v202
        v_fmac_f32 v59, s39, v203
        v_fmac_f32 v60, s39, v204
        v_fmac_f32 v61, s39, v205
        v_fmac_f32 v62, s39, v206
        v_fmac_f32 v63, s39, v207
.Lmixed_both3:
        v_mul_f32 v88, s40, v40
        v_mul_f32 v89, s40, v41
        v_mul_f32 v90, s40, v42
        v_mul_f32 v91, s40, v43
        v_mul_f32 v92, s40, v44
        v_mul_f32 v93, s40, v45
        v_mul_f32 v94, s40, v46
        v_mul_f32 v95, s40, v47
        v_fmac_f32 v88, s41, v48
        v_fmac_f32 v89, s41, v49
        v_fmac_f32 v90, s41, v50
        v_fmac_f32 v91, s41, v51
        v_fmac_f32 v92, s41, v52
        v_fmac_f32 v93, s41, v53
        v_fmac_f32 v94, s41, v54
        v_fmac_f32 v95, s41, v55
        v_fmac_f32 v88, s42, v56
        v_fmac_f32 v89, s42, v57
        v_fmac_f32 v90, s42, v58
        v_fmac_f32 v91, s42, v59
        v_fmac_f32 v92, s42, v60
        v_fmac_f32 v93, s42, v61
        v_fmac_f32 v94, s42, v62
        v_fmac_f32 v95, s42, v63
        v_fmac_f32 v14, v88, v88
        v_fmac_f32 v14, v89, v89
        v_fmac_f32 v14, v90, v90
        v_fmac_f32 v14, v91, v91
        v_fmac_f32 v14, v92, v92
        v_fmac_f32 v14, v93, v93
        v_fmac_f32 v14, v94, v94
        v_fmac_f32 v14, v95, v95
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_both3
        v_mul_f32 v136, s43, v40
        v_mul_f32 v137, s43, v41
        v_mul_f32 v138, s43, v42
        v_mul_f32 v139, s43, v43
        v_mul_f32 v140, s43, v44
        v_mul_f32 v141, s43, v45
        v_mul_f32 v142, s43, v46
        v_mul_f32 v143, s43, v47
        v_fmac_f32 v136, s44, v48
        v_fmac_f32 v137, s44, v49
        v_fmac_f32 v138, s44, v50
        v_fmac_f32 v139, s44, v51
        v_fmac_f32 v140, s44, v52
        v_fmac_f32 v141, s44, v53
        v_fmac_f32 v142, s44, v54
        v_fmac_f32 v143, s44, v55
        v_fmac_f32 v136, s45, v56
        v_fmac_f32 v137, s45, v57
        v_fmac_f32 v138, s45, v58
        v_fmac_f32 v139, s45, v59
        v_fmac_f32 v140, s45, v60
        v_fmac_f32 v141, s45, v61
        v_fmac_f32 v142, s45, v62
        v_fmac_f32 v143, s45, v63
        v_fmac_f32 v15, v136, v136
        v_fmac_f32 v15, v137, v137
        v_fmac_f32 v15, v138, v138
        v_fmac_f32 v15, v139, v139
        v_fmac_f32 v15, v140, v140
        v_fmac_f32 v15, v141, v141
        v_fmac_f32 v15, v142, v142
        v_fmac_f32 v15, v143, v143
.Lnext_both3:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:4608
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:5120
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:5632
        global_load_dwordx4 v[188:191], v1, s[4:5] offset:7680
        global_load_dwordx4 v[192:195], v1, s[4:5] offset:8192
        global_load_dwordx4 v[196:199], v1, s[4:5] offset:8704
        global_load_dwordx4 v[200:203], v2, s[6:7] offset:5120
        global_load_dwordx4 v[204:207], v2, s[6:7] offset:5136
        global_load_dwordx4 v[208:211], v2, s[8:9] offset:5120
        global_load_dwordx4 v[212:215], v2, s[8:9] offset:5136
        s_wait_loadcnt 7
        v_add_f32 v172, v172, v180
        v_add_f32 v173, v173, v181
        v_add_f32 v174, v174, v182
        v_add_f32 v175, v175, v183
        v_add_f32 v176, v176, v184
        v_add_f32 v177, v177, v185
        v_add_f32 v178, v178, v186
        v_add_f32 v179, v179, v187
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both4
        v_mov_b32 v40, v172
        v_mov_b32 v41, v173
        v_mov_b32 v42, v174
        v_mov_b32 v43, v175
        v_mov_b32 v44, v176
        v_mov_b32 v45, v177
        v_mov_b32 v46, v178
        v_mov_b32 v47, v179
        v_mov_b32 v48, v172
        v_mov_b32 v49, v173
        v_mov_b32 v50, v174
        v_mov_b32 v51, v175
        v_mov_b32 v52, v176
        v_mov_b32 v53, v177
        v_mov_b32 v54, v178
        v_mov_b32 v55, v179
        v_mov_b32 v56, v172
        v_mov_b32 v57, v173
        v_mov_b32 v58, v174
        v_mov_b32 v59, v175
        v_mov_b32 v60, v176
        v_mov_b32 v61, v177
        v_mov_b32 v62, v178
        v_mov_b32 v63, v179
        s_branch .Lmixed_both4
.Lmix_both4:
        v_lshlrev_b32 v16, 16, v160
        v_and_b32 v17, 0xffff0000, v160
        v_lshlrev_b32 v18, 16, v161
        v_and_b32 v19, 0xffff0000, v161
        v_lshlrev_b32 v20, 16, v162
        v_and_b32 v21, 0xffff0000, v162
        v_lshlrev_b32 v22, 16, v163
        v_and_b32 v23, 0xffff0000, v163
        v_lshlrev_b32 v24, 16, v164
        v_and_b32 v25, 0xffff0000, v164
        v_lshlrev_b32 v26, 16, v165
        v_and_b32 v27, 0xffff0000, v165
        v_lshlrev_b32 v28, 16, v166
        v_and_b32 v29, 0xffff0000, v166
        v_lshlrev_b32 v30, 16, v167
        v_and_b32 v31, 0xffff0000, v167
        v_lshlrev_b32 v32, 16, v168
        v_and_b32 v33, 0xffff0000, v168
        v_lshlrev_b32 v34, 16, v169
        v_and_b32 v35, 0xffff0000, v169
        v_lshlrev_b32 v36, 16, v170
        v_and_b32 v37, 0xffff0000, v170
        v_lshlrev_b32 v38, 16, v171
        v_and_b32 v39, 0xffff0000, v171
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v172
        v_fmac_f32 v41, s37, v173
        v_fmac_f32 v42, s37, v174
        v_fmac_f32 v43, s37, v175
        v_fmac_f32 v44, s37, v176
        v_fmac_f32 v45, s37, v177
        v_fmac_f32 v46, s37, v178
        v_fmac_f32 v47, s37, v179
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v172
        v_fmac_f32 v49, s38, v173
        v_fmac_f32 v50, s38, v174
        v_fmac_f32 v51, s38, v175
        v_fmac_f32 v52, s38, v176
        v_fmac_f32 v53, s38, v177
        v_fmac_f32 v54, s38, v178
        v_fmac_f32 v55, s38, v179
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v172
        v_fmac_f32 v57, s39, v173
        v_fmac_f32 v58, s39, v174
        v_fmac_f32 v59, s39, v175
        v_fmac_f32 v60, s39, v176
        v_fmac_f32 v61, s39, v177
        v_fmac_f32 v62, s39, v178
        v_fmac_f32 v63, s39, v179
.Lmixed_both4:
        v_mul_f32 v96, s40, v40
        v_mul_f32 v97, s40, v41
        v_mul_f32 v98, s40, v42
        v_mul_f32 v99, s40, v43
        v_mul_f32 v100, s40, v44
        v_mul_f32 v101, s40, v45
        v_mul_f32 v102, s40, v46
        v_mul_f32 v103, s40, v47
        v_fmac_f32 v96, s41, v48
        v_fmac_f32 v97, s41, v49
        v_fmac_f32 v98, s41, v50
        v_fmac_f32 v99, s41, v51
        v_fmac_f32 v100, s41, v52
        v_fmac_f32 v101, s41, v53
        v_fmac_f32 v102, s41, v54
        v_fmac_f32 v103, s41, v55
        v_fmac_f32 v96, s42, v56
        v_fmac_f32 v97, s42, v57
        v_fmac_f32 v98, s42, v58
        v_fmac_f32 v99, s42, v59
        v_fmac_f32 v100, s42, v60
        v_fmac_f32 v101, s42, v61
        v_fmac_f32 v102, s42, v62
        v_fmac_f32 v103, s42, v63
        v_fmac_f32 v14, v96, v96
        v_fmac_f32 v14, v97, v97
        v_fmac_f32 v14, v98, v98
        v_fmac_f32 v14, v99, v99
        v_fmac_f32 v14, v100, v100
        v_fmac_f32 v14, v101, v101
        v_fmac_f32 v14, v102, v102
        v_fmac_f32 v14, v103, v103
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_both4
        v_mul_f32 v144, s43, v40
        v_mul_f32 v145, s43, v41
        v_mul_f32 v146, s43, v42
        v_mul_f32 v147, s43, v43
        v_mul_f32 v148, s43, v44
        v_mul_f32 v149, s43, v45
        v_mul_f32 v150, s43, v46
        v_mul_f32 v151, s43, v47
        v_fmac_f32 v144, s44, v48
        v_fmac_f32 v145, s44, v49
        v_fmac_f32 v146, s44, v50
        v_fmac_f32 v147, s44, v51
        v_fmac_f32 v148, s44, v52
        v_fmac_f32 v149, s44, v53
        v_fmac_f32 v150, s44, v54
        v_fmac_f32 v151, s44, v55
        v_fmac_f32 v144, s45, v56
        v_fmac_f32 v145, s45, v57
        v_fmac_f32 v146, s45, v58
        v_fmac_f32 v147, s45, v59
        v_fmac_f32 v148, s45, v60
        v_fmac_f32 v149, s45, v61
        v_fmac_f32 v150, s45, v62
        v_fmac_f32 v151, s45, v63
        v_fmac_f32 v15, v144, v144
        v_fmac_f32 v15, v145, v145
        v_fmac_f32 v15, v146, v146
        v_fmac_f32 v15, v147, v147
        v_fmac_f32 v15, v148, v148
        v_fmac_f32 v15, v149, v149
        v_fmac_f32 v15, v150, v150
        v_fmac_f32 v15, v151, v151
.Lnext_both4:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:6144
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:6656
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:7168
        s_wait_loadcnt 0
        v_add_f32 v200, v200, v208
        v_add_f32 v201, v201, v209
        v_add_f32 v202, v202, v210
        v_add_f32 v203, v203, v211
        v_add_f32 v204, v204, v212
        v_add_f32 v205, v205, v213
        v_add_f32 v206, v206, v214
        v_add_f32 v207, v207, v215
        s_cmp_eq_u32 s23, 0
        s_cbranch_scc1 .Lmix_both5
        v_mov_b32 v40, v200
        v_mov_b32 v41, v201
        v_mov_b32 v42, v202
        v_mov_b32 v43, v203
        v_mov_b32 v44, v204
        v_mov_b32 v45, v205
        v_mov_b32 v46, v206
        v_mov_b32 v47, v207
        v_mov_b32 v48, v200
        v_mov_b32 v49, v201
        v_mov_b32 v50, v202
        v_mov_b32 v51, v203
        v_mov_b32 v52, v204
        v_mov_b32 v53, v205
        v_mov_b32 v54, v206
        v_mov_b32 v55, v207
        v_mov_b32 v56, v200
        v_mov_b32 v57, v201
        v_mov_b32 v58, v202
        v_mov_b32 v59, v203
        v_mov_b32 v60, v204
        v_mov_b32 v61, v205
        v_mov_b32 v62, v206
        v_mov_b32 v63, v207
        s_branch .Lmixed_both5
.Lmix_both5:
        v_lshlrev_b32 v16, 16, v188
        v_and_b32 v17, 0xffff0000, v188
        v_lshlrev_b32 v18, 16, v189
        v_and_b32 v19, 0xffff0000, v189
        v_lshlrev_b32 v20, 16, v190
        v_and_b32 v21, 0xffff0000, v190
        v_lshlrev_b32 v22, 16, v191
        v_and_b32 v23, 0xffff0000, v191
        v_lshlrev_b32 v24, 16, v192
        v_and_b32 v25, 0xffff0000, v192
        v_lshlrev_b32 v26, 16, v193
        v_and_b32 v27, 0xffff0000, v193
        v_lshlrev_b32 v28, 16, v194
        v_and_b32 v29, 0xffff0000, v194
        v_lshlrev_b32 v30, 16, v195
        v_and_b32 v31, 0xffff0000, v195
        v_lshlrev_b32 v32, 16, v196
        v_and_b32 v33, 0xffff0000, v196
        v_lshlrev_b32 v34, 16, v197
        v_and_b32 v35, 0xffff0000, v197
        v_lshlrev_b32 v36, 16, v198
        v_and_b32 v37, 0xffff0000, v198
        v_lshlrev_b32 v38, 16, v199
        v_and_b32 v39, 0xffff0000, v199
        v_mul_f32 v40, s28, v16
        v_mul_f32 v41, s28, v17
        v_mul_f32 v42, s28, v18
        v_mul_f32 v43, s28, v19
        v_mul_f32 v44, s28, v20
        v_mul_f32 v45, s28, v21
        v_mul_f32 v46, s28, v22
        v_mul_f32 v47, s28, v23
        v_fmac_f32 v40, s29, v24
        v_fmac_f32 v41, s29, v25
        v_fmac_f32 v42, s29, v26
        v_fmac_f32 v43, s29, v27
        v_fmac_f32 v44, s29, v28
        v_fmac_f32 v45, s29, v29
        v_fmac_f32 v46, s29, v30
        v_fmac_f32 v47, s29, v31
        v_fmac_f32 v40, s30, v32
        v_fmac_f32 v41, s30, v33
        v_fmac_f32 v42, s30, v34
        v_fmac_f32 v43, s30, v35
        v_fmac_f32 v44, s30, v36
        v_fmac_f32 v45, s30, v37
        v_fmac_f32 v46, s30, v38
        v_fmac_f32 v47, s30, v39
        v_fmac_f32 v40, s37, v200
        v_fmac_f32 v41, s37, v201
        v_fmac_f32 v42, s37, v202
        v_fmac_f32 v43, s37, v203
        v_fmac_f32 v44, s37, v204
        v_fmac_f32 v45, s37, v205
        v_fmac_f32 v46, s37, v206
        v_fmac_f32 v47, s37, v207
        v_mul_f32 v48, s31, v16
        v_mul_f32 v49, s31, v17
        v_mul_f32 v50, s31, v18
        v_mul_f32 v51, s31, v19
        v_mul_f32 v52, s31, v20
        v_mul_f32 v53, s31, v21
        v_mul_f32 v54, s31, v22
        v_mul_f32 v55, s31, v23
        v_fmac_f32 v48, s32, v24
        v_fmac_f32 v49, s32, v25
        v_fmac_f32 v50, s32, v26
        v_fmac_f32 v51, s32, v27
        v_fmac_f32 v52, s32, v28
        v_fmac_f32 v53, s32, v29
        v_fmac_f32 v54, s32, v30
        v_fmac_f32 v55, s32, v31
        v_fmac_f32 v48, s33, v32
        v_fmac_f32 v49, s33, v33
        v_fmac_f32 v50, s33, v34
        v_fmac_f32 v51, s33, v35
        v_fmac_f32 v52, s33, v36
        v_fmac_f32 v53, s33, v37
        v_fmac_f32 v54, s33, v38
        v_fmac_f32 v55, s33, v39
        v_fmac_f32 v48, s38, v200
        v_fmac_f32 v49, s38, v201
        v_fmac_f32 v50, s38, v202
        v_fmac_f32 v51, s38, v203
        v_fmac_f32 v52, s38, v204
        v_fmac_f32 v53, s38, v205
        v_fmac_f32 v54, s38, v206
        v_fmac_f32 v55, s38, v207
        v_mul_f32 v56, s34, v16
        v_mul_f32 v57, s34, v17
        v_mul_f32 v58, s34, v18
        v_mul_f32 v59, s34, v19
        v_mul_f32 v60, s34, v20
        v_mul_f32 v61, s34, v21
        v_mul_f32 v62, s34, v22
        v_mul_f32 v63, s34, v23
        v_fmac_f32 v56, s35, v24
        v_fmac_f32 v57, s35, v25
        v_fmac_f32 v58, s35, v26
        v_fmac_f32 v59, s35, v27
        v_fmac_f32 v60, s35, v28
        v_fmac_f32 v61, s35, v29
        v_fmac_f32 v62, s35, v30
        v_fmac_f32 v63, s35, v31
        v_fmac_f32 v56, s36, v32
        v_fmac_f32 v57, s36, v33
        v_fmac_f32 v58, s36, v34
        v_fmac_f32 v59, s36, v35
        v_fmac_f32 v60, s36, v36
        v_fmac_f32 v61, s36, v37
        v_fmac_f32 v62, s36, v38
        v_fmac_f32 v63, s36, v39
        v_fmac_f32 v56, s39, v200
        v_fmac_f32 v57, s39, v201
        v_fmac_f32 v58, s39, v202
        v_fmac_f32 v59, s39, v203
        v_fmac_f32 v60, s39, v204
        v_fmac_f32 v61, s39, v205
        v_fmac_f32 v62, s39, v206
        v_fmac_f32 v63, s39, v207
.Lmixed_both5:
        v_mul_f32 v104, s40, v40
        v_mul_f32 v105, s40, v41
        v_mul_f32 v106, s40, v42
        v_mul_f32 v107, s40, v43
        v_mul_f32 v108, s40, v44
        v_mul_f32 v109, s40, v45
        v_mul_f32 v110, s40, v46
        v_mul_f32 v111, s40, v47
        v_fmac_f32 v104, s41, v48
        v_fmac_f32 v105, s41, v49
        v_fmac_f32 v106, s41, v50
        v_fmac_f32 v107, s41, v51
        v_fmac_f32 v108, s41, v52
        v_fmac_f32 v109, s41, v53
        v_fmac_f32 v110, s41, v54
        v_fmac_f32 v111, s41, v55
        v_fmac_f32 v104, s42, v56
        v_fmac_f32 v105, s42, v57
        v_fmac_f32 v106, s42, v58
        v_fmac_f32 v107, s42, v59
        v_fmac_f32 v108, s42, v60
        v_fmac_f32 v109, s42, v61
        v_fmac_f32 v110, s42, v62
        v_fmac_f32 v111, s42, v63
        v_fmac_f32 v14, v104, v104
        v_fmac_f32 v14, v105, v105
        v_fmac_f32 v14, v106, v106
        v_fmac_f32 v14, v107, v107
        v_fmac_f32 v14, v108, v108
        v_fmac_f32 v14, v109, v109
        v_fmac_f32 v14, v110, v110
        v_fmac_f32 v14, v111, v111
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Lnext_both5
        v_mul_f32 v152, s43, v40
        v_mul_f32 v153, s43, v41
        v_mul_f32 v154, s43, v42
        v_mul_f32 v155, s43, v43
        v_mul_f32 v156, s43, v44
        v_mul_f32 v157, s43, v45
        v_mul_f32 v158, s43, v46
        v_mul_f32 v159, s43, v47
        v_fmac_f32 v152, s44, v48
        v_fmac_f32 v153, s44, v49
        v_fmac_f32 v154, s44, v50
        v_fmac_f32 v155, s44, v51
        v_fmac_f32 v156, s44, v52
        v_fmac_f32 v157, s44, v53
        v_fmac_f32 v158, s44, v54
        v_fmac_f32 v159, s44, v55
        v_fmac_f32 v152, s45, v56
        v_fmac_f32 v153, s45, v57
        v_fmac_f32 v154, s45, v58
        v_fmac_f32 v155, s45, v59
        v_fmac_f32 v156, s45, v60
        v_fmac_f32 v157, s45, v61
        v_fmac_f32 v158, s45, v62
        v_fmac_f32 v159, s45, v63
        v_fmac_f32 v15, v152, v152
        v_fmac_f32 v15, v153, v153
        v_fmac_f32 v15, v154, v154
        v_fmac_f32 v15, v155, v155
        v_fmac_f32 v15, v156, v156
        v_fmac_f32 v15, v157, v157
        v_fmac_f32 v15, v158, v158
        v_fmac_f32 v15, v159, v159
.Lnext_both5:
        v_bfe_u32 v16, v40, 16, 1
        v_bfe_u32 v17, v41, 16, 1
        v_bfe_u32 v18, v42, 16, 1
        v_bfe_u32 v19, v43, 16, 1
        v_bfe_u32 v20, v44, 16, 1
        v_bfe_u32 v21, v45, 16, 1
        v_bfe_u32 v22, v46, 16, 1
        v_bfe_u32 v23, v47, 16, 1
        v_add3_u32 v40, v40, v16, 0x7fff
        v_add3_u32 v41, v41, v17, 0x7fff
        v_add3_u32 v42, v42, v18, 0x7fff
        v_add3_u32 v43, v43, v19, 0x7fff
        v_add3_u32 v44, v44, v20, 0x7fff
        v_add3_u32 v45, v45, v21, 0x7fff
        v_add3_u32 v46, v46, v22, 0x7fff
        v_add3_u32 v47, v47, v23, 0x7fff
        v_perm_b32 v16, v41, v40, s78
        v_perm_b32 v17, v43, v42, s78
        v_perm_b32 v18, v45, v44, s78
        v_perm_b32 v19, v47, v46, s78
        global_store_dwordx4 v1, v[16:19], s[4:5] offset:7680
        v_bfe_u32 v24, v48, 16, 1
        v_bfe_u32 v25, v49, 16, 1
        v_bfe_u32 v26, v50, 16, 1
        v_bfe_u32 v27, v51, 16, 1
        v_bfe_u32 v28, v52, 16, 1
        v_bfe_u32 v29, v53, 16, 1
        v_bfe_u32 v30, v54, 16, 1
        v_bfe_u32 v31, v55, 16, 1
        v_add3_u32 v48, v48, v24, 0x7fff
        v_add3_u32 v49, v49, v25, 0x7fff
        v_add3_u32 v50, v50, v26, 0x7fff
        v_add3_u32 v51, v51, v27, 0x7fff
        v_add3_u32 v52, v52, v28, 0x7fff
        v_add3_u32 v53, v53, v29, 0x7fff
        v_add3_u32 v54, v54, v30, 0x7fff
        v_add3_u32 v55, v55, v31, 0x7fff
        v_perm_b32 v24, v49, v48, s78
        v_perm_b32 v25, v51, v50, s78
        v_perm_b32 v26, v53, v52, s78
        v_perm_b32 v27, v55, v54, s78
        global_store_dwordx4 v1, v[24:27], s[4:5] offset:8192
        v_bfe_u32 v32, v56, 16, 1
        v_bfe_u32 v33, v57, 16, 1
        v_bfe_u32 v34, v58, 16, 1
        v_bfe_u32 v35, v59, 16, 1
        v_bfe_u32 v36, v60, 16, 1
        v_bfe_u32 v37, v61, 16, 1
        v_bfe_u32 v38, v62, 16, 1
        v_bfe_u32 v39, v63, 16, 1
        v_add3_u32 v56, v56, v32, 0x7fff
        v_add3_u32 v57, v57, v33, 0x7fff
        v_add3_u32 v58, v58, v34, 0x7fff
        v_add3_u32 v59, v59, v35, 0x7fff
        v_add3_u32 v60, v60, v36, 0x7fff
        v_add3_u32 v61, v61, v37, 0x7fff
        v_add3_u32 v62, v62, v38, 0x7fff
        v_add3_u32 v63, v63, v39, 0x7fff
        v_perm_b32 v32, v57, v56, s78
        v_perm_b32 v33, v59, v58, s78
        v_perm_b32 v34, v61, v60, s78
        v_perm_b32 v35, v63, v62, s78
        global_store_dwordx4 v1, v[32:35], s[4:5] offset:8704
.Lread:
        v_mov_b32_dpp v5, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_mov_b32_dpp v5, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_mov_b32_dpp v5, v14 row_ror:8 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_mov_b32_dpp v5, v14 row_ror:4 row_mask:0xf bank_mask:0xf
        v_add_f32 v14, v14, v5
        v_permlanex16_b32 v5, v14, s76, s77
        v_add_f32 v14, v14, v5
        v_mov_b32_dpp v5, v15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v5
        v_mov_b32_dpp v5, v15 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v5
        v_mov_b32_dpp v5, v15 row_ror:8 row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v5
        v_mov_b32_dpp v5, v15 row_ror:4 row_mask:0xf bank_mask:0xf
        v_add_f32 v15, v15, v5
        v_permlanex16_b32 v5, v15, s76, s77
        v_add_f32 v15, v15, v5
        // the energy of the other half, and a one in the row's fault word where one is no number
        s_lshl_b32 s51, s46, 3
        s_wait_alu 0xfffe
        s_xor_b32 s52, s51, 8
        v_mov_b32 v5, s51
        v_mov_b32 v6, s52
        ds_store_b64 v5, v[14:15]
        s_wait_dscnt 0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[8:9], v6
        s_wait_dscnt 0
        v_add_f32 v14, v14, v8
        v_add_f32 v15, v15, v9
        s_mov_b32 s54, exec_lo
        v_cmp_class_f32 s51, v14, 0x207
        v_cmp_class_f32 s52, v15, 0x207
        s_or_b32 s51, s51, s52
        s_wait_alu 0xfffe
        s_and_b32 exec_lo, s51, 1
        v_mov_b32 v7, 1
        s_lshl_b32 s52, s47, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s52
        global_store_dword v6, v7, s[20:21]
        s_mov_b32 exec_lo, s54
        v_mov_b32 v6, 0x45400000
        v_div_scale_f32 v8, null, v6, v6, v14
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v14, v6, v14
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v7, v8, v6, v14
        v_add_f32 v7, 0x3727c5ac, v7
        v_sqrt_f32 v8, v7
        v_add_nc_u32 v9, -1, v8
        v_add_nc_u32 v10, 1, v8
        v_fma_f32 v11, -v9, v8, v7
        v_cmp_ge_f32 vcc_lo, 0, v11
        v_fma_f32 v11, -v10, v8, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v10, vcc_lo
        v_mov_b32 v7, 1.0
        v_div_scale_f32 v9, null, v8, v8, v7
        v_rcp_f32 v10, v9
        v_xor_b32 v9, 0x80000000, v9
        v_fma_f32 v11, v9, v10, 1.0
        v_fmac_f32 v10, v11, v10
        v_div_scale_f32 v11, vcc_lo, v7, v8, v7
        v_mul_f32 v12, v11, v10
        v_fma_f32 v13, v9, v12, v11
        v_fmac_f32 v12, v13, v10
        v_fmac_f32 v11, v9, v12
        s_wait_alu 0xfffd
        v_div_fmas_f32 v9, v11, v10, v12
        v_div_fixup_f32 v5, v9, v8, v7
        global_load_dwordx4 v[160:163], v2, s[16:17] offset:0
        global_load_dwordx4 v[164:167], v2, s[16:17] offset:16
        global_load_dwordx4 v[168:171], v2, s[16:17] offset:1024
        global_load_dwordx4 v[172:175], v2, s[16:17] offset:1040
        global_load_dwordx4 v[176:179], v2, s[16:17] offset:2048
        global_load_dwordx4 v[180:183], v2, s[16:17] offset:2064
        global_load_dwordx4 v[184:187], v2, s[16:17] offset:3072
        global_load_dwordx4 v[188:191], v2, s[16:17] offset:3088
        global_load_dwordx4 v[192:195], v2, s[16:17] offset:4096
        global_load_dwordx4 v[196:199], v2, s[16:17] offset:4112
        global_load_dwordx4 v[200:203], v2, s[16:17] offset:5120
        global_load_dwordx4 v[204:207], v2, s[16:17] offset:5136
        s_wait_loadcnt 11
        v_mul_f32 v64, v64, v5
        v_mul_f32 v65, v65, v5
        v_mul_f32 v66, v66, v5
        v_mul_f32 v67, v67, v5
        v_mul_f32 v64, v64, v160
        v_mul_f32 v65, v65, v161
        v_mul_f32 v66, v66, v162
        v_mul_f32 v67, v67, v163
        s_wait_loadcnt 10
        v_mul_f32 v68, v68, v5
        v_mul_f32 v69, v69, v5
        v_mul_f32 v70, v70, v5
        v_mul_f32 v71, v71, v5
        v_mul_f32 v68, v68, v164
        v_mul_f32 v69, v69, v165
        v_mul_f32 v70, v70, v166
        v_mul_f32 v71, v71, v167
        s_wait_loadcnt 9
        v_mul_f32 v72, v72, v5
        v_mul_f32 v73, v73, v5
        v_mul_f32 v74, v74, v5
        v_mul_f32 v75, v75, v5
        v_mul_f32 v72, v72, v168
        v_mul_f32 v73, v73, v169
        v_mul_f32 v74, v74, v170
        v_mul_f32 v75, v75, v171
        s_wait_loadcnt 8
        v_mul_f32 v76, v76, v5
        v_mul_f32 v77, v77, v5
        v_mul_f32 v78, v78, v5
        v_mul_f32 v79, v79, v5
        v_mul_f32 v76, v76, v172
        v_mul_f32 v77, v77, v173
        v_mul_f32 v78, v78, v174
        v_mul_f32 v79, v79, v175
        s_wait_loadcnt 7
        v_mul_f32 v80, v80, v5
        v_mul_f32 v81, v81, v5
        v_mul_f32 v82, v82, v5
        v_mul_f32 v83, v83, v5
        v_mul_f32 v80, v80, v176
        v_mul_f32 v81, v81, v177
        v_mul_f32 v82, v82, v178
        v_mul_f32 v83, v83, v179
        s_wait_loadcnt 6
        v_mul_f32 v84, v84, v5
        v_mul_f32 v85, v85, v5
        v_mul_f32 v86, v86, v5
        v_mul_f32 v87, v87, v5
        v_mul_f32 v84, v84, v180
        v_mul_f32 v85, v85, v181
        v_mul_f32 v86, v86, v182
        v_mul_f32 v87, v87, v183
        s_wait_loadcnt 5
        v_mul_f32 v88, v88, v5
        v_mul_f32 v89, v89, v5
        v_mul_f32 v90, v90, v5
        v_mul_f32 v91, v91, v5
        v_mul_f32 v88, v88, v184
        v_mul_f32 v89, v89, v185
        v_mul_f32 v90, v90, v186
        v_mul_f32 v91, v91, v187
        s_wait_loadcnt 4
        v_mul_f32 v92, v92, v5
        v_mul_f32 v93, v93, v5
        v_mul_f32 v94, v94, v5
        v_mul_f32 v95, v95, v5
        v_mul_f32 v92, v92, v188
        v_mul_f32 v93, v93, v189
        v_mul_f32 v94, v94, v190
        v_mul_f32 v95, v95, v191
        s_wait_loadcnt 3
        v_mul_f32 v96, v96, v5
        v_mul_f32 v97, v97, v5
        v_mul_f32 v98, v98, v5
        v_mul_f32 v99, v99, v5
        v_mul_f32 v96, v96, v192
        v_mul_f32 v97, v97, v193
        v_mul_f32 v98, v98, v194
        v_mul_f32 v99, v99, v195
        s_wait_loadcnt 2
        v_mul_f32 v100, v100, v5
        v_mul_f32 v101, v101, v5
        v_mul_f32 v102, v102, v5
        v_mul_f32 v103, v103, v5
        v_mul_f32 v100, v100, v196
        v_mul_f32 v101, v101, v197
        v_mul_f32 v102, v102, v198
        v_mul_f32 v103, v103, v199
        s_wait_loadcnt 1
        v_mul_f32 v104, v104, v5
        v_mul_f32 v105, v105, v5
        v_mul_f32 v106, v106, v5
        v_mul_f32 v107, v107, v5
        v_mul_f32 v104, v104, v200
        v_mul_f32 v105, v105, v201
        v_mul_f32 v106, v106, v202
        v_mul_f32 v107, v107, v203
        s_wait_loadcnt 0
        v_mul_f32 v108, v108, v5
        v_mul_f32 v109, v109, v5
        v_mul_f32 v110, v110, v5
        v_mul_f32 v111, v111, v5
        v_mul_f32 v108, v108, v204
        v_mul_f32 v109, v109, v205
        v_mul_f32 v110, v110, v206
        v_mul_f32 v111, v111, v207
        s_cmp_eq_u64 s[10:11], 0
        s_cbranch_scc1 .Lplain64
        global_store_dwordx4 v2, v[64:67], s[10:11] offset:0
        global_store_dwordx4 v2, v[68:71], s[10:11] offset:16
        global_store_dwordx4 v2, v[72:75], s[10:11] offset:1024
        global_store_dwordx4 v2, v[76:79], s[10:11] offset:1040
        global_store_dwordx4 v2, v[80:83], s[10:11] offset:2048
        global_store_dwordx4 v2, v[84:87], s[10:11] offset:2064
        global_store_dwordx4 v2, v[88:91], s[10:11] offset:3072
        global_store_dwordx4 v2, v[92:95], s[10:11] offset:3088
        global_store_dwordx4 v2, v[96:99], s[10:11] offset:4096
        global_store_dwordx4 v2, v[100:103], s[10:11] offset:4112
        global_store_dwordx4 v2, v[104:107], s[10:11] offset:5120
        global_store_dwordx4 v2, v[108:111], s[10:11] offset:5136
.Lplain64:
        s_cmp_eq_u64 s[24:25], 0
        s_cbranch_scc1 .Lnone64
        v_mov_b32 v36, 0x42fe0000
        v_maximum3_f32 v17, |v64|, |v65|, |v66|
        v_maximum3_f32 v17, v17, |v67|, |v68|
        v_maximum3_f32 v17, v17, |v69|, |v70|
        v_maximum_f32 v17, v17, |v71|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v64, v64, v19
        v_mul_f32 v65, v65, v19
        v_mul_f32 v66, v66, v19
        v_mul_f32 v67, v67, v19
        v_mul_f32 v68, v68, v19
        v_mul_f32 v69, v69, v19
        v_mul_f32 v70, v70, v19
        v_mul_f32 v71, v71, v19
        v_add_f32 v64, s79, v64
        v_add_f32 v65, s79, v65
        v_add_f32 v66, s79, v66
        v_add_f32 v67, s79, v67
        v_add_f32 v68, s79, v68
        v_add_f32 v69, s79, v69
        v_add_f32 v70, s79, v70
        v_add_f32 v71, s79, v71
        v_perm_b32 v20, v65, v64, 0x0c0c0400
        v_perm_b32 v21, v67, v66, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v69, v68, 0x0c0c0400
        v_perm_b32 v21, v71, v70, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:0
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[24:25] offset:0
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v72|, |v73|, |v74|
        v_maximum3_f32 v17, v17, |v75|, |v76|
        v_maximum3_f32 v17, v17, |v77|, |v78|
        v_maximum_f32 v17, v17, |v79|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v72, v72, v19
        v_mul_f32 v73, v73, v19
        v_mul_f32 v74, v74, v19
        v_mul_f32 v75, v75, v19
        v_mul_f32 v76, v76, v19
        v_mul_f32 v77, v77, v19
        v_mul_f32 v78, v78, v19
        v_mul_f32 v79, v79, v19
        v_add_f32 v72, s79, v72
        v_add_f32 v73, s79, v73
        v_add_f32 v74, s79, v74
        v_add_f32 v75, s79, v75
        v_add_f32 v76, s79, v76
        v_add_f32 v77, s79, v77
        v_add_f32 v78, s79, v78
        v_add_f32 v79, s79, v79
        v_perm_b32 v20, v73, v72, 0x0c0c0400
        v_perm_b32 v21, v75, v74, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v77, v76, 0x0c0c0400
        v_perm_b32 v21, v79, v78, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:4608
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[24:25] offset:4608
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v80|, |v81|, |v82|
        v_maximum3_f32 v17, v17, |v83|, |v84|
        v_maximum3_f32 v17, v17, |v85|, |v86|
        v_maximum_f32 v17, v17, |v87|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v80, v80, v19
        v_mul_f32 v81, v81, v19
        v_mul_f32 v82, v82, v19
        v_mul_f32 v83, v83, v19
        v_mul_f32 v84, v84, v19
        v_mul_f32 v85, v85, v19
        v_mul_f32 v86, v86, v19
        v_mul_f32 v87, v87, v19
        v_add_f32 v80, s79, v80
        v_add_f32 v81, s79, v81
        v_add_f32 v82, s79, v82
        v_add_f32 v83, s79, v83
        v_add_f32 v84, s79, v84
        v_add_f32 v85, s79, v85
        v_add_f32 v86, s79, v86
        v_add_f32 v87, s79, v87
        v_perm_b32 v20, v81, v80, 0x0c0c0400
        v_perm_b32 v21, v83, v82, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v85, v84, 0x0c0c0400
        v_perm_b32 v21, v87, v86, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:9216
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[24:25] offset:9216
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v88|, |v89|, |v90|
        v_maximum3_f32 v17, v17, |v91|, |v92|
        v_maximum3_f32 v17, v17, |v93|, |v94|
        v_maximum_f32 v17, v17, |v95|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v88, v88, v19
        v_mul_f32 v89, v89, v19
        v_mul_f32 v90, v90, v19
        v_mul_f32 v91, v91, v19
        v_mul_f32 v92, v92, v19
        v_mul_f32 v93, v93, v19
        v_mul_f32 v94, v94, v19
        v_mul_f32 v95, v95, v19
        v_add_f32 v88, s79, v88
        v_add_f32 v89, s79, v89
        v_add_f32 v90, s79, v90
        v_add_f32 v91, s79, v91
        v_add_f32 v92, s79, v92
        v_add_f32 v93, s79, v93
        v_add_f32 v94, s79, v94
        v_add_f32 v95, s79, v95
        v_perm_b32 v20, v89, v88, 0x0c0c0400
        v_perm_b32 v21, v91, v90, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v93, v92, 0x0c0c0400
        v_perm_b32 v21, v95, v94, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:13824
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[24:25] offset:13824
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v96|, |v97|, |v98|
        v_maximum3_f32 v17, v17, |v99|, |v100|
        v_maximum3_f32 v17, v17, |v101|, |v102|
        v_maximum_f32 v17, v17, |v103|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v96, v96, v19
        v_mul_f32 v97, v97, v19
        v_mul_f32 v98, v98, v19
        v_mul_f32 v99, v99, v19
        v_mul_f32 v100, v100, v19
        v_mul_f32 v101, v101, v19
        v_mul_f32 v102, v102, v19
        v_mul_f32 v103, v103, v19
        v_add_f32 v96, s79, v96
        v_add_f32 v97, s79, v97
        v_add_f32 v98, s79, v98
        v_add_f32 v99, s79, v99
        v_add_f32 v100, s79, v100
        v_add_f32 v101, s79, v101
        v_add_f32 v102, s79, v102
        v_add_f32 v103, s79, v103
        v_perm_b32 v20, v97, v96, 0x0c0c0400
        v_perm_b32 v21, v99, v98, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v101, v100, 0x0c0c0400
        v_perm_b32 v21, v103, v102, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:18432
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[24:25] offset:18432
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v104|, |v105|, |v106|
        v_maximum3_f32 v17, v17, |v107|, |v108|
        v_maximum3_f32 v17, v17, |v109|, |v110|
        v_maximum_f32 v17, v17, |v111|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v104, v104, v19
        v_mul_f32 v105, v105, v19
        v_mul_f32 v106, v106, v19
        v_mul_f32 v107, v107, v19
        v_mul_f32 v108, v108, v19
        v_mul_f32 v109, v109, v19
        v_mul_f32 v110, v110, v19
        v_mul_f32 v111, v111, v19
        v_add_f32 v104, s79, v104
        v_add_f32 v105, s79, v105
        v_add_f32 v106, s79, v106
        v_add_f32 v107, s79, v107
        v_add_f32 v108, s79, v108
        v_add_f32 v109, s79, v109
        v_add_f32 v110, s79, v110
        v_add_f32 v111, s79, v111
        v_perm_b32 v20, v105, v104, 0x0c0c0400
        v_perm_b32 v21, v107, v106, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v109, v108, 0x0c0c0400
        v_perm_b32 v21, v111, v110, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:23040
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[24:25] offset:23040
        s_mov_b32 exec_lo, -1
.Lnone64:
        s_cmp_eq_u64 s[18:19], 0
        s_cbranch_scc1 .Ldone
        v_mov_b32 v6, 0x45400000
        v_div_scale_f32 v8, null, v6, v6, v15
        v_rcp_f32 v9, v8
        v_xor_b32 v8, 0x80000000, v8
        v_fma_f32 v10, v8, v9, 1.0
        v_fmac_f32 v9, v10, v9
        v_div_scale_f32 v10, vcc_lo, v15, v6, v15
        v_mul_f32 v11, v10, v9
        v_fma_f32 v12, v8, v11, v10
        v_fmac_f32 v11, v12, v9
        v_fmac_f32 v10, v8, v11
        s_wait_alu 0xfffd
        v_div_fmas_f32 v8, v10, v9, v11
        v_div_fixup_f32 v7, v8, v6, v15
        v_add_f32 v7, 0x3727c5ac, v7
        v_sqrt_f32 v8, v7
        v_add_nc_u32 v9, -1, v8
        v_add_nc_u32 v10, 1, v8
        v_fma_f32 v11, -v9, v8, v7
        v_cmp_ge_f32 vcc_lo, 0, v11
        v_fma_f32 v11, -v10, v8, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v9, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v8, v8, v10, vcc_lo
        v_mov_b32 v7, 1.0
        v_div_scale_f32 v9, null, v8, v8, v7
        v_rcp_f32 v10, v9
        v_xor_b32 v9, 0x80000000, v9
        v_fma_f32 v11, v9, v10, 1.0
        v_fmac_f32 v10, v11, v10
        v_div_scale_f32 v11, vcc_lo, v7, v8, v7
        v_mul_f32 v12, v11, v10
        v_fma_f32 v13, v9, v12, v11
        v_fmac_f32 v12, v13, v10
        v_fmac_f32 v11, v9, v12
        s_wait_alu 0xfffd
        v_div_fmas_f32 v9, v11, v10, v12
        v_div_fixup_f32 v5, v9, v8, v7
        global_load_dwordx4 v[160:163], v2, s[18:19] offset:0
        global_load_dwordx4 v[164:167], v2, s[18:19] offset:16
        global_load_dwordx4 v[168:171], v2, s[18:19] offset:1024
        global_load_dwordx4 v[172:175], v2, s[18:19] offset:1040
        global_load_dwordx4 v[176:179], v2, s[18:19] offset:2048
        global_load_dwordx4 v[180:183], v2, s[18:19] offset:2064
        global_load_dwordx4 v[184:187], v2, s[18:19] offset:3072
        global_load_dwordx4 v[188:191], v2, s[18:19] offset:3088
        global_load_dwordx4 v[192:195], v2, s[18:19] offset:4096
        global_load_dwordx4 v[196:199], v2, s[18:19] offset:4112
        global_load_dwordx4 v[200:203], v2, s[18:19] offset:5120
        global_load_dwordx4 v[204:207], v2, s[18:19] offset:5136
        s_wait_loadcnt 11
        v_mul_f32 v112, v112, v5
        v_mul_f32 v113, v113, v5
        v_mul_f32 v114, v114, v5
        v_mul_f32 v115, v115, v5
        v_mul_f32 v112, v112, v160
        v_mul_f32 v113, v113, v161
        v_mul_f32 v114, v114, v162
        v_mul_f32 v115, v115, v163
        s_wait_loadcnt 10
        v_mul_f32 v116, v116, v5
        v_mul_f32 v117, v117, v5
        v_mul_f32 v118, v118, v5
        v_mul_f32 v119, v119, v5
        v_mul_f32 v116, v116, v164
        v_mul_f32 v117, v117, v165
        v_mul_f32 v118, v118, v166
        v_mul_f32 v119, v119, v167
        s_wait_loadcnt 9
        v_mul_f32 v120, v120, v5
        v_mul_f32 v121, v121, v5
        v_mul_f32 v122, v122, v5
        v_mul_f32 v123, v123, v5
        v_mul_f32 v120, v120, v168
        v_mul_f32 v121, v121, v169
        v_mul_f32 v122, v122, v170
        v_mul_f32 v123, v123, v171
        s_wait_loadcnt 8
        v_mul_f32 v124, v124, v5
        v_mul_f32 v125, v125, v5
        v_mul_f32 v126, v126, v5
        v_mul_f32 v127, v127, v5
        v_mul_f32 v124, v124, v172
        v_mul_f32 v125, v125, v173
        v_mul_f32 v126, v126, v174
        v_mul_f32 v127, v127, v175
        s_wait_loadcnt 7
        v_mul_f32 v128, v128, v5
        v_mul_f32 v129, v129, v5
        v_mul_f32 v130, v130, v5
        v_mul_f32 v131, v131, v5
        v_mul_f32 v128, v128, v176
        v_mul_f32 v129, v129, v177
        v_mul_f32 v130, v130, v178
        v_mul_f32 v131, v131, v179
        s_wait_loadcnt 6
        v_mul_f32 v132, v132, v5
        v_mul_f32 v133, v133, v5
        v_mul_f32 v134, v134, v5
        v_mul_f32 v135, v135, v5
        v_mul_f32 v132, v132, v180
        v_mul_f32 v133, v133, v181
        v_mul_f32 v134, v134, v182
        v_mul_f32 v135, v135, v183
        s_wait_loadcnt 5
        v_mul_f32 v136, v136, v5
        v_mul_f32 v137, v137, v5
        v_mul_f32 v138, v138, v5
        v_mul_f32 v139, v139, v5
        v_mul_f32 v136, v136, v184
        v_mul_f32 v137, v137, v185
        v_mul_f32 v138, v138, v186
        v_mul_f32 v139, v139, v187
        s_wait_loadcnt 4
        v_mul_f32 v140, v140, v5
        v_mul_f32 v141, v141, v5
        v_mul_f32 v142, v142, v5
        v_mul_f32 v143, v143, v5
        v_mul_f32 v140, v140, v188
        v_mul_f32 v141, v141, v189
        v_mul_f32 v142, v142, v190
        v_mul_f32 v143, v143, v191
        s_wait_loadcnt 3
        v_mul_f32 v144, v144, v5
        v_mul_f32 v145, v145, v5
        v_mul_f32 v146, v146, v5
        v_mul_f32 v147, v147, v5
        v_mul_f32 v144, v144, v192
        v_mul_f32 v145, v145, v193
        v_mul_f32 v146, v146, v194
        v_mul_f32 v147, v147, v195
        s_wait_loadcnt 2
        v_mul_f32 v148, v148, v5
        v_mul_f32 v149, v149, v5
        v_mul_f32 v150, v150, v5
        v_mul_f32 v151, v151, v5
        v_mul_f32 v148, v148, v196
        v_mul_f32 v149, v149, v197
        v_mul_f32 v150, v150, v198
        v_mul_f32 v151, v151, v199
        s_wait_loadcnt 1
        v_mul_f32 v152, v152, v5
        v_mul_f32 v153, v153, v5
        v_mul_f32 v154, v154, v5
        v_mul_f32 v155, v155, v5
        v_mul_f32 v152, v152, v200
        v_mul_f32 v153, v153, v201
        v_mul_f32 v154, v154, v202
        v_mul_f32 v155, v155, v203
        s_wait_loadcnt 0
        v_mul_f32 v156, v156, v5
        v_mul_f32 v157, v157, v5
        v_mul_f32 v158, v158, v5
        v_mul_f32 v159, v159, v5
        v_mul_f32 v156, v156, v204
        v_mul_f32 v157, v157, v205
        v_mul_f32 v158, v158, v206
        v_mul_f32 v159, v159, v207
        s_cmp_eq_u64 s[12:13], 0
        s_cbranch_scc1 .Lplain112
        global_store_dwordx4 v2, v[112:115], s[12:13] offset:0
        global_store_dwordx4 v2, v[116:119], s[12:13] offset:16
        global_store_dwordx4 v2, v[120:123], s[12:13] offset:1024
        global_store_dwordx4 v2, v[124:127], s[12:13] offset:1040
        global_store_dwordx4 v2, v[128:131], s[12:13] offset:2048
        global_store_dwordx4 v2, v[132:135], s[12:13] offset:2064
        global_store_dwordx4 v2, v[136:139], s[12:13] offset:3072
        global_store_dwordx4 v2, v[140:143], s[12:13] offset:3088
        global_store_dwordx4 v2, v[144:147], s[12:13] offset:4096
        global_store_dwordx4 v2, v[148:151], s[12:13] offset:4112
        global_store_dwordx4 v2, v[152:155], s[12:13] offset:5120
        global_store_dwordx4 v2, v[156:159], s[12:13] offset:5136
.Lplain112:
        s_cmp_eq_u64 s[26:27], 0
        s_cbranch_scc1 .Lnone112
        v_mov_b32 v36, 0x42fe0000
        v_maximum3_f32 v17, |v112|, |v113|, |v114|
        v_maximum3_f32 v17, v17, |v115|, |v116|
        v_maximum3_f32 v17, v17, |v117|, |v118|
        v_maximum_f32 v17, v17, |v119|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v112, v112, v19
        v_mul_f32 v113, v113, v19
        v_mul_f32 v114, v114, v19
        v_mul_f32 v115, v115, v19
        v_mul_f32 v116, v116, v19
        v_mul_f32 v117, v117, v19
        v_mul_f32 v118, v118, v19
        v_mul_f32 v119, v119, v19
        v_add_f32 v112, s79, v112
        v_add_f32 v113, s79, v113
        v_add_f32 v114, s79, v114
        v_add_f32 v115, s79, v115
        v_add_f32 v116, s79, v116
        v_add_f32 v117, s79, v117
        v_add_f32 v118, s79, v118
        v_add_f32 v119, s79, v119
        v_perm_b32 v20, v113, v112, 0x0c0c0400
        v_perm_b32 v21, v115, v114, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v117, v116, 0x0c0c0400
        v_perm_b32 v21, v119, v118, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:0
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[26:27] offset:0
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v120|, |v121|, |v122|
        v_maximum3_f32 v17, v17, |v123|, |v124|
        v_maximum3_f32 v17, v17, |v125|, |v126|
        v_maximum_f32 v17, v17, |v127|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v120, v120, v19
        v_mul_f32 v121, v121, v19
        v_mul_f32 v122, v122, v19
        v_mul_f32 v123, v123, v19
        v_mul_f32 v124, v124, v19
        v_mul_f32 v125, v125, v19
        v_mul_f32 v126, v126, v19
        v_mul_f32 v127, v127, v19
        v_add_f32 v120, s79, v120
        v_add_f32 v121, s79, v121
        v_add_f32 v122, s79, v122
        v_add_f32 v123, s79, v123
        v_add_f32 v124, s79, v124
        v_add_f32 v125, s79, v125
        v_add_f32 v126, s79, v126
        v_add_f32 v127, s79, v127
        v_perm_b32 v20, v121, v120, 0x0c0c0400
        v_perm_b32 v21, v123, v122, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v125, v124, 0x0c0c0400
        v_perm_b32 v21, v127, v126, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:4608
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[26:27] offset:4608
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v128|, |v129|, |v130|
        v_maximum3_f32 v17, v17, |v131|, |v132|
        v_maximum3_f32 v17, v17, |v133|, |v134|
        v_maximum_f32 v17, v17, |v135|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v128, v128, v19
        v_mul_f32 v129, v129, v19
        v_mul_f32 v130, v130, v19
        v_mul_f32 v131, v131, v19
        v_mul_f32 v132, v132, v19
        v_mul_f32 v133, v133, v19
        v_mul_f32 v134, v134, v19
        v_mul_f32 v135, v135, v19
        v_add_f32 v128, s79, v128
        v_add_f32 v129, s79, v129
        v_add_f32 v130, s79, v130
        v_add_f32 v131, s79, v131
        v_add_f32 v132, s79, v132
        v_add_f32 v133, s79, v133
        v_add_f32 v134, s79, v134
        v_add_f32 v135, s79, v135
        v_perm_b32 v20, v129, v128, 0x0c0c0400
        v_perm_b32 v21, v131, v130, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v133, v132, 0x0c0c0400
        v_perm_b32 v21, v135, v134, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:9216
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[26:27] offset:9216
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v136|, |v137|, |v138|
        v_maximum3_f32 v17, v17, |v139|, |v140|
        v_maximum3_f32 v17, v17, |v141|, |v142|
        v_maximum_f32 v17, v17, |v143|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v136, v136, v19
        v_mul_f32 v137, v137, v19
        v_mul_f32 v138, v138, v19
        v_mul_f32 v139, v139, v19
        v_mul_f32 v140, v140, v19
        v_mul_f32 v141, v141, v19
        v_mul_f32 v142, v142, v19
        v_mul_f32 v143, v143, v19
        v_add_f32 v136, s79, v136
        v_add_f32 v137, s79, v137
        v_add_f32 v138, s79, v138
        v_add_f32 v139, s79, v139
        v_add_f32 v140, s79, v140
        v_add_f32 v141, s79, v141
        v_add_f32 v142, s79, v142
        v_add_f32 v143, s79, v143
        v_perm_b32 v20, v137, v136, 0x0c0c0400
        v_perm_b32 v21, v139, v138, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v141, v140, 0x0c0c0400
        v_perm_b32 v21, v143, v142, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:13824
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[26:27] offset:13824
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v144|, |v145|, |v146|
        v_maximum3_f32 v17, v17, |v147|, |v148|
        v_maximum3_f32 v17, v17, |v149|, |v150|
        v_maximum_f32 v17, v17, |v151|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v144, v144, v19
        v_mul_f32 v145, v145, v19
        v_mul_f32 v146, v146, v19
        v_mul_f32 v147, v147, v19
        v_mul_f32 v148, v148, v19
        v_mul_f32 v149, v149, v19
        v_mul_f32 v150, v150, v19
        v_mul_f32 v151, v151, v19
        v_add_f32 v144, s79, v144
        v_add_f32 v145, s79, v145
        v_add_f32 v146, s79, v146
        v_add_f32 v147, s79, v147
        v_add_f32 v148, s79, v148
        v_add_f32 v149, s79, v149
        v_add_f32 v150, s79, v150
        v_add_f32 v151, s79, v151
        v_perm_b32 v20, v145, v144, 0x0c0c0400
        v_perm_b32 v21, v147, v146, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v149, v148, 0x0c0c0400
        v_perm_b32 v21, v151, v150, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:18432
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[26:27] offset:18432
        s_mov_b32 exec_lo, -1
        v_maximum3_f32 v17, |v152|, |v153|, |v154|
        v_maximum3_f32 v17, v17, |v155|, |v156|
        v_maximum3_f32 v17, v17, |v157|, |v158|
        v_maximum_f32 v17, v17, |v159|
        v_mov_b32_dpp v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:8 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_mov_b32_dpp v18, v17 row_ror:4 row_mask:0xf bank_mask:0xf
        v_maximum_f32 v17, v17, v18
        v_div_scale_f32 v20, null, v36, v36, v17
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v17, v36, v17
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v10, v20, v36, v17
        v_div_scale_f32 v20, null, v17, v17, v36
        v_rcp_f32 v21, v20
        v_xor_b32 v20, 0x80000000, v20
        v_fma_f32 v22, v20, v21, 1.0
        v_fmac_f32 v21, v22, v21
        v_div_scale_f32 v22, vcc_lo, v36, v17, v36
        v_mul_f32 v23, v22, v21
        v_fma_f32 v24, v20, v23, v22
        v_fmac_f32 v23, v24, v21
        v_fmac_f32 v22, v20, v23
        s_wait_alu 0xfffd
        v_div_fmas_f32 v20, v22, v21, v23
        v_div_fixup_f32 v19, v20, v17, v36
        v_cmp_class_f32 s51, v17, 0x203
        v_cmp_gt_f32 s52, 0x0d800000, v17
        s_or_b32 vcc_lo, s51, s52
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v10, v10, 0, s52
        v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51
        v_mul_f32 v152, v152, v19
        v_mul_f32 v153, v153, v19
        v_mul_f32 v154, v154, v19
        v_mul_f32 v155, v155, v19
        v_mul_f32 v156, v156, v19
        v_mul_f32 v157, v157, v19
        v_mul_f32 v158, v158, v19
        v_mul_f32 v159, v159, v19
        v_add_f32 v152, s79, v152
        v_add_f32 v153, s79, v153
        v_add_f32 v154, s79, v154
        v_add_f32 v155, s79, v155
        v_add_f32 v156, s79, v156
        v_add_f32 v157, s79, v157
        v_add_f32 v158, s79, v158
        v_add_f32 v159, s79, v159
        v_perm_b32 v20, v153, v152, 0x0c0c0400
        v_perm_b32 v21, v155, v154, 0x04000c0c
        v_or_b32 v8, v20, v21
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v8, v8, 0, vcc_lo
        v_perm_b32 v20, v157, v156, 0x0c0c0400
        v_perm_b32 v21, v159, v158, 0x04000c0c
        v_or_b32 v9, v20, v21
        v_cndmask_b32_e64 v9, v9, 0, vcc_lo
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:23040
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v10, s[26:27] offset:23040
        s_mov_b32 exec_lo, -1
.Lnone112:
        s_branch .Ldone
.Lblank:
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        s_cmp_eq_u64 s[24:25], 0
        s_cbranch_scc1 .Lblank0
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:0
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[24:25] offset:0
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:4608
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[24:25] offset:4608
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:9216
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[24:25] offset:9216
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:13824
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[24:25] offset:13824
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:18432
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[24:25] offset:18432
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[24:25] offset:23040
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[24:25] offset:23040
        s_mov_b32 exec_lo, -1
.Lblank0:
        s_cmp_eq_u64 s[26:27], 0
        s_cbranch_scc1 .Lblank1
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:0
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[26:27] offset:0
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:4608
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[26:27] offset:4608
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:9216
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[26:27] offset:9216
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:13824
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[26:27] offset:13824
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:18432
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[26:27] offset:18432
        s_mov_b32 exec_lo, -1
        global_store_dwordx2 v3, v[8:9], s[26:27] offset:23040
        s_mov_b32 exec_lo, 0x11111111
        global_store_dword v4, v8, s[26:27] offset:23040
        s_mov_b32 exec_lo, -1
.Lblank1:
.Ldone:
        s_endpgm
