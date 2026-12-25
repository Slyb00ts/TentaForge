// =============================================================================
// File: attention_flash_h64x32_bidirectional_gfx1201_v1.s
// Description: Project-owned gfx1201 bidirectional grouped-query prompt attention at the Llama 3.2 1B encoders' geometry: thirty-two heads of sixty-four elements over eight key heads, four query heads to a key head, a cache row of five hundred and twelve, on half-precision matrix instructions. The causal program's body with the causal bound replaced by the chunk's: every query sees every key from the chunk's first position to its last, and none past it.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_h64x32_bidirectional_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_load_dword s16, s[0:1], 0x38
        s_load_dwordx2 s[40:41], s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        // The head count is not a power of two here, so the tile of queries and the head come
        // out of a division rather than a shift and a mask.
        s_mov_b32 s19, ttmp9
        v_mov_b32 v4, s19
        v_cvt_f32_u32 v5, 32
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 32, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 32
        v_mov_b32 v4, 32
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s30, v5
        v_readfirstlane_b32 s20, v6
        s_lshl_b32 s21, s30, 4
        // the key head these query heads share
        v_mov_b32 v4, s20
        v_cvt_f32_u32 v5, 4
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 4, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 4
        v_mov_b32 v4, 4
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s31, v5
        s_mul_i32 s22, s31, 64
        s_add_u32 s22, s18, s22
        s_mul_i32 s23, s20, 64
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v85, 3, v3
        v_add_u32 v86, s21, v2
        v_add_u32 v86, s14, v86
        v_mov_b32 v87, 0xf149f2ca
        // the identity lane pattern, so the exchange swaps the two halves of the wave
        // rather than broadcasting one lane of them
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // A tile can run past the last token of the chunk. Its rows are held to the last token
        // there is, so nothing they read leaves the buffer, and their answers are not stored.
        s_sub_u32 s17, s16, 1
        v_add_u32 v88, s21, v2
        v_min_u32 v89, s17, v88
        // query operand: loaded as single precision, converted once
        v_mul_u32_u24 v84, 2048, v89
        v_add_u32 v84, s23, v84
        v_lshlrev_b32 v88, 3, v3
        v_add_u32 v84, v88, v84
        v_lshlrev_b32 v84, 2, v84
        global_load_dwordx4 v[64:67], v84, s[6:7] offset:0
        global_load_dwordx4 v[68:71], v84, s[6:7] offset:16
        global_load_dwordx4 v[72:75], v84, s[6:7] offset:64
        global_load_dwordx4 v[76:79], v84, s[6:7] offset:80
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v64, v64
        v_cvt_f16_f32 v65, v65
        v_cvt_f16_f32 v66, v66
        v_cvt_f16_f32 v67, v67
        v_cvt_f16_f32 v68, v68
        v_cvt_f16_f32 v69, v69
        v_cvt_f16_f32 v70, v70
        v_cvt_f16_f32 v71, v71
        v_pack_b32_f16 v8, v64, v65
        v_pack_b32_f16 v9, v66, v67
        v_pack_b32_f16 v10, v68, v69
        v_pack_b32_f16 v11, v70, v71
        v_cvt_f16_f32 v72, v72
        v_cvt_f16_f32 v73, v73
        v_cvt_f16_f32 v74, v74
        v_cvt_f16_f32 v75, v75
        v_cvt_f16_f32 v76, v76
        v_cvt_f16_f32 v77, v77
        v_cvt_f16_f32 v78, v78
        v_cvt_f16_f32 v79, v79
        v_pack_b32_f16 v12, v72, v73
        v_pack_b32_f16 v13, v74, v75
        v_pack_b32_f16 v14, v76, v77
        v_pack_b32_f16 v15, v78, v79
        global_load_dwordx4 v[64:67], v84, s[6:7] offset:128
        global_load_dwordx4 v[68:71], v84, s[6:7] offset:144
        global_load_dwordx4 v[72:75], v84, s[6:7] offset:192
        global_load_dwordx4 v[76:79], v84, s[6:7] offset:208
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v64, v64
        v_cvt_f16_f32 v65, v65
        v_cvt_f16_f32 v66, v66
        v_cvt_f16_f32 v67, v67
        v_cvt_f16_f32 v68, v68
        v_cvt_f16_f32 v69, v69
        v_cvt_f16_f32 v70, v70
        v_cvt_f16_f32 v71, v71
        v_pack_b32_f16 v16, v64, v65
        v_pack_b32_f16 v17, v66, v67
        v_pack_b32_f16 v18, v68, v69
        v_pack_b32_f16 v19, v70, v71
        v_cvt_f16_f32 v72, v72
        v_cvt_f16_f32 v73, v73
        v_cvt_f16_f32 v74, v74
        v_cvt_f16_f32 v75, v75
        v_cvt_f16_f32 v76, v76
        v_cvt_f16_f32 v77, v77
        v_cvt_f16_f32 v78, v78
        v_cvt_f16_f32 v79, v79
        v_pack_b32_f16 v20, v72, v73
        v_pack_b32_f16 v21, v74, v75
        v_pack_b32_f16 v22, v76, v77
        v_pack_b32_f16 v23, v78, v79
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        v_mul_u32_u24 v94, 512, v2
        v_add_u32 v94, s22, v94
        v_lshlrev_b32 v88, 3, v3
        v_add_u32 v94, v88, v94
        v_lshlrev_b32 v94, 1, v94
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and dimension 8*((D/8) mod 2)
        v_lshrrev_b32 v88, 4, v1
        v_lshlrev_b32 v88, 3, v88
        v_and_b32 v89, 7, v1
        v_add_u32 v88, v89, v88
        v_mul_u32_u24 v95, 512, v88
        v_add_u32 v95, s22, v95
        v_lshrrev_b32 v88, 3, v1
        v_and_b32 v88, 1, v88
        v_lshlrev_b32 v88, 3, v88
        v_add_u32 v95, v88, v95
        v_lshlrev_b32 v95, 1, v95
        v_mov_b32 v80, v87
        v_mov_b32 v81, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        // bidirectional: every key tile of the chunk, from position zero to its last
        s_add_u32 s46, s14, s16
        s_add_u32 s25, s46, 15
        s_lshr_b32 s25, s25, 4
        s_mov_b32 s26, 0
        s_mov_b32 s27, 0
.Lkeytile:
        // **Where this tile is, from the block table.** A tile is sixteen positions and a block
        // is sixteen positions, and the walk starts at zero, so a tile is exactly one block and
        // one entry places it; the lane's own part is added to it and nothing is
        // advanced from tile to tile.
        s_lshr_b32 s42, s26, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 2
        s_load_dword s43, s[40:41], s42
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_lshl_b32 s43, s43, 14
        s_wait_alu 0xfffe
        v_add_u32 v82, s43, v94
        v_add_u32 v83, s43, v95
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        global_load_dwordx4 v[64:67], v82, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v82, s[8:9] offset:32
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_wmma_f32_16x16x16_f16 v[56:63], v[64:67], v[8:11], v[56:63]
        v_wmma_f32_16x16x16_f16 v[56:63], v[68:71], v[12:15], v[56:63]
        global_load_dwordx4 v[64:67], v82, s[8:9] offset:64
        global_load_dwordx4 v[68:71], v82, s[8:9] offset:96
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[56:63], v[64:67], v[16:19], v[56:63]
        v_wmma_f32_16x16x16_f16 v[56:63], v[68:71], v[20:23], v[56:63]
        v_mul_f32 v56, 0x3e000000, v56
        v_mul_f32 v57, 0x3e000000, v57
        v_mul_f32 v58, 0x3e000000, v58
        v_mul_f32 v59, 0x3e000000, v59
        v_mul_f32 v60, 0x3e000000, v60
        v_mul_f32 v61, 0x3e000000, v61
        v_mul_f32 v62, 0x3e000000, v62
        v_mul_f32 v63, 0x3e000000, v63
        // the chunk's bound without a branch: a key past the chunk's last is pushed out of range
        v_add_u32 v88, s26, v85
        v_add_u32 v89, 0, v88
        v_cmp_gt_u32_e64 s2, s46, v89
        v_add_u32 v89, 1, v88
        v_cmp_gt_u32_e64 s3, s46, v89
        v_add_u32 v89, 2, v88
        v_cmp_gt_u32_e64 s12, s46, v89
        v_add_u32 v89, 3, v88
        v_cmp_gt_u32_e64 s13, s46, v89
        v_add_u32 v89, 4, v88
        v_cmp_gt_u32_e64 s34, s46, v89
        v_add_u32 v89, 5, v88
        v_cmp_gt_u32_e64 s35, s46, v89
        v_add_u32 v89, 6, v88
        v_cmp_gt_u32_e64 s36, s46, v89
        v_add_u32 v89, 7, v88
        v_cmp_gt_u32_e64 s37, s46, v89
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v56, v87, v56, s2
        v_cndmask_b32_e64 v57, v87, v57, s3
        v_cndmask_b32_e64 v58, v87, v58, s12
        v_cndmask_b32_e64 v59, v87, v59, s13
        v_cndmask_b32_e64 v60, v87, v60, s34
        v_cndmask_b32_e64 v61, v87, v61, s35
        v_cndmask_b32_e64 v62, v87, v62, s36
        v_cndmask_b32_e64 v63, v87, v63, s37
        // row maximum: eight registers of this lane, then the other half of the wave
        v_max3_f32 v88, v56, v57, v58
        v_max3_f32 v88, v88, v59, v60
        v_max3_f32 v88, v88, v61, v62
        v_max_f32 v88, v88, v63
        v_permlanex16_b32 v89, v88, s28, s29
        v_max_f32 v88, v88, v89
        v_max_f32 v90, v80, v88
        v_sub_f32 v91, v80, v90
        v_mul_f32 v91, 0x3fb8aa3b, v91
        v_exp_f32 v91, v91
        v_mov_b32 v80, v90
        // every exponential in one run: it pairs with vector arithmetic but not with a
        // matrix instruction
        v_sub_f32 v56, v56, v90
        v_sub_f32 v57, v57, v90
        v_sub_f32 v58, v58, v90
        v_sub_f32 v59, v59, v90
        v_sub_f32 v60, v60, v90
        v_sub_f32 v61, v61, v90
        v_sub_f32 v62, v62, v90
        v_sub_f32 v63, v63, v90
        v_mul_f32 v56, 0x3fb8aa3b, v56
        v_mul_f32 v57, 0x3fb8aa3b, v57
        v_mul_f32 v58, 0x3fb8aa3b, v58
        v_mul_f32 v59, 0x3fb8aa3b, v59
        v_mul_f32 v60, 0x3fb8aa3b, v60
        v_mul_f32 v61, 0x3fb8aa3b, v61
        v_mul_f32 v62, 0x3fb8aa3b, v62
        v_mul_f32 v63, 0x3fb8aa3b, v63
        v_exp_f32 v56, v56
        v_exp_f32 v57, v57
        v_exp_f32 v58, v58
        v_exp_f32 v59, v59
        v_exp_f32 v60, v60
        v_exp_f32 v61, v61
        v_exp_f32 v62, v62
        v_exp_f32 v63, v63
        v_add_f32 v92, v56, v57
        v_add_f32 v92, v92, v58
        v_add_f32 v92, v92, v59
        v_add_f32 v92, v92, v60
        v_add_f32 v92, v92, v61
        v_add_f32 v92, v92, v62
        v_add_f32 v92, v92, v63
        v_permlanex16_b32 v93, v92, s28, s29
        v_add_f32 v92, v92, v93
        v_mul_f32 v81, v81, v91
        v_add_f32 v81, v81, v92
        // the weights become the second product's operand where they already sit; the scratch
        // the key staged through is free by now and holds the conversion
        v_cvt_f16_f32 v64, v56
        v_cvt_f16_f32 v65, v57
        v_cvt_f16_f32 v66, v58
        v_cvt_f16_f32 v67, v59
        v_cvt_f16_f32 v68, v60
        v_cvt_f16_f32 v69, v61
        v_cvt_f16_f32 v70, v62
        v_cvt_f16_f32 v71, v63
        v_pack_b32_f16 v56, v64, v65
        v_pack_b32_f16 v57, v66, v67
        v_pack_b32_f16 v58, v68, v69
        v_pack_b32_f16 v59, v70, v71
        v_mul_f32 v24, v24, v91
        v_mul_f32 v25, v25, v91
        v_mul_f32 v26, v26, v91
        v_mul_f32 v27, v27, v91
        v_mul_f32 v28, v28, v91
        v_mul_f32 v29, v29, v91
        v_mul_f32 v30, v30, v91
        v_mul_f32 v31, v31, v91
        v_mul_f32 v32, v32, v91
        v_mul_f32 v33, v33, v91
        v_mul_f32 v34, v34, v91
        v_mul_f32 v35, v35, v91
        v_mul_f32 v36, v36, v91
        v_mul_f32 v37, v37, v91
        v_mul_f32 v38, v38, v91
        v_mul_f32 v39, v39, v91
        v_mul_f32 v40, v40, v91
        v_mul_f32 v41, v41, v91
        v_mul_f32 v42, v42, v91
        v_mul_f32 v43, v43, v91
        v_mul_f32 v44, v44, v91
        v_mul_f32 v45, v45, v91
        v_mul_f32 v46, v46, v91
        v_mul_f32 v47, v47, v91
        v_mul_f32 v48, v48, v91
        v_mul_f32 v49, v49, v91
        v_mul_f32 v50, v50, v91
        v_mul_f32 v51, v51, v91
        v_mul_f32 v52, v52, v91
        v_mul_f32 v53, v53, v91
        v_mul_f32 v54, v54, v91
        v_mul_f32 v55, v55, v91
        global_load_tr_b128 v[64:67], v83, s[10:11] offset:0
        global_load_tr_b128 v[68:71], v83, s[10:11] offset:32
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[24:31], v[64:67], v[56:59], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[68:71], v[56:59], v[32:39]
        global_load_tr_b128 v[64:67], v83, s[10:11] offset:64
        global_load_tr_b128 v[68:71], v83, s[10:11] offset:96
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[40:47], v[64:67], v[56:59], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[68:71], v[56:59], v[48:55]
        s_add_u32 s26, s26, 16
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
        // the output transposed back by the address rather than by a shuffle
        v_rcp_f32 v88, v81
        v_mul_f32 v24, v24, v88
        v_mul_f32 v25, v25, v88
        v_mul_f32 v26, v26, v88
        v_mul_f32 v27, v27, v88
        v_mul_f32 v28, v28, v88
        v_mul_f32 v29, v29, v88
        v_mul_f32 v30, v30, v88
        v_mul_f32 v31, v31, v88
        v_mul_f32 v32, v32, v88
        v_mul_f32 v33, v33, v88
        v_mul_f32 v34, v34, v88
        v_mul_f32 v35, v35, v88
        v_mul_f32 v36, v36, v88
        v_mul_f32 v37, v37, v88
        v_mul_f32 v38, v38, v88
        v_mul_f32 v39, v39, v88
        v_mul_f32 v40, v40, v88
        v_mul_f32 v41, v41, v88
        v_mul_f32 v42, v42, v88
        v_mul_f32 v43, v43, v88
        v_mul_f32 v44, v44, v88
        v_mul_f32 v45, v45, v88
        v_mul_f32 v46, v46, v88
        v_mul_f32 v47, v47, v88
        v_mul_f32 v48, v48, v88
        v_mul_f32 v49, v49, v88
        v_mul_f32 v50, v50, v88
        v_mul_f32 v51, v51, v88
        v_mul_f32 v52, v52, v88
        v_mul_f32 v53, v53, v88
        v_mul_f32 v54, v54, v88
        v_mul_f32 v55, v55, v88
        // a row past the last token of the chunk is computed and not stored
        v_add_u32 v88, s21, v2
        v_cmp_gt_u32_e32 vcc_lo, s16, v88
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        v_mul_u32_u24 v84, 2048, v88
        v_add_u32 v84, s23, v84
        v_lshlrev_b32 v88, 3, v3
        v_add_u32 v84, v88, v84
        v_lshlrev_b32 v84, 2, v84
        global_store_dwordx4 v84, v[24:27], s[4:5] offset:0
        global_store_dwordx4 v84, v[28:31], s[4:5] offset:16
        global_store_dwordx4 v84, v[32:35], s[4:5] offset:64
        global_store_dwordx4 v84, v[36:39], s[4:5] offset:80
        global_store_dwordx4 v84, v[40:43], s[4:5] offset:128
        global_store_dwordx4 v84, v[44:47], s[4:5] offset:144
        global_store_dwordx4 v84, v[48:51], s[4:5] offset:192
        global_store_dwordx4 v84, v[52:55], s[4:5] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
