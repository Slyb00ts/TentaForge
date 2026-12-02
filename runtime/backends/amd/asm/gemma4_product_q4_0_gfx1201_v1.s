// =============================================================================
// File: gemma4_product_q4_0_gfx1201_v1.s
// Description: Project-owned gfx1201 Q4_0 product of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane an output row of the file's row-major Q4_0 blocks, four tokens a workgroup, a block's integer the unsigned nibbles' v_dot4_i32_iu8 against the Q8 codes less eight times their sum, f32(f32(d_w * d_a) * f32(I)) added from +0 over a step's eight blocks in ascending order and the steps from +0 in ascending order: the CPU oracle's integer product bit for bit, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_product_q4_0_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_load_dwordx4 s[16:19], s[0:1], 0x30
        s_wait_kmcnt 0x0
        // the workgroup's token tile (low bits) and row tile
        s_lshl_b32 s28, 1, s18
        s_sub_u32 s28, s28, 1
        s_and_b32 s20, ttmp9, s28
        s_lshl_b32 s20, s20, 2
        s_lshr_b32 s21, ttmp9, s18
        s_cmp_ge_u32 s20, s16
        s_cbranch_scc1 .Lp_end
        // each token of the tile, the last token where the tile runs past it
        s_sub_u32 s29, s16, 1
        s_add_u32 s24, s20, 0
        s_min_u32 s24, s24, s29
        s_add_u32 s25, s20, 1
        s_min_u32 s25, s25, s29
        s_add_u32 s26, s20, 2
        s_min_u32 s26, s26, s29
        s_add_u32 s27, s20, 3
        s_min_u32 s27, s27, s29
        // v1: this lane's output row
        s_lshl_b32 s28, s21, 6
        v_add_nc_u32 v1, s28, v0
        v_cmp_gt_u32 vcc_lo, s14, v1
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Lp_end
        // v2: the row's byte offset, K/32 * 18 a row
        s_lshr_b32 s22, s15, 8
        s_mul_i32 s28, s22, 144
        v_mul_u32_u24 v2, s28, v1
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        s_mov_b32 s23, 0
.Lq4_step:
        global_load_dwordx4 v[4:7], v2, s[6:7] offset:0
        global_load_dwordx4 v[8:11], v2, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v2, s[6:7] offset:32
        global_load_dwordx4 v[16:19], v2, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v2, s[6:7] offset:64
        global_load_dwordx4 v[24:27], v2, s[6:7] offset:80
        global_load_dwordx4 v[28:31], v2, s[6:7] offset:96
        global_load_dwordx4 v[32:35], v2, s[6:7] offset:112
        global_load_dwordx4 v[36:39], v2, s[6:7] offset:128
        s_wait_loadcnt 0x0
        // the eight blocks: scale, then the sixteen code bytes as low and high nibble dwords
        v_cvt_f32_f16 v40, v4
        v_alignbyte_b32 v120, v5, v4, 2
        v_and_b32 v48, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v52, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v6, v5, 2
        v_and_b32 v49, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v53, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v7, v6, 2
        v_and_b32 v50, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v54, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v8, v7, 2
        v_and_b32 v51, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v55, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 16, v8
        v_cvt_f32_f16 v41, v120
        v_mov_b32 v120, v9
        v_and_b32 v56, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v60, 0x0f0f0f0f, v120
        v_mov_b32 v120, v10
        v_and_b32 v57, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v61, 0x0f0f0f0f, v120
        v_mov_b32 v120, v11
        v_and_b32 v58, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v62, 0x0f0f0f0f, v120
        v_mov_b32 v120, v12
        v_and_b32 v59, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v63, 0x0f0f0f0f, v120
        v_cvt_f32_f16 v42, v13
        v_alignbyte_b32 v120, v14, v13, 2
        v_and_b32 v64, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v68, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v15, v14, 2
        v_and_b32 v65, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v69, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v16, v15, 2
        v_and_b32 v66, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v70, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v17, v16, 2
        v_and_b32 v67, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v71, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 16, v17
        v_cvt_f32_f16 v43, v120
        v_mov_b32 v120, v18
        v_and_b32 v72, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v76, 0x0f0f0f0f, v120
        v_mov_b32 v120, v19
        v_and_b32 v73, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v77, 0x0f0f0f0f, v120
        v_mov_b32 v120, v20
        v_and_b32 v74, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v78, 0x0f0f0f0f, v120
        v_mov_b32 v120, v21
        v_and_b32 v75, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v79, 0x0f0f0f0f, v120
        v_cvt_f32_f16 v44, v22
        v_alignbyte_b32 v120, v23, v22, 2
        v_and_b32 v80, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v84, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v24, v23, 2
        v_and_b32 v81, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v85, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v25, v24, 2
        v_and_b32 v82, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v86, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v26, v25, 2
        v_and_b32 v83, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v87, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 16, v26
        v_cvt_f32_f16 v45, v120
        v_mov_b32 v120, v27
        v_and_b32 v88, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v92, 0x0f0f0f0f, v120
        v_mov_b32 v120, v28
        v_and_b32 v89, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v93, 0x0f0f0f0f, v120
        v_mov_b32 v120, v29
        v_and_b32 v90, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v94, 0x0f0f0f0f, v120
        v_mov_b32 v120, v30
        v_and_b32 v91, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v95, 0x0f0f0f0f, v120
        v_cvt_f32_f16 v46, v31
        v_alignbyte_b32 v120, v32, v31, 2
        v_and_b32 v96, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v100, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v33, v32, 2
        v_and_b32 v97, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v101, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v34, v33, 2
        v_and_b32 v98, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v102, 0x0f0f0f0f, v120
        v_alignbyte_b32 v120, v35, v34, 2
        v_and_b32 v99, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v103, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 16, v35
        v_cvt_f32_f16 v47, v120
        v_mov_b32 v120, v36
        v_and_b32 v104, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v108, 0x0f0f0f0f, v120
        v_mov_b32 v120, v37
        v_and_b32 v105, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v109, 0x0f0f0f0f, v120
        v_mov_b32 v120, v38
        v_and_b32 v106, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v110, 0x0f0f0f0f, v120
        v_mov_b32 v120, v39
        v_and_b32 v107, 0x0f0f0f0f, v120
        v_lshrrev_b32 v120, 4, v120
        v_and_b32 v111, 0x0f0f0f0f, v120
        // token 0 of the tile
        v_mov_b32 v116, 0
        s_mul_i32 s29, s24, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:0
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v48, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v49, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v50, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v51, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v52, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v53, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v54, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v55, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v40
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        v_dot4_i32_iu8 v120, v56, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v57, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v58, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v59, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v60, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v61, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v62, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v63, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v41
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        v_dot4_i32_iu8 v120, v64, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v65, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v66, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v67, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v68, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v69, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v70, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v71, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v42
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        v_dot4_i32_iu8 v120, v72, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v73, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v74, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v75, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v76, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v77, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v78, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v79, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v43
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        s_mul_i32 s29, s24, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:16
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v80, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v81, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v82, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v83, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v84, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v85, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v86, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v87, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v44
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        v_dot4_i32_iu8 v120, v88, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v89, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v90, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v91, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v92, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v93, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v94, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v95, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v45
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        v_dot4_i32_iu8 v120, v96, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v97, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v98, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v99, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v100, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v101, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v102, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v103, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v46
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        v_dot4_i32_iu8 v120, v104, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v105, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v106, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v107, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v108, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v109, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v110, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v111, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v47
        v_mul_f32 v120, v121, v120
        v_add_f32 v116, v116, v120
        v_add_f32 v112, v112, v116
        // token 1 of the tile
        v_mov_b32 v117, 0
        s_mul_i32 s29, s25, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:0
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v48, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v49, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v50, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v51, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v52, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v53, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v54, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v55, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v40
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        v_dot4_i32_iu8 v120, v56, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v57, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v58, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v59, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v60, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v61, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v62, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v63, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v41
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        v_dot4_i32_iu8 v120, v64, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v65, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v66, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v67, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v68, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v69, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v70, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v71, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v42
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        v_dot4_i32_iu8 v120, v72, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v73, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v74, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v75, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v76, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v77, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v78, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v79, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v43
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        s_mul_i32 s29, s25, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:16
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v80, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v81, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v82, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v83, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v84, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v85, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v86, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v87, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v44
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        v_dot4_i32_iu8 v120, v88, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v89, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v90, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v91, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v92, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v93, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v94, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v95, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v45
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        v_dot4_i32_iu8 v120, v96, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v97, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v98, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v99, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v100, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v101, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v102, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v103, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v46
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        v_dot4_i32_iu8 v120, v104, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v105, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v106, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v107, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v108, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v109, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v110, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v111, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v47
        v_mul_f32 v120, v121, v120
        v_add_f32 v117, v117, v120
        v_add_f32 v113, v113, v117
        // token 2 of the tile
        v_mov_b32 v118, 0
        s_mul_i32 s29, s26, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:0
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v48, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v49, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v50, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v51, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v52, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v53, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v54, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v55, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v40
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        v_dot4_i32_iu8 v120, v56, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v57, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v58, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v59, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v60, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v61, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v62, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v63, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v41
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        v_dot4_i32_iu8 v120, v64, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v65, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v66, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v67, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v68, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v69, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v70, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v71, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v42
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        v_dot4_i32_iu8 v120, v72, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v73, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v74, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v75, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v76, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v77, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v78, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v79, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v43
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        s_mul_i32 s29, s26, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:16
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v80, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v81, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v82, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v83, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v84, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v85, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v86, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v87, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v44
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        v_dot4_i32_iu8 v120, v88, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v89, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v90, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v91, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v92, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v93, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v94, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v95, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v45
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        v_dot4_i32_iu8 v120, v96, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v97, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v98, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v99, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v100, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v101, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v102, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v103, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v46
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        v_dot4_i32_iu8 v120, v104, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v105, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v106, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v107, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v108, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v109, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v110, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v111, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v47
        v_mul_f32 v120, v121, v120
        v_add_f32 v118, v118, v120
        v_add_f32 v114, v114, v118
        // token 3 of the tile
        v_mov_b32 v119, 0
        s_mul_i32 s29, s27, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:0
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:64
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:0
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:0
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v48, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v49, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v50, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v51, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v52, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v53, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v54, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v55, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v40
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        v_dot4_i32_iu8 v120, v56, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v57, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v58, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v59, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v60, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v61, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v62, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v63, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v41
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        v_dot4_i32_iu8 v120, v64, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v65, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v66, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v67, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v68, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v69, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v70, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v71, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v42
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        v_dot4_i32_iu8 v120, v72, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v73, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v74, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v75, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v76, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v77, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v78, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v79, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v43
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        s_mul_i32 s29, s27, s15
        s_lshl_b32 s30, s23, 8
        s_add_u32 s29, s29, s30
        s_load_dwordx16 s[36:51], s[8:9], s29 offset:128
        s_load_dwordx16 s[52:67], s[8:9], s29 offset:192
        s_lshr_b32 s30, s29, 3
        s_load_dwordx4 s[68:71], s[10:11], s30 offset:16
        s_lshr_b32 s30, s29, 2
        s_load_dwordx8 s[72:79], s[12:13], s30 offset:32
        s_wait_kmcnt 0x0
        v_dot4_i32_iu8 v120, v80, s36, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v81, s37, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v82, s38, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v83, s39, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v84, s40, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v85, s41, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v86, s42, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v87, s43, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s72, s73
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s68, v44
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        v_dot4_i32_iu8 v120, v88, s44, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v89, s45, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v90, s46, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v91, s47, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v92, s48, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v93, s49, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v94, s50, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v95, s51, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s74, s75
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s69, v45
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        v_dot4_i32_iu8 v120, v96, s52, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v97, s53, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v98, s54, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v99, s55, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v100, s56, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v101, s57, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v102, s58, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v103, s59, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s76, s77
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s70, v46
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        v_dot4_i32_iu8 v120, v104, s60, 0 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v105, s61, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v106, s62, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v107, s63, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v108, s64, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v109, s65, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v110, s66, v120 neg_lo:[0,1,0]
        v_dot4_i32_iu8 v120, v111, s67, v120 neg_lo:[0,1,0]
        s_add_u32 s31, s78, s79
        s_lshl_b32 s31, s31, 3
        v_subrev_nc_u32 v120, s31, v120
        v_cvt_f32_i32 v120, v120
        v_mul_f32 v121, s71, v47
        v_mul_f32 v120, v121, v120
        v_add_f32 v119, v119, v120
        v_add_f32 v115, v115, v119
        v_add_nc_u32 v2, 144, v2
        s_add_u32 s23, s23, 1
        s_cmp_lt_u32 s23, s22
        s_cbranch_scc1 .Lq4_step
        // each stored token's sum at token · ldo + row
        s_add_u32 s28, s20, 0
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v112, s[4:5]
        s_add_u32 s28, s20, 1
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v113, s[4:5]
        s_add_u32 s28, s20, 2
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v114, s[4:5]
        s_add_u32 s28, s20, 3
        s_cmp_ge_u32 s28, s16
        s_cbranch_scc1 .Lp_end
        s_mul_i32 s28, s28, s17
        v_add_nc_u32 v3, s28, v1
        v_lshlrev_b32 v3, 2, v3
        global_store_dword v3, v115, s[4:5]
.Lp_end:
        s_endpgm
