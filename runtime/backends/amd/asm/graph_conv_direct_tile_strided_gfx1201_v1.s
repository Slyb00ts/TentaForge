// =============================================================================
// File: graph_conv_direct_tile_strided_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11, group one, 3x3, stride 2, dilation one, NCHW f32: a wave is 8 output channels by 128 output pixels, four pixels of a row and all the channels a lane; a chunk is a kernel row of an input channel, its three taps' weights in scalars and its window columns read from the tensor two chunks ahead with the padding read as +0; input channels, kernel rows and kernel columns ascending with one rounded product and one rounded sum a term (dual-issue pairs), then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_direct_tile_strided_gfx1201_v1.s
// =============================================================================

        .text
        // the block (see graph_conv.rs): s4.. dst, x, w, bias, C, H, W, C/g, M/g, M, kh, kw
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_load_dwordx16 s[20:35], s[0:1], 0x40
        s_load_dwordx2 s[36:37], s[0:1], 0x80
        s_wait_kmcnt 0x0
        // the workgroup's block, tile and batch (one group)
        s_lshl_b32 s38, ttmp9, 1
        s_mul_hi_u32 s38, s38, s29
        s_lshr_b32 s38, s38, s30
        s_mul_i32 s39, s38, s28
        s_sub_u32 s39, ttmp9, s39
        s_lshl_b32 s40, s38, 1
        s_mul_hi_u32 s40, s40, s32
        s_lshr_b32 s40, s40, s33
        s_mul_i32 s41, s40, s31
        s_sub_u32 s41, s38, s41
        // the tile's first output channel, the batch, the last real output channel
        s_mul_i32 s98, s41, 8
        s_mov_b32 s99, s40
        s_sub_u32 s100, s17, 1
        // the quad this lane writes: q = block * 32 + lane, valid below Ho * quads a row
        s_add_u32 s43, s25, 3
        s_lshr_b32 s43, s43, 2
        s_mul_i32 s42, s24, s43
        s_mul_i32 s44, s39, 32
        v_add_nc_u32 v4, s44, v0
        v_cmp_gt_u32 vcc_lo, s42, v4
        s_and_saveexec_b32 s93, vcc_lo
        s_cbranch_execz .Ldone
        // oh = q / quads, ow = (q - oh * quads) * 4; the first pixel oh * Wo + ow; the window's first row and column, signed
        v_lshlrev_b32 v5, 1, v4
        v_mul_hi_u32 v5, v5, s26
        v_lshrrev_b32 v5, s27, v5
        v_mul_lo_u32 v8, v5, s43
        v_sub_nc_u32 v8, v4, v8
        v_lshlrev_b32 v8, 2, v8
        v_mul_lo_u32 v4, v5, s25
        v_add_nc_u32 v4, v4, v8
        // the store's byte offset in an output plane, and how many pixels of the quad lie inside the row: Wo - ow
        v_lshlrev_b32 v21, 2, v4
        v_sub_nc_u32 v20, s25, v8
        v_lshlrev_b32 v5, 1, v5
        v_lshlrev_b32 v8, 1, v8
        v_subrev_nc_u32 v5, s22, v5
        v_subrev_nc_u32 v8, s23, v8
        s_sub_u32 s45, s13, 1
        s_sub_u32 s46, s14, 1
        // each window position: its clamped offset in the plane, in bytes, and its mask (+0 outside)
        v_add_nc_u32 v9, 0, v5
        s_wait_alu 0xfffe
        v_med3_i32 v13, 0, s45, v9
        v_cmp_gt_u32 s47, s13, v9
        v_add_nc_u32 v12, 0, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v80, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v25, 2, v17
        v_add_nc_u32 v12, 1, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v81, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v28, 2, v17
        v_add_nc_u32 v12, 2, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v84, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v29, 2, v17
        v_add_nc_u32 v12, 3, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v85, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v32, 2, v17
        v_add_nc_u32 v12, 4, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v88, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v33, 2, v17
        v_add_nc_u32 v12, 5, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v89, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v36, 2, v17
        v_add_nc_u32 v12, 6, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v92, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v37, 2, v17
        v_add_nc_u32 v12, 7, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v93, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v40, 2, v17
        v_add_nc_u32 v12, 8, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v96, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v41, 2, v17
        v_add_nc_u32 v9, 1, v5
        v_med3_i32 v13, 0, s45, v9
        v_cmp_gt_u32 s47, s13, v9
        v_add_nc_u32 v12, 0, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v97, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v44, 2, v17
        v_add_nc_u32 v12, 1, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v100, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v45, 2, v17
        v_add_nc_u32 v12, 2, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v101, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v48, 2, v17
        v_add_nc_u32 v12, 3, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v104, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v49, 2, v17
        v_add_nc_u32 v12, 4, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v105, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v52, 2, v17
        v_add_nc_u32 v12, 5, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v108, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v53, 2, v17
        v_add_nc_u32 v12, 6, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v109, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v56, 2, v17
        v_add_nc_u32 v12, 7, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v112, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v57, 2, v17
        v_add_nc_u32 v12, 8, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v113, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v60, 2, v17
        v_add_nc_u32 v9, 2, v5
        v_med3_i32 v13, 0, s45, v9
        v_cmp_gt_u32 s47, s13, v9
        v_add_nc_u32 v12, 0, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v116, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v61, 2, v17
        v_add_nc_u32 v12, 1, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v117, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v64, 2, v17
        v_add_nc_u32 v12, 2, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v120, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v65, 2, v17
        v_add_nc_u32 v12, 3, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v121, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v68, 2, v17
        v_add_nc_u32 v12, 4, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v124, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v69, 2, v17
        v_add_nc_u32 v12, 5, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v125, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v72, 2, v17
        v_add_nc_u32 v12, 6, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v128, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v73, 2, v17
        v_add_nc_u32 v12, 7, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v129, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v76, 2, v17
        v_add_nc_u32 v12, 8, v8
        v_med3_i32 v16, 0, s46, v12
        v_cmp_gt_u32 vcc_lo, s14, v12
        s_and_b32 vcc_lo, vcc_lo, s47
        s_wait_alu 0xfffe
        v_cndmask_b32 v132, 0, -1, vcc_lo
        v_mul_lo_u32 v17, v13, s14
        v_add_nc_u32 v17, v17, v16
        v_lshlrev_b32 v77, 2, v17
        // x moves to this batch's first input plane; the plane's bytes; a chunk a kernel row of an input channel
        s_mul_i32 s47, s13, s14
        s_wait_alu 0xfffe
        s_lshl_b32 s97, s47, 2
        s_mul_i32 s48, s99, s12
        s_mul_i32 s48, s48, s97
        s_add_u32 s6, s6, s48
        s_addc_u32 s7, s7, 0
        s_mul_i32 s95, s12, 3
        // each channel's filter, w + min(first + t, M - 1) * C * 9 * 4: a channel past the last real one reads the last real one's
        s_mul_i32 s49, s12, 36
        s_add_u32 s96, s98, 0
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s64, s8, s96
        s_addc_u32 s65, s9, 0
        s_add_u32 s96, s98, 1
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s66, s8, s96
        s_addc_u32 s67, s9, 0
        s_add_u32 s96, s98, 2
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s68, s8, s96
        s_addc_u32 s69, s9, 0
        s_add_u32 s96, s98, 3
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s70, s8, s96
        s_addc_u32 s71, s9, 0
        s_add_u32 s96, s98, 4
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s72, s8, s96
        s_addc_u32 s73, s9, 0
        s_add_u32 s96, s98, 5
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s74, s8, s96
        s_addc_u32 s75, s9, 0
        s_add_u32 s96, s98, 6
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s76, s8, s96
        s_addc_u32 s77, s9, 0
        s_add_u32 s96, s98, 7
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s49
        s_add_u32 s78, s8, s96
        s_addc_u32 s79, s9, 0
        s_mov_b32 s94, 0
        s_mov_b32 s92, 0
        // every accumulator from +0; the products a first tap's pairs add are +0 too
        v_mov_b32 v3, 0
        v_mov_b32 v130, 0
        v_mov_b32 v7, 0
        v_mov_b32 v134, 0
        v_mov_b32 v11, 0
        v_mov_b32 v138, 0
        v_mov_b32 v15, 0
        v_mov_b32 v142, 0
        v_mov_b32 v19, 0
        v_mov_b32 v146, 0
        v_mov_b32 v23, 0
        v_mov_b32 v150, 0
        v_mov_b32 v27, 0
        v_mov_b32 v154, 0
        v_mov_b32 v31, 0
        v_mov_b32 v158, 0
        v_mov_b32 v35, 0
        v_mov_b32 v162, 0
        v_mov_b32 v39, 0
        v_mov_b32 v166, 0
        v_mov_b32 v43, 0
        v_mov_b32 v170, 0
        v_mov_b32 v47, 0
        v_mov_b32 v174, 0
        v_mov_b32 v51, 0
        v_mov_b32 v178, 0
        v_mov_b32 v55, 0
        v_mov_b32 v182, 0
        v_mov_b32 v59, 0
        v_mov_b32 v186, 0
        v_mov_b32 v63, 0
        v_mov_b32 v190, 0
        v_mov_b32 v67, 0
        v_mov_b32 v194, 0
        v_mov_b32 v71, 0
        v_mov_b32 v198, 0
        v_mov_b32 v75, 0
        v_mov_b32 v202, 0
        v_mov_b32 v79, 0
        v_mov_b32 v206, 0
        v_mov_b32 v83, 0
        v_mov_b32 v210, 0
        v_mov_b32 v87, 0
        v_mov_b32 v214, 0
        v_mov_b32 v91, 0
        v_mov_b32 v218, 0
        v_mov_b32 v95, 0
        v_mov_b32 v222, 0
        v_mov_b32 v99, 0
        v_mov_b32 v226, 0
        v_mov_b32 v103, 0
        v_mov_b32 v230, 0
        v_mov_b32 v107, 0
        v_mov_b32 v234, 0
        v_mov_b32 v111, 0
        v_mov_b32 v238, 0
        v_mov_b32 v115, 0
        v_mov_b32 v242, 0
        v_mov_b32 v119, 0
        v_mov_b32 v246, 0
        v_mov_b32 v123, 0
        v_mov_b32 v250, 0
        v_mov_b32 v127, 0
        v_mov_b32 v254, 0
        global_load_dword v133, v25, s[6:7]
        global_load_dword v136, v28, s[6:7]
        global_load_dword v137, v29, s[6:7]
        global_load_dword v140, v32, s[6:7]
        global_load_dword v141, v33, s[6:7]
        global_load_dword v144, v36, s[6:7]
        global_load_dword v145, v37, s[6:7]
        global_load_dword v148, v40, s[6:7]
        global_load_dword v149, v41, s[6:7]
        global_load_dword v152, v44, s[6:7]
        global_load_dword v153, v45, s[6:7]
        global_load_dword v156, v48, s[6:7]
        global_load_dword v157, v49, s[6:7]
        global_load_dword v160, v52, s[6:7]
        global_load_dword v161, v53, s[6:7]
        global_load_dword v164, v56, s[6:7]
        global_load_dword v165, v57, s[6:7]
        global_load_dword v168, v60, s[6:7]
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[16:19], s[66:67], s92
        s_load_dwordx4 s[20:23], s[68:69], s92
        s_load_dwordx4 s[24:27], s[70:71], s92
        s_load_dwordx4 s[28:31], s[72:73], s92
        s_load_dwordx4 s[32:35], s[74:75], s92
        s_load_dwordx4 s[36:39], s[76:77], s92
        s_load_dwordx4 s[40:43], s[78:79], s92
        s_add_u32 s92, s92, 12
.Lchunk_0:
        // this chunk's values are in once only the next chunk's are in flight; its weights
        s_wait_loadcnt 0x9
        s_wait_kmcnt 0x0
        global_load_dword v169, v61, s[6:7]
        global_load_dword v172, v64, s[6:7]
        global_load_dword v173, v65, s[6:7]
        global_load_dword v176, v68, s[6:7]
        global_load_dword v177, v69, s[6:7]
        global_load_dword v180, v72, s[6:7]
        global_load_dword v181, v73, s[6:7]
        global_load_dword v184, v76, s[6:7]
        global_load_dword v185, v77, s[6:7]
        s_add_u32 s96, s94, 3
        s_cmp_lt_u32 s96, s95
        s_cselect_b32 s96, s97, 0
        s_add_u32 s6, s6, s96
        s_addc_u32 s7, s7, 0
        s_add_u32 s96, s94, 1
        s_cmp_lt_u32 s96, s95
        s_cbranch_scc0 .Lwalk_0
        s_load_dwordx4 s[44:47], s[64:65], s92
        s_load_dwordx4 s[48:51], s[66:67], s92
        s_load_dwordx4 s[52:55], s[68:69], s92
        s_load_dwordx4 s[56:59], s[70:71], s92
        s_load_dwordx4 s[60:63], s[72:73], s92
        s_load_dwordx4 s[80:83], s[74:75], s92
        s_load_dwordx4 s[84:87], s[76:77], s92
        s_load_dwordx4 s[88:91], s[78:79], s92
        s_add_u32 s92, s92, 8
.Lwalk_0:
        v_and_b32 v133, v80, v133
        v_and_b32 v136, v81, v136
        v_and_b32 v137, v84, v137
        v_and_b32 v140, v85, v140
        v_and_b32 v141, v88, v141
        v_and_b32 v144, v89, v144
        v_and_b32 v145, v92, v145
        v_and_b32 v148, v93, v148
        v_and_b32 v149, v96, v149
        v_dual_mul_f32 v2, s12, v133 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s12, v137 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s12, v141 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s12, v145 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s16, v133 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s16, v137 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s16, v141 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s16, v145 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s20, v133 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s20, v137 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s20, v141 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s20, v145 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s24, v133 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s24, v137 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s24, v141 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s24, v145 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s28, v133 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s28, v137 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s28, v141 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s28, v145 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s32, v133 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s32, v137 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s32, v141 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s32, v145 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s36, v133 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s36, v137 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s36, v141 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s36, v145 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s40, v133 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s40, v137 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s40, v141 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s40, v145 :: v_dual_add_f32 v127, v127, v254
        v_dual_mul_f32 v130, s13, v136 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s13, v140 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s13, v144 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s13, v148 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s17, v136 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s17, v140 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s17, v144 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s17, v148 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s21, v136 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s21, v140 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s21, v144 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s21, v148 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s25, v136 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s25, v140 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s25, v144 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s25, v148 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s29, v136 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s29, v140 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s29, v144 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s29, v148 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s33, v136 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s33, v140 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s33, v144 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s33, v148 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s37, v136 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s37, v140 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s37, v144 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s37, v148 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s41, v136 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s41, v140 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s41, v144 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s41, v148 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v2, s14, v137 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s14, v141 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s14, v145 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s14, v149 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s18, v137 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s18, v141 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s18, v145 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s18, v149 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s22, v137 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s22, v141 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s22, v145 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s22, v149 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s26, v137 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s26, v141 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s26, v145 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s26, v149 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s30, v137 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s30, v141 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s30, v145 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s30, v149 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s34, v137 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s34, v141 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s34, v145 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s34, v149 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s38, v137 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s38, v141 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s38, v145 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s38, v149 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s42, v137 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s42, v141 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s42, v145 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s42, v149 :: v_dual_add_f32 v127, v127, v254
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s95
        s_cbranch_scc0 .Llast_0
.Lchunk_1:
        // this chunk's values are in once only the next chunk's are in flight; its weights
        s_wait_loadcnt 0x9
        s_wait_kmcnt 0x0
        global_load_dword v133, v25, s[6:7]
        global_load_dword v136, v28, s[6:7]
        global_load_dword v137, v29, s[6:7]
        global_load_dword v140, v32, s[6:7]
        global_load_dword v141, v33, s[6:7]
        global_load_dword v144, v36, s[6:7]
        global_load_dword v145, v37, s[6:7]
        global_load_dword v148, v40, s[6:7]
        global_load_dword v149, v41, s[6:7]
        s_add_u32 s96, s94, 1
        s_cmp_lt_u32 s96, s95
        s_cbranch_scc0 .Lwalk_1
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[16:19], s[66:67], s92
        s_load_dwordx4 s[20:23], s[68:69], s92
        s_load_dwordx4 s[24:27], s[70:71], s92
        s_load_dwordx4 s[28:31], s[72:73], s92
        s_load_dwordx4 s[32:35], s[74:75], s92
        s_load_dwordx4 s[36:39], s[76:77], s92
        s_load_dwordx4 s[40:43], s[78:79], s92
        s_add_u32 s92, s92, 16
.Lwalk_1:
        v_and_b32 v152, v97, v152
        v_and_b32 v153, v100, v153
        v_and_b32 v156, v101, v156
        v_and_b32 v157, v104, v157
        v_and_b32 v160, v105, v160
        v_and_b32 v161, v108, v161
        v_and_b32 v164, v109, v164
        v_and_b32 v165, v112, v165
        v_and_b32 v168, v113, v168
        v_dual_mul_f32 v130, s44, v152 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s44, v156 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s44, v160 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s44, v164 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s48, v152 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s48, v156 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s48, v160 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s48, v164 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s52, v152 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s52, v156 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s52, v160 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s52, v164 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s56, v152 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s56, v156 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s56, v160 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s56, v164 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s60, v152 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s60, v156 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s60, v160 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s60, v164 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s80, v152 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s80, v156 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s80, v160 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s80, v164 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s84, v152 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s84, v156 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s84, v160 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s84, v164 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s88, v152 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s88, v156 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s88, v160 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s88, v164 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v2, s45, v153 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s45, v157 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s45, v161 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s45, v165 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s49, v153 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s49, v157 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s49, v161 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s49, v165 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s53, v153 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s53, v157 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s53, v161 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s53, v165 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s57, v153 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s57, v157 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s57, v161 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s57, v165 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s61, v153 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s61, v157 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s61, v161 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s61, v165 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s81, v153 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s81, v157 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s81, v161 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s81, v165 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s85, v153 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s85, v157 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s85, v161 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s85, v165 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s89, v153 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s89, v157 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s89, v161 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s89, v165 :: v_dual_add_f32 v127, v127, v254
        v_dual_mul_f32 v130, s46, v156 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s46, v160 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s46, v164 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s46, v168 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s50, v156 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s50, v160 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s50, v164 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s50, v168 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s54, v156 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s54, v160 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s54, v164 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s54, v168 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s58, v156 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s58, v160 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s58, v164 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s58, v168 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s62, v156 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s62, v160 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s62, v164 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s62, v168 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s82, v156 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s82, v160 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s82, v164 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s82, v168 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s86, v156 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s86, v160 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s86, v164 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s86, v168 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s90, v156 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s90, v160 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s90, v164 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s90, v168 :: v_dual_add_f32 v127, v127, v126
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s95
        s_cbranch_scc0 .Llast_1
.Lchunk_2:
        // this chunk's values are in once only the next chunk's are in flight; its weights
        s_wait_loadcnt 0x9
        s_wait_kmcnt 0x0
        global_load_dword v152, v44, s[6:7]
        global_load_dword v153, v45, s[6:7]
        global_load_dword v156, v48, s[6:7]
        global_load_dword v157, v49, s[6:7]
        global_load_dword v160, v52, s[6:7]
        global_load_dword v161, v53, s[6:7]
        global_load_dword v164, v56, s[6:7]
        global_load_dword v165, v57, s[6:7]
        global_load_dword v168, v60, s[6:7]
        s_add_u32 s96, s94, 1
        s_cmp_lt_u32 s96, s95
        s_cbranch_scc0 .Lwalk_2
        s_load_dwordx4 s[44:47], s[64:65], s92
        s_load_dwordx4 s[48:51], s[66:67], s92
        s_load_dwordx4 s[52:55], s[68:69], s92
        s_load_dwordx4 s[56:59], s[70:71], s92
        s_load_dwordx4 s[60:63], s[72:73], s92
        s_load_dwordx4 s[80:83], s[74:75], s92
        s_load_dwordx4 s[84:87], s[76:77], s92
        s_load_dwordx4 s[88:91], s[78:79], s92
        s_add_u32 s92, s92, 12
.Lwalk_2:
        v_and_b32 v169, v116, v169
        v_and_b32 v172, v117, v172
        v_and_b32 v173, v120, v173
        v_and_b32 v176, v121, v176
        v_and_b32 v177, v124, v177
        v_and_b32 v180, v125, v180
        v_and_b32 v181, v128, v181
        v_and_b32 v184, v129, v184
        v_and_b32 v185, v132, v185
        v_dual_mul_f32 v2, s13, v169 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s13, v173 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s13, v177 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s13, v181 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s17, v169 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s17, v173 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s17, v177 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s17, v181 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s21, v169 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s21, v173 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s21, v177 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s21, v181 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s25, v169 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s25, v173 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s25, v177 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s25, v181 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s29, v169 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s29, v173 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s29, v177 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s29, v181 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s33, v169 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s33, v173 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s33, v177 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s33, v181 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s37, v169 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s37, v173 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s37, v177 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s37, v181 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s41, v169 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s41, v173 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s41, v177 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s41, v181 :: v_dual_add_f32 v127, v127, v254
        v_dual_mul_f32 v130, s14, v172 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s14, v176 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s14, v180 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s14, v184 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s18, v172 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s18, v176 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s18, v180 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s18, v184 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s22, v172 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s22, v176 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s22, v180 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s22, v184 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s26, v172 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s26, v176 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s26, v180 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s26, v184 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s30, v172 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s30, v176 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s30, v180 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s30, v184 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s34, v172 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s34, v176 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s34, v180 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s34, v184 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s38, v172 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s38, v176 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s38, v180 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s38, v184 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s42, v172 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s42, v176 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s42, v180 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s42, v184 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v2, s15, v173 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s15, v177 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s15, v181 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s15, v185 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s19, v173 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s19, v177 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s19, v181 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s19, v185 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s23, v173 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s23, v177 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s23, v181 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s23, v185 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s27, v173 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s27, v177 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s27, v181 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s27, v185 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s31, v173 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s31, v177 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s31, v181 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s31, v185 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s35, v173 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s35, v177 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s35, v181 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s35, v185 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s39, v173 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s39, v177 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s39, v181 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s39, v185 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s43, v173 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s43, v177 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s43, v181 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s43, v185 :: v_dual_add_f32 v127, v127, v254
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s95
        s_cbranch_scc0 .Llast_0
.Lchunk_3:
        // this chunk's values are in once only the next chunk's are in flight; its weights
        s_wait_loadcnt 0x9
        s_wait_kmcnt 0x0
        global_load_dword v169, v61, s[6:7]
        global_load_dword v172, v64, s[6:7]
        global_load_dword v173, v65, s[6:7]
        global_load_dword v176, v68, s[6:7]
        global_load_dword v177, v69, s[6:7]
        global_load_dword v180, v72, s[6:7]
        global_load_dword v181, v73, s[6:7]
        global_load_dword v184, v76, s[6:7]
        global_load_dword v185, v77, s[6:7]
        s_add_u32 s96, s94, 3
        s_cmp_lt_u32 s96, s95
        s_cselect_b32 s96, s97, 0
        s_add_u32 s6, s6, s96
        s_addc_u32 s7, s7, 0
        s_add_u32 s96, s94, 1
        s_cmp_lt_u32 s96, s95
        s_cbranch_scc0 .Lwalk_3
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[16:19], s[66:67], s92
        s_load_dwordx4 s[20:23], s[68:69], s92
        s_load_dwordx4 s[24:27], s[70:71], s92
        s_load_dwordx4 s[28:31], s[72:73], s92
        s_load_dwordx4 s[32:35], s[74:75], s92
        s_load_dwordx4 s[36:39], s[76:77], s92
        s_load_dwordx4 s[40:43], s[78:79], s92
        s_add_u32 s92, s92, 8
.Lwalk_3:
        v_and_b32 v133, v80, v133
        v_and_b32 v136, v81, v136
        v_and_b32 v137, v84, v137
        v_and_b32 v140, v85, v140
        v_and_b32 v141, v88, v141
        v_and_b32 v144, v89, v144
        v_and_b32 v145, v92, v145
        v_and_b32 v148, v93, v148
        v_and_b32 v149, v96, v149
        v_dual_mul_f32 v130, s44, v133 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s44, v137 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s44, v141 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s44, v145 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s48, v133 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s48, v137 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s48, v141 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s48, v145 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s52, v133 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s52, v137 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s52, v141 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s52, v145 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s56, v133 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s56, v137 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s56, v141 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s56, v145 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s60, v133 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s60, v137 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s60, v141 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s60, v145 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s80, v133 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s80, v137 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s80, v141 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s80, v145 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s84, v133 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s84, v137 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s84, v141 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s84, v145 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s88, v133 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s88, v137 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s88, v141 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s88, v145 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v2, s45, v136 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s45, v140 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s45, v144 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s45, v148 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s49, v136 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s49, v140 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s49, v144 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s49, v148 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s53, v136 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s53, v140 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s53, v144 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s53, v148 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s57, v136 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s57, v140 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s57, v144 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s57, v148 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s61, v136 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s61, v140 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s61, v144 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s61, v148 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s81, v136 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s81, v140 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s81, v144 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s81, v148 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s85, v136 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s85, v140 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s85, v144 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s85, v148 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s89, v136 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s89, v140 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s89, v144 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s89, v148 :: v_dual_add_f32 v127, v127, v254
        v_dual_mul_f32 v130, s46, v137 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s46, v141 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s46, v145 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s46, v149 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s50, v137 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s50, v141 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s50, v145 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s50, v149 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s54, v137 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s54, v141 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s54, v145 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s54, v149 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s58, v137 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s58, v141 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s58, v145 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s58, v149 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s62, v137 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s62, v141 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s62, v145 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s62, v149 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s82, v137 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s82, v141 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s82, v145 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s82, v149 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s86, v137 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s86, v141 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s86, v145 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s86, v149 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s90, v137 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s90, v141 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s90, v145 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s90, v149 :: v_dual_add_f32 v127, v127, v126
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s95
        s_cbranch_scc0 .Llast_1
.Lchunk_4:
        // this chunk's values are in once only the next chunk's are in flight; its weights
        s_wait_loadcnt 0x9
        s_wait_kmcnt 0x0
        global_load_dword v133, v25, s[6:7]
        global_load_dword v136, v28, s[6:7]
        global_load_dword v137, v29, s[6:7]
        global_load_dword v140, v32, s[6:7]
        global_load_dword v141, v33, s[6:7]
        global_load_dword v144, v36, s[6:7]
        global_load_dword v145, v37, s[6:7]
        global_load_dword v148, v40, s[6:7]
        global_load_dword v149, v41, s[6:7]
        s_add_u32 s96, s94, 1
        s_cmp_lt_u32 s96, s95
        s_cbranch_scc0 .Lwalk_4
        s_load_dwordx4 s[44:47], s[64:65], s92
        s_load_dwordx4 s[48:51], s[66:67], s92
        s_load_dwordx4 s[52:55], s[68:69], s92
        s_load_dwordx4 s[56:59], s[70:71], s92
        s_load_dwordx4 s[60:63], s[72:73], s92
        s_load_dwordx4 s[80:83], s[74:75], s92
        s_load_dwordx4 s[84:87], s[76:77], s92
        s_load_dwordx4 s[88:91], s[78:79], s92
        s_add_u32 s92, s92, 16
.Lwalk_4:
        v_and_b32 v152, v97, v152
        v_and_b32 v153, v100, v153
        v_and_b32 v156, v101, v156
        v_and_b32 v157, v104, v157
        v_and_b32 v160, v105, v160
        v_and_b32 v161, v108, v161
        v_and_b32 v164, v109, v164
        v_and_b32 v165, v112, v165
        v_and_b32 v168, v113, v168
        v_dual_mul_f32 v2, s12, v152 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s12, v156 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s12, v160 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s12, v164 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s16, v152 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s16, v156 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s16, v160 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s16, v164 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s20, v152 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s20, v156 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s20, v160 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s20, v164 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s24, v152 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s24, v156 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s24, v160 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s24, v164 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s28, v152 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s28, v156 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s28, v160 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s28, v164 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s32, v152 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s32, v156 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s32, v160 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s32, v164 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s36, v152 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s36, v156 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s36, v160 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s36, v164 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s40, v152 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s40, v156 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s40, v160 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s40, v164 :: v_dual_add_f32 v127, v127, v254
        v_dual_mul_f32 v130, s13, v153 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s13, v157 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s13, v161 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s13, v165 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s17, v153 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s17, v157 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s17, v161 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s17, v165 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s21, v153 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s21, v157 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s21, v161 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s21, v165 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s25, v153 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s25, v157 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s25, v161 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s25, v165 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s29, v153 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s29, v157 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s29, v161 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s29, v165 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s33, v153 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s33, v157 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s33, v161 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s33, v165 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s37, v153 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s37, v157 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s37, v161 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s37, v165 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s41, v153 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s41, v157 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s41, v161 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s41, v165 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v2, s14, v156 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s14, v160 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s14, v164 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s14, v168 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s18, v156 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s18, v160 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s18, v164 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s18, v168 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s22, v156 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s22, v160 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s22, v164 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s22, v168 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s26, v156 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s26, v160 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s26, v164 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s26, v168 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s30, v156 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s30, v160 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s30, v164 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s30, v168 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s34, v156 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s34, v160 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s34, v164 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s34, v168 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s38, v156 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s38, v160 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s38, v164 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s38, v168 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s42, v156 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s42, v160 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s42, v164 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s42, v168 :: v_dual_add_f32 v127, v127, v254
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s95
        s_cbranch_scc0 .Llast_0
.Lchunk_5:
        // this chunk's values are in once only the next chunk's are in flight; its weights
        s_wait_loadcnt 0x9
        s_wait_kmcnt 0x0
        global_load_dword v152, v44, s[6:7]
        global_load_dword v153, v45, s[6:7]
        global_load_dword v156, v48, s[6:7]
        global_load_dword v157, v49, s[6:7]
        global_load_dword v160, v52, s[6:7]
        global_load_dword v161, v53, s[6:7]
        global_load_dword v164, v56, s[6:7]
        global_load_dword v165, v57, s[6:7]
        global_load_dword v168, v60, s[6:7]
        s_add_u32 s96, s94, 1
        s_cmp_lt_u32 s96, s95
        s_cbranch_scc0 .Lwalk_5
        s_load_dwordx4 s[12:15], s[64:65], s92
        s_load_dwordx4 s[16:19], s[66:67], s92
        s_load_dwordx4 s[20:23], s[68:69], s92
        s_load_dwordx4 s[24:27], s[70:71], s92
        s_load_dwordx4 s[28:31], s[72:73], s92
        s_load_dwordx4 s[32:35], s[74:75], s92
        s_load_dwordx4 s[36:39], s[76:77], s92
        s_load_dwordx4 s[40:43], s[78:79], s92
        s_add_u32 s92, s92, 12
.Lwalk_5:
        v_and_b32 v169, v116, v169
        v_and_b32 v172, v117, v172
        v_and_b32 v173, v120, v173
        v_and_b32 v176, v121, v176
        v_and_b32 v177, v124, v177
        v_and_b32 v180, v125, v180
        v_and_b32 v181, v128, v181
        v_and_b32 v184, v129, v184
        v_and_b32 v185, v132, v185
        v_dual_mul_f32 v130, s45, v169 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s45, v173 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s45, v177 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s45, v181 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s49, v169 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s49, v173 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s49, v177 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s49, v181 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s53, v169 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s53, v173 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s53, v177 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s53, v181 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s57, v169 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s57, v173 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s57, v177 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s57, v181 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s61, v169 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s61, v173 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s61, v177 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s61, v181 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s81, v169 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s81, v173 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s81, v177 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s81, v181 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s85, v169 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s85, v173 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s85, v177 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s85, v181 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s89, v169 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s89, v173 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s89, v177 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s89, v181 :: v_dual_add_f32 v127, v127, v126
        v_dual_mul_f32 v2, s46, v172 :: v_dual_add_f32 v3, v3, v130
        v_dual_mul_f32 v6, s46, v176 :: v_dual_add_f32 v7, v7, v134
        v_dual_mul_f32 v10, s46, v180 :: v_dual_add_f32 v11, v11, v138
        v_dual_mul_f32 v14, s46, v184 :: v_dual_add_f32 v15, v15, v142
        v_dual_mul_f32 v18, s50, v172 :: v_dual_add_f32 v19, v19, v146
        v_dual_mul_f32 v22, s50, v176 :: v_dual_add_f32 v23, v23, v150
        v_dual_mul_f32 v26, s50, v180 :: v_dual_add_f32 v27, v27, v154
        v_dual_mul_f32 v30, s50, v184 :: v_dual_add_f32 v31, v31, v158
        v_dual_mul_f32 v34, s54, v172 :: v_dual_add_f32 v35, v35, v162
        v_dual_mul_f32 v38, s54, v176 :: v_dual_add_f32 v39, v39, v166
        v_dual_mul_f32 v42, s54, v180 :: v_dual_add_f32 v43, v43, v170
        v_dual_mul_f32 v46, s54, v184 :: v_dual_add_f32 v47, v47, v174
        v_dual_mul_f32 v50, s58, v172 :: v_dual_add_f32 v51, v51, v178
        v_dual_mul_f32 v54, s58, v176 :: v_dual_add_f32 v55, v55, v182
        v_dual_mul_f32 v58, s58, v180 :: v_dual_add_f32 v59, v59, v186
        v_dual_mul_f32 v62, s58, v184 :: v_dual_add_f32 v63, v63, v190
        v_dual_mul_f32 v66, s62, v172 :: v_dual_add_f32 v67, v67, v194
        v_dual_mul_f32 v70, s62, v176 :: v_dual_add_f32 v71, v71, v198
        v_dual_mul_f32 v74, s62, v180 :: v_dual_add_f32 v75, v75, v202
        v_dual_mul_f32 v78, s62, v184 :: v_dual_add_f32 v79, v79, v206
        v_dual_mul_f32 v82, s82, v172 :: v_dual_add_f32 v83, v83, v210
        v_dual_mul_f32 v86, s82, v176 :: v_dual_add_f32 v87, v87, v214
        v_dual_mul_f32 v90, s82, v180 :: v_dual_add_f32 v91, v91, v218
        v_dual_mul_f32 v94, s82, v184 :: v_dual_add_f32 v95, v95, v222
        v_dual_mul_f32 v98, s86, v172 :: v_dual_add_f32 v99, v99, v226
        v_dual_mul_f32 v102, s86, v176 :: v_dual_add_f32 v103, v103, v230
        v_dual_mul_f32 v106, s86, v180 :: v_dual_add_f32 v107, v107, v234
        v_dual_mul_f32 v110, s86, v184 :: v_dual_add_f32 v111, v111, v238
        v_dual_mul_f32 v114, s90, v172 :: v_dual_add_f32 v115, v115, v242
        v_dual_mul_f32 v118, s90, v176 :: v_dual_add_f32 v119, v119, v246
        v_dual_mul_f32 v122, s90, v180 :: v_dual_add_f32 v123, v123, v250
        v_dual_mul_f32 v126, s90, v184 :: v_dual_add_f32 v127, v127, v254
        v_dual_mul_f32 v130, s47, v173 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v134, s47, v177 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v138, s47, v181 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v142, s47, v185 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v146, s51, v173 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v150, s51, v177 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v154, s51, v181 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v158, s51, v185 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v162, s55, v173 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v166, s55, v177 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v170, s55, v181 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v174, s55, v185 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v178, s59, v173 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v182, s59, v177 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v186, s59, v181 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v190, s59, v185 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v194, s63, v173 :: v_dual_add_f32 v67, v67, v66
        v_dual_mul_f32 v198, s63, v177 :: v_dual_add_f32 v71, v71, v70
        v_dual_mul_f32 v202, s63, v181 :: v_dual_add_f32 v75, v75, v74
        v_dual_mul_f32 v206, s63, v185 :: v_dual_add_f32 v79, v79, v78
        v_dual_mul_f32 v210, s83, v173 :: v_dual_add_f32 v83, v83, v82
        v_dual_mul_f32 v214, s83, v177 :: v_dual_add_f32 v87, v87, v86
        v_dual_mul_f32 v218, s83, v181 :: v_dual_add_f32 v91, v91, v90
        v_dual_mul_f32 v222, s83, v185 :: v_dual_add_f32 v95, v95, v94
        v_dual_mul_f32 v226, s87, v173 :: v_dual_add_f32 v99, v99, v98
        v_dual_mul_f32 v230, s87, v177 :: v_dual_add_f32 v103, v103, v102
        v_dual_mul_f32 v234, s87, v181 :: v_dual_add_f32 v107, v107, v106
        v_dual_mul_f32 v238, s87, v185 :: v_dual_add_f32 v111, v111, v110
        v_dual_mul_f32 v242, s91, v173 :: v_dual_add_f32 v115, v115, v114
        v_dual_mul_f32 v246, s91, v177 :: v_dual_add_f32 v119, v119, v118
        v_dual_mul_f32 v250, s91, v181 :: v_dual_add_f32 v123, v123, v122
        v_dual_mul_f32 v254, s91, v185 :: v_dual_add_f32 v127, v127, v126
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s95
        s_cbranch_scc1 .Lchunk_0
        // the last tap's sums: its products are the odd set after an odd chunk, the even set after an even one
.Llast_1:
        v_add_f32 v3, v3, v130
        v_add_f32 v7, v7, v134
        v_add_f32 v11, v11, v138
        v_add_f32 v15, v15, v142
        v_add_f32 v19, v19, v146
        v_add_f32 v23, v23, v150
        v_add_f32 v27, v27, v154
        v_add_f32 v31, v31, v158
        v_add_f32 v35, v35, v162
        v_add_f32 v39, v39, v166
        v_add_f32 v43, v43, v170
        v_add_f32 v47, v47, v174
        v_add_f32 v51, v51, v178
        v_add_f32 v55, v55, v182
        v_add_f32 v59, v59, v186
        v_add_f32 v63, v63, v190
        v_add_f32 v67, v67, v194
        v_add_f32 v71, v71, v198
        v_add_f32 v75, v75, v202
        v_add_f32 v79, v79, v206
        v_add_f32 v83, v83, v210
        v_add_f32 v87, v87, v214
        v_add_f32 v91, v91, v218
        v_add_f32 v95, v95, v222
        v_add_f32 v99, v99, v226
        v_add_f32 v103, v103, v230
        v_add_f32 v107, v107, v234
        v_add_f32 v111, v111, v238
        v_add_f32 v115, v115, v242
        v_add_f32 v119, v119, v246
        v_add_f32 v123, v123, v250
        v_add_f32 v127, v127, v254
        s_branch .Lwalked
.Llast_0:
        v_add_f32 v3, v3, v2
        v_add_f32 v7, v7, v6
        v_add_f32 v11, v11, v10
        v_add_f32 v15, v15, v14
        v_add_f32 v19, v19, v18
        v_add_f32 v23, v23, v22
        v_add_f32 v27, v27, v26
        v_add_f32 v31, v31, v30
        v_add_f32 v35, v35, v34
        v_add_f32 v39, v39, v38
        v_add_f32 v43, v43, v42
        v_add_f32 v47, v47, v46
        v_add_f32 v51, v51, v50
        v_add_f32 v55, v55, v54
        v_add_f32 v59, v59, v58
        v_add_f32 v63, v63, v62
        v_add_f32 v67, v67, v66
        v_add_f32 v71, v71, v70
        v_add_f32 v75, v75, v74
        v_add_f32 v79, v79, v78
        v_add_f32 v83, v83, v82
        v_add_f32 v87, v87, v86
        v_add_f32 v91, v91, v90
        v_add_f32 v95, v95, v94
        v_add_f32 v99, v99, v98
        v_add_f32 v103, v103, v102
        v_add_f32 v107, v107, v106
        v_add_f32 v111, v111, v110
        v_add_f32 v115, v115, v114
        v_add_f32 v119, v119, v118
        v_add_f32 v123, v123, v122
        v_add_f32 v127, v127, v126
.Lwalked:
        // every read ahead has landed before its register is used again
        s_wait_loadcnt 0x0
        // the epilogue's words again: dst, bias, M, Ho, Wo and the flags
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x34
        s_load_dwordx2 s[14:15], s[0:1], 0x50
        s_load_dword s37, s[0:1], 0x84
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // the bias, after the whole sum, as the reference adds it
        s_bitcmp1_b32 s37, 1
        s_cbranch_scc0 .Lunbiased
        s_add_u32 s96, s98, 0
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s40, s[10:11], s96
        s_add_u32 s96, s98, 1
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s41, s[10:11], s96
        s_add_u32 s96, s98, 2
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s42, s[10:11], s96
        s_add_u32 s96, s98, 3
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s43, s[10:11], s96
        s_add_u32 s96, s98, 4
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s44, s[10:11], s96
        s_add_u32 s96, s98, 5
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s45, s[10:11], s96
        s_add_u32 s96, s98, 6
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s46, s[10:11], s96
        s_add_u32 s96, s98, 7
        s_min_u32 s96, s96, s100
        s_lshl_b32 s96, s96, 2
        s_load_dword s47, s[10:11], s96
        s_wait_kmcnt 0x0
        v_add_f32 v3, s40, v3
        v_add_f32 v7, s40, v7
        v_add_f32 v11, s40, v11
        v_add_f32 v15, s40, v15
        v_add_f32 v19, s41, v19
        v_add_f32 v23, s41, v23
        v_add_f32 v27, s41, v27
        v_add_f32 v31, s41, v31
        v_add_f32 v35, s42, v35
        v_add_f32 v39, s42, v39
        v_add_f32 v43, s42, v43
        v_add_f32 v47, s42, v47
        v_add_f32 v51, s43, v51
        v_add_f32 v55, s43, v55
        v_add_f32 v59, s43, v59
        v_add_f32 v63, s43, v63
        v_add_f32 v67, s44, v67
        v_add_f32 v71, s44, v71
        v_add_f32 v75, s44, v75
        v_add_f32 v79, s44, v79
        v_add_f32 v83, s45, v83
        v_add_f32 v87, s45, v87
        v_add_f32 v91, s45, v91
        v_add_f32 v95, s45, v95
        v_add_f32 v99, s46, v99
        v_add_f32 v103, s46, v103
        v_add_f32 v107, s46, v107
        v_add_f32 v111, s46, v111
        v_add_f32 v115, s47, v115
        v_add_f32 v119, s47, v119
        v_add_f32 v123, s47, v123
        v_add_f32 v127, s47, v127
.Lunbiased:
        // fusion F1: the Relu select on every output
        s_bitcmp1_b32 s37, 0
        s_cbranch_scc0 .Lunrectified
        v_cmp_nge_f32 vcc_lo, 0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 0, v11, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 0, v15, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 0, v19, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, 0, v27, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, 0, v31, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, 0, v35, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v39
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, 0, v43, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, 0, v51, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, 0, v55, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, 0, v59, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, 0, v63, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 0, v71, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 0, v75, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 0, v79, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 0, v83, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 0, v87, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 0, v91, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 0, v95, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 0, v99, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 0, v103, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0, v107, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0, v111, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 0, v115, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 0, v119, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 0, v123, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 0, v127, vcc_lo
.Lunrectified:
        // the tail: the chain's operations on every output, their operands the tile's scalars
        s_bitcmp1_b32 s37, 6
        s_cbranch_scc0 .Lafter_done
        s_load_dwordx4 s[48:51], s[0:1], 0x90
        s_load_dwordx2 s[54:55], s[0:1], 0xa0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
.Lafter_operation:
        s_and_b32 s51, s48, 15
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s51, 5
        s_cbranch_scc1 .Lafter_unary
        s_load_dwordx2 s[52:53], s[54:55], 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_add_u32 s54, s54, 8
        s_addc_u32 s55, s55, 0
        s_and_b32 s56, s48, 16
        s_wait_alu 0xfffe
        s_lshr_b32 s56, s56, 2
        s_add_u32 s96, s98, 0
        s_min_u32 s96, s96, s100
        s_wait_alu 0xfffe
        s_mul_i32 s96, s96, s56
        s_load_dword s40, s[52:53], s96
        s_add_u32 s96, s98, 1
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s56
        s_load_dword s41, s[52:53], s96
        s_add_u32 s96, s98, 2
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s56
        s_load_dword s42, s[52:53], s96
        s_add_u32 s96, s98, 3
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s56
        s_load_dword s43, s[52:53], s96
        s_add_u32 s96, s98, 4
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s56
        s_load_dword s44, s[52:53], s96
        s_add_u32 s96, s98, 5
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s56
        s_load_dword s45, s[52:53], s96
        s_add_u32 s96, s98, 6
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s56
        s_load_dword s46, s[52:53], s96
        s_add_u32 s96, s98, 7
        s_min_u32 s96, s96, s100
        s_mul_i32 s96, s96, s56
        s_load_dword s47, s[52:53], s96
        s_wait_kmcnt 0x0
        s_cmp_eq_u32 s51, 2
        s_cbranch_scc1 .Lafter_mul
        s_cmp_eq_u32 s51, 3
        s_cbranch_scc1 .Lafter_add_right
        s_cmp_eq_u32 s51, 4
        s_cbranch_scc1 .Lafter_mul_right
        v_mov_b32 v128, s40
        v_add_f32 v3, v3, v128
        v_add_f32 v7, v7, v128
        v_add_f32 v11, v11, v128
        v_add_f32 v15, v15, v128
        v_mov_b32 v128, s41
        v_add_f32 v19, v19, v128
        v_add_f32 v23, v23, v128
        v_add_f32 v27, v27, v128
        v_add_f32 v31, v31, v128
        v_mov_b32 v128, s42
        v_add_f32 v35, v35, v128
        v_add_f32 v39, v39, v128
        v_add_f32 v43, v43, v128
        v_add_f32 v47, v47, v128
        v_mov_b32 v128, s43
        v_add_f32 v51, v51, v128
        v_add_f32 v55, v55, v128
        v_add_f32 v59, v59, v128
        v_add_f32 v63, v63, v128
        v_mov_b32 v128, s44
        v_add_f32 v67, v67, v128
        v_add_f32 v71, v71, v128
        v_add_f32 v75, v75, v128
        v_add_f32 v79, v79, v128
        v_mov_b32 v128, s45
        v_add_f32 v83, v83, v128
        v_add_f32 v87, v87, v128
        v_add_f32 v91, v91, v128
        v_add_f32 v95, v95, v128
        v_mov_b32 v128, s46
        v_add_f32 v99, v99, v128
        v_add_f32 v103, v103, v128
        v_add_f32 v107, v107, v128
        v_add_f32 v111, v111, v128
        v_mov_b32 v128, s47
        v_add_f32 v115, v115, v128
        v_add_f32 v119, v119, v128
        v_add_f32 v123, v123, v128
        v_add_f32 v127, v127, v128
        s_branch .Lafter_next
.Lafter_mul:
        v_mov_b32 v128, s40
        v_mul_f32 v3, v3, v128
        v_mul_f32 v7, v7, v128
        v_mul_f32 v11, v11, v128
        v_mul_f32 v15, v15, v128
        v_mov_b32 v128, s41
        v_mul_f32 v19, v19, v128
        v_mul_f32 v23, v23, v128
        v_mul_f32 v27, v27, v128
        v_mul_f32 v31, v31, v128
        v_mov_b32 v128, s42
        v_mul_f32 v35, v35, v128
        v_mul_f32 v39, v39, v128
        v_mul_f32 v43, v43, v128
        v_mul_f32 v47, v47, v128
        v_mov_b32 v128, s43
        v_mul_f32 v51, v51, v128
        v_mul_f32 v55, v55, v128
        v_mul_f32 v59, v59, v128
        v_mul_f32 v63, v63, v128
        v_mov_b32 v128, s44
        v_mul_f32 v67, v67, v128
        v_mul_f32 v71, v71, v128
        v_mul_f32 v75, v75, v128
        v_mul_f32 v79, v79, v128
        v_mov_b32 v128, s45
        v_mul_f32 v83, v83, v128
        v_mul_f32 v87, v87, v128
        v_mul_f32 v91, v91, v128
        v_mul_f32 v95, v95, v128
        v_mov_b32 v128, s46
        v_mul_f32 v99, v99, v128
        v_mul_f32 v103, v103, v128
        v_mul_f32 v107, v107, v128
        v_mul_f32 v111, v111, v128
        v_mov_b32 v128, s47
        v_mul_f32 v115, v115, v128
        v_mul_f32 v119, v119, v128
        v_mul_f32 v123, v123, v128
        v_mul_f32 v127, v127, v128
        s_branch .Lafter_next
.Lafter_add_right:
        v_add_f32 v3, s40, v3
        v_add_f32 v7, s40, v7
        v_add_f32 v11, s40, v11
        v_add_f32 v15, s40, v15
        v_add_f32 v19, s41, v19
        v_add_f32 v23, s41, v23
        v_add_f32 v27, s41, v27
        v_add_f32 v31, s41, v31
        v_add_f32 v35, s42, v35
        v_add_f32 v39, s42, v39
        v_add_f32 v43, s42, v43
        v_add_f32 v47, s42, v47
        v_add_f32 v51, s43, v51
        v_add_f32 v55, s43, v55
        v_add_f32 v59, s43, v59
        v_add_f32 v63, s43, v63
        v_add_f32 v67, s44, v67
        v_add_f32 v71, s44, v71
        v_add_f32 v75, s44, v75
        v_add_f32 v79, s44, v79
        v_add_f32 v83, s45, v83
        v_add_f32 v87, s45, v87
        v_add_f32 v91, s45, v91
        v_add_f32 v95, s45, v95
        v_add_f32 v99, s46, v99
        v_add_f32 v103, s46, v103
        v_add_f32 v107, s46, v107
        v_add_f32 v111, s46, v111
        v_add_f32 v115, s47, v115
        v_add_f32 v119, s47, v119
        v_add_f32 v123, s47, v123
        v_add_f32 v127, s47, v127
        s_branch .Lafter_next
.Lafter_mul_right:
        v_mul_f32 v3, s40, v3
        v_mul_f32 v7, s40, v7
        v_mul_f32 v11, s40, v11
        v_mul_f32 v15, s40, v15
        v_mul_f32 v19, s41, v19
        v_mul_f32 v23, s41, v23
        v_mul_f32 v27, s41, v27
        v_mul_f32 v31, s41, v31
        v_mul_f32 v35, s42, v35
        v_mul_f32 v39, s42, v39
        v_mul_f32 v43, s42, v43
        v_mul_f32 v47, s42, v47
        v_mul_f32 v51, s43, v51
        v_mul_f32 v55, s43, v55
        v_mul_f32 v59, s43, v59
        v_mul_f32 v63, s43, v63
        v_mul_f32 v67, s44, v67
        v_mul_f32 v71, s44, v71
        v_mul_f32 v75, s44, v75
        v_mul_f32 v79, s44, v79
        v_mul_f32 v83, s45, v83
        v_mul_f32 v87, s45, v87
        v_mul_f32 v91, s45, v91
        v_mul_f32 v95, s45, v95
        v_mul_f32 v99, s46, v99
        v_mul_f32 v103, s46, v103
        v_mul_f32 v107, s46, v107
        v_mul_f32 v111, s46, v111
        v_mul_f32 v115, s47, v115
        v_mul_f32 v119, s47, v119
        v_mul_f32 v123, s47, v123
        v_mul_f32 v127, s47, v127
        s_branch .Lafter_next
.Lafter_unary:
        s_cmp_eq_u32 s51, 6
        s_cbranch_scc1 .Lafter_hardsigmoid
        s_cmp_eq_u32 s51, 9
        s_cbranch_scc1 .Lafter_sigmoid
        s_cmp_eq_u32 s51, 7
        s_cbranch_scc1 .Lafter_hardswish
        s_cmp_eq_u32 s51, 8
        s_cbranch_scc1 .Lafter_hardswish_swapped
        v_cmp_nge_f32 vcc_lo, 0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 0, v11, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 0, v15, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 0, v19, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, 0, v27, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, 0, v31, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, 0, v35, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v39
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, 0, v43, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, 0, v51, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, 0, v55, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, 0, v59, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, 0, v63, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 0, v71, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 0, v75, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 0, v79, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 0, v83, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 0, v87, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 0, v91, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 0, v95, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 0, v99, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 0, v103, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0, v107, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0, v111, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 0, v115, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 0, v119, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 0, v123, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 0, v127, vcc_lo
        s_branch .Lafter_next
.Lafter_hardsigmoid:
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v3, s49, v3
        v_add_f32 v3, s50, v3
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 1.0, v3, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v3
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, 0, v3, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v7, s49, v7
        v_add_f32 v7, s50, v7
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 1.0, v7, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, 0, v7, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v11, s49, v11
        v_add_f32 v11, s50, v11
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 1.0, v11, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, 0, v11, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v15, s49, v15
        v_add_f32 v15, s50, v15
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 1.0, v15, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v15
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, 0, v15, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v19, s49, v19
        v_add_f32 v19, s50, v19
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 1.0, v19, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v19
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, 0, v19, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v23, s49, v23
        v_add_f32 v23, s50, v23
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 1.0, v23, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v23
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, 0, v23, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v27, s49, v27
        v_add_f32 v27, s50, v27
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, 1.0, v27, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v27
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, 0, v27, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v31, s49, v31
        v_add_f32 v31, s50, v31
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, 1.0, v31, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v31
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, 0, v31, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v35, s49, v35
        v_add_f32 v35, s50, v35
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, 1.0, v35, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, 0, v35, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v39, s49, v39
        v_add_f32 v39, s50, v39
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v39
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 1.0, v39, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v39
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v43, s49, v43
        v_add_f32 v43, s50, v43
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, 1.0, v43, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v43
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, 0, v43, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v47, s49, v47
        v_add_f32 v47, s50, v47
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 1.0, v47, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v47
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, 0, v47, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v51, s49, v51
        v_add_f32 v51, s50, v51
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, 1.0, v51, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v51
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, 0, v51, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v55, s49, v55
        v_add_f32 v55, s50, v55
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, 1.0, v55, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v55
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, 0, v55, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v59, s49, v59
        v_add_f32 v59, s50, v59
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, 1.0, v59, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v59
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, 0, v59, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v63, s49, v63
        v_add_f32 v63, s50, v63
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, 1.0, v63, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, 0, v63, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v67, s49, v67
        v_add_f32 v67, s50, v67
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 1.0, v67, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v67
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v71, s49, v71
        v_add_f32 v71, s50, v71
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 1.0, v71, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v71
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, 0, v71, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v75, s49, v75
        v_add_f32 v75, s50, v75
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 1.0, v75, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v75
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, 0, v75, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v79, s49, v79
        v_add_f32 v79, s50, v79
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 1.0, v79, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v79
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, 0, v79, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v83, s49, v83
        v_add_f32 v83, s50, v83
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 1.0, v83, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v83
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, 0, v83, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v87, s49, v87
        v_add_f32 v87, s50, v87
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 1.0, v87, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v87
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, 0, v87, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v91, s49, v91
        v_add_f32 v91, s50, v91
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 1.0, v91, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v91
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, 0, v91, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v95, s49, v95
        v_add_f32 v95, s50, v95
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 1.0, v95, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v95
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, 0, v95, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v99, s49, v99
        v_add_f32 v99, s50, v99
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 1.0, v99, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v99
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, 0, v99, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v103, s49, v103
        v_add_f32 v103, s50, v103
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 1.0, v103, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v103
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, 0, v103, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v107, s49, v107
        v_add_f32 v107, s50, v107
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 1.0, v107, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v107
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, 0, v107, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v111, s49, v111
        v_add_f32 v111, s50, v111
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 1.0, v111, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v111
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, 0, v111, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v115, s49, v115
        v_add_f32 v115, s50, v115
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 1.0, v115, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v115
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, 0, v115, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v119, s49, v119
        v_add_f32 v119, s50, v119
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 1.0, v119, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v119
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, 0, v119, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v123, s49, v123
        v_add_f32 v123, s50, v123
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 1.0, v123, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v123
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, 0, v123, vcc_lo
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v127, s49, v127
        v_add_f32 v127, s50, v127
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 1.0, v127, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v127
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, 0, v127, vcc_lo
        s_branch .Lafter_next
.Lafter_sigmoid:
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v3
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v3, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v3, v3, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v7
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v7, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v11
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v11, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v11, v11, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v15
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v15, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v15, v15, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v19
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v19, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v19, v19, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v23
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v23, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v23, v23, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v27
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v27, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v27, v27, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v31
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v31, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v31, v31, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v35
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v35, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v35, v35, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v39
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v39, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, v39, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v43
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v43, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v43, v43, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v47
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v47, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v47, v47, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v51
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v51, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v51, v51, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v55
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v55, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v55, v55, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v59
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v59, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v59, v59, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v63
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v63, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v63, v63, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v67
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v67, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, v67, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v71
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v71, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v71, v71, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v75
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v75, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v75, v75, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v79
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v79, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v79, v79, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v83
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v83, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v83, v83, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v87
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v87, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v87, v87, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v91
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v91, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v91, v91, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v95
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v95, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v95, v95, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v99
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v99, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v99, v99, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v103
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v103, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v103, v103, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v107
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v107, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v107, v107, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v111
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v111, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v111, v111, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v115
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v115, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v115, v115, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v119
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v119, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v119, v119, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v123
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v123, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v123, v123, v128, vcc_lo
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v127
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v127, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v127, v127, v128, vcc_lo
        s_branch .Lafter_next
.Lafter_hardswish:
        v_mov_b32 v129, v3
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v3, v3, v129
        v_mov_b32 v129, v7
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v7, v7, v129
        v_mov_b32 v129, v11
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v11, v11, v129
        v_mov_b32 v129, v15
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v15, v15, v129
        v_mov_b32 v129, v19
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v19, v19, v129
        v_mov_b32 v129, v23
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v23, v23, v129
        v_mov_b32 v129, v27
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v27, v27, v129
        v_mov_b32 v129, v31
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v31, v31, v129
        v_mov_b32 v129, v35
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v35, v35, v129
        v_mov_b32 v129, v39
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v39, v39, v129
        v_mov_b32 v129, v43
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v43, v43, v129
        v_mov_b32 v129, v47
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v47, v47, v129
        v_mov_b32 v129, v51
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v51, v51, v129
        v_mov_b32 v129, v55
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v55, v55, v129
        v_mov_b32 v129, v59
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v59, v59, v129
        v_mov_b32 v129, v63
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v63, v63, v129
        v_mov_b32 v129, v67
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v67, v67, v129
        v_mov_b32 v129, v71
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v71, v71, v129
        v_mov_b32 v129, v75
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v75, v75, v129
        v_mov_b32 v129, v79
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v79, v79, v129
        v_mov_b32 v129, v83
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v83, v83, v129
        v_mov_b32 v129, v87
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v87, v87, v129
        v_mov_b32 v129, v91
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v91, v91, v129
        v_mov_b32 v129, v95
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v95, v95, v129
        v_mov_b32 v129, v99
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v99, v99, v129
        v_mov_b32 v129, v103
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v103, v103, v129
        v_mov_b32 v129, v107
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v107, v107, v129
        v_mov_b32 v129, v111
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v111, v111, v129
        v_mov_b32 v129, v115
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v115, v115, v129
        v_mov_b32 v129, v119
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v119, v119, v129
        v_mov_b32 v129, v123
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v123, v123, v129
        v_mov_b32 v129, v127
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v127, v127, v129
        s_branch .Lafter_next
.Lafter_hardswish_swapped:
        v_mov_b32 v129, v3
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v3, v129, v3
        v_mov_b32 v129, v7
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v7, v129, v7
        v_mov_b32 v129, v11
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v11, v129, v11
        v_mov_b32 v129, v15
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v15, v129, v15
        v_mov_b32 v129, v19
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v19, v129, v19
        v_mov_b32 v129, v23
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v23, v129, v23
        v_mov_b32 v129, v27
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v27, v129, v27
        v_mov_b32 v129, v31
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v31, v129, v31
        v_mov_b32 v129, v35
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v35, v129, v35
        v_mov_b32 v129, v39
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v39, v129, v39
        v_mov_b32 v129, v43
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v43, v129, v43
        v_mov_b32 v129, v47
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v47, v129, v47
        v_mov_b32 v129, v51
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v51, v129, v51
        v_mov_b32 v129, v55
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v55, v129, v55
        v_mov_b32 v129, v59
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v59, v129, v59
        v_mov_b32 v129, v63
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v63, v129, v63
        v_mov_b32 v129, v67
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v67, v129, v67
        v_mov_b32 v129, v71
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v71, v129, v71
        v_mov_b32 v129, v75
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v75, v129, v75
        v_mov_b32 v129, v79
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v79, v129, v79
        v_mov_b32 v129, v83
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v83, v129, v83
        v_mov_b32 v129, v87
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v87, v129, v87
        v_mov_b32 v129, v91
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v91, v129, v91
        v_mov_b32 v129, v95
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v95, v129, v95
        v_mov_b32 v129, v99
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v99, v129, v99
        v_mov_b32 v129, v103
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v103, v129, v103
        v_mov_b32 v129, v107
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v107, v129, v107
        v_mov_b32 v129, v111
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v111, v129, v111
        v_mov_b32 v129, v115
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v115, v129, v115
        v_mov_b32 v129, v119
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v119, v129, v119
        v_mov_b32 v129, v123
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v123, v129, v123
        v_mov_b32 v129, v127
        // hardsigmoid: v = (alpha * x) + beta, each rounded
        v_mul_f32 v129, s49, v129
        v_add_f32 v129, s50, v129
        // t = v <= 1 ? v : 1 (a NaN fails the compare and becomes 1)
        v_cmp_ge_f32 vcc_lo, 1.0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 1.0, v129, vcc_lo
        // y = t > 0 ? t : +0
        v_cmp_lt_f32 vcc_lo, 0, v129
        s_wait_alu 0xfffd
        v_cndmask_b32 v129, 0, v129, vcc_lo
        v_mul_f32 v127, v129, v127
.Lafter_next:
        s_lshr_b32 s48, s48, 5
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s48, 0
        s_cbranch_scc1 .Lafter_operation
.Lafter_done:
        // the SiLU epilogue: x * sigmoid(x), the chain's Sigmoid and Mul on the same value
        s_bitcmp1_b32 s37, 4
        s_cbranch_scc0 .Lstore
        s_bitcmp1_b32 s37, 5
        s_cselect_b32 s101, -1, 0
        v_mov_b32 v137, v3
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v3, v137, s101
        v_cndmask_b32 v129, v137, v3, s101
        v_mul_f32 v3, v128, v129
        v_mov_b32 v137, v7
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v7, v137, s101
        v_cndmask_b32 v129, v137, v7, s101
        v_mul_f32 v7, v128, v129
        v_mov_b32 v137, v11
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v11, v137, s101
        v_cndmask_b32 v129, v137, v11, s101
        v_mul_f32 v11, v128, v129
        v_mov_b32 v137, v15
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v15, v137, s101
        v_cndmask_b32 v129, v137, v15, s101
        v_mul_f32 v15, v128, v129
        v_mov_b32 v137, v19
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v19, v137, s101
        v_cndmask_b32 v129, v137, v19, s101
        v_mul_f32 v19, v128, v129
        v_mov_b32 v137, v23
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v23, v137, s101
        v_cndmask_b32 v129, v137, v23, s101
        v_mul_f32 v23, v128, v129
        v_mov_b32 v137, v27
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v27, v137, s101
        v_cndmask_b32 v129, v137, v27, s101
        v_mul_f32 v27, v128, v129
        v_mov_b32 v137, v31
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v31, v137, s101
        v_cndmask_b32 v129, v137, v31, s101
        v_mul_f32 v31, v128, v129
        v_mov_b32 v137, v35
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v35, v137, s101
        v_cndmask_b32 v129, v137, v35, s101
        v_mul_f32 v35, v128, v129
        v_mov_b32 v137, v39
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v39, v137, s101
        v_cndmask_b32 v129, v137, v39, s101
        v_mul_f32 v39, v128, v129
        v_mov_b32 v137, v43
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v43, v137, s101
        v_cndmask_b32 v129, v137, v43, s101
        v_mul_f32 v43, v128, v129
        v_mov_b32 v137, v47
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v47, v137, s101
        v_cndmask_b32 v129, v137, v47, s101
        v_mul_f32 v47, v128, v129
        v_mov_b32 v137, v51
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v51, v137, s101
        v_cndmask_b32 v129, v137, v51, s101
        v_mul_f32 v51, v128, v129
        v_mov_b32 v137, v55
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v55, v137, s101
        v_cndmask_b32 v129, v137, v55, s101
        v_mul_f32 v55, v128, v129
        v_mov_b32 v137, v59
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v59, v137, s101
        v_cndmask_b32 v129, v137, v59, s101
        v_mul_f32 v59, v128, v129
        v_mov_b32 v137, v63
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v63, v137, s101
        v_cndmask_b32 v129, v137, v63, s101
        v_mul_f32 v63, v128, v129
        v_mov_b32 v137, v67
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v67, v137, s101
        v_cndmask_b32 v129, v137, v67, s101
        v_mul_f32 v67, v128, v129
        v_mov_b32 v137, v71
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v71, v137, s101
        v_cndmask_b32 v129, v137, v71, s101
        v_mul_f32 v71, v128, v129
        v_mov_b32 v137, v75
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v75, v137, s101
        v_cndmask_b32 v129, v137, v75, s101
        v_mul_f32 v75, v128, v129
        v_mov_b32 v137, v79
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v79, v137, s101
        v_cndmask_b32 v129, v137, v79, s101
        v_mul_f32 v79, v128, v129
        v_mov_b32 v137, v83
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v83, v137, s101
        v_cndmask_b32 v129, v137, v83, s101
        v_mul_f32 v83, v128, v129
        v_mov_b32 v137, v87
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v87, v137, s101
        v_cndmask_b32 v129, v137, v87, s101
        v_mul_f32 v87, v128, v129
        v_mov_b32 v137, v91
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v91, v137, s101
        v_cndmask_b32 v129, v137, v91, s101
        v_mul_f32 v91, v128, v129
        v_mov_b32 v137, v95
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v95, v137, s101
        v_cndmask_b32 v129, v137, v95, s101
        v_mul_f32 v95, v128, v129
        v_mov_b32 v137, v99
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v99, v137, s101
        v_cndmask_b32 v129, v137, v99, s101
        v_mul_f32 v99, v128, v129
        v_mov_b32 v137, v103
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v103, v137, s101
        v_cndmask_b32 v129, v137, v103, s101
        v_mul_f32 v103, v128, v129
        v_mov_b32 v137, v107
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v107, v137, s101
        v_cndmask_b32 v129, v137, v107, s101
        v_mul_f32 v107, v128, v129
        v_mov_b32 v137, v111
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v111, v137, s101
        v_cndmask_b32 v129, v137, v111, s101
        v_mul_f32 v111, v128, v129
        v_mov_b32 v137, v115
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v115, v137, s101
        v_cndmask_b32 v129, v137, v115, s101
        v_mul_f32 v115, v128, v129
        v_mov_b32 v137, v119
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v119, v137, s101
        v_cndmask_b32 v129, v137, v119, s101
        v_mul_f32 v119, v128, v129
        v_mov_b32 v137, v123
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v123, v137, s101
        v_cndmask_b32 v129, v137, v123, s101
        v_mul_f32 v123, v128, v129
        v_mov_b32 v137, v127
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v128, 0x80000000, v137
        v_mov_b32 v129, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        v_mov_b32 v129, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v128
        s_wait_alu 0xfffd
        v_cndmask_b32 v128, v128, v129, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v129, 0xfffff000, v128
        v_sub_f32 v130, v128, v129
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v131, 0x3fb8a000, v129
        v_mul_f32 v132, 0x39a3b296, v130
        v_fmac_f32 v132, 0x3fb8a000, v130
        v_fmac_f32 v132, 0x39a3b296, v129
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v133, v131
        v_sub_f32 v131, v131, v133
        v_add_f32 v131, v131, v132
        v_exp_f32 v134, v131
        s_nop 1
        v_cvt_i32_f32 v133, v133
        v_ldexp_f32 v134, v134, v133
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v135, 1.0, v134
        v_rcp_f32 v136, v135
        s_nop 1
        v_fma_f32 v128, -v135, v136, 1.0
        v_fma_f32 v137, v128, v136, v136
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v128, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v134
        s_wait_alu 0xfffd
        v_cndmask_b32 v137, v137, v128, vcc_lo
        v_cndmask_b32 v128, v127, v137, s101
        v_cndmask_b32 v129, v137, v127, s101
        v_mul_f32 v127, v128, v129
.Lstore:
        // dst moves to this batch's first output channel of the tile; a channel further is Ho * Wo * 4 bytes; the tile's real channels
        s_mul_i32 s17, s14, s15
        s_wait_alu 0xfffe
        s_lshl_b32 s18, s17, 2
        s_mul_i32 s19, s99, s12
        s_wait_alu 0xfffe
        s_add_u32 s19, s19, s98
        s_wait_alu 0xfffe
        s_mul_i32 s19, s19, s18
        s_wait_alu 0xfffe
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        s_sub_u32 s16, s12, s98
        // a row of whole quads stores each channel's quad at once; a ragged row its whole quads so and its last lane pixel by pixel (a store of four words lies on a word's boundary, as the loads of two do)
        s_and_b32 s19, s15, 3
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s19, 0
        s_cbranch_scc1 .Lragged
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v3
        v_mov_b32 v141, v7
        v_mov_b32 v142, v11
        v_mov_b32 v143, v15
        global_store_dwordx4 v21, v[140:143], s[4:5]
        v_add_nc_u32 v21, s18, v21
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v19
        v_mov_b32 v141, v23
        v_mov_b32 v142, v27
        v_mov_b32 v143, v31
        global_store_dwordx4 v21, v[140:143], s[4:5]
        v_add_nc_u32 v21, s18, v21
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v35
        v_mov_b32 v141, v39
        v_mov_b32 v142, v43
        v_mov_b32 v143, v47
        global_store_dwordx4 v21, v[140:143], s[4:5]
        v_add_nc_u32 v21, s18, v21
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v51
        v_mov_b32 v141, v55
        v_mov_b32 v142, v59
        v_mov_b32 v143, v63
        global_store_dwordx4 v21, v[140:143], s[4:5]
        v_add_nc_u32 v21, s18, v21
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v67
        v_mov_b32 v141, v71
        v_mov_b32 v142, v75
        v_mov_b32 v143, v79
        global_store_dwordx4 v21, v[140:143], s[4:5]
        v_add_nc_u32 v21, s18, v21
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v83
        v_mov_b32 v141, v87
        v_mov_b32 v142, v91
        v_mov_b32 v143, v95
        global_store_dwordx4 v21, v[140:143], s[4:5]
        v_add_nc_u32 v21, s18, v21
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v99
        v_mov_b32 v141, v103
        v_mov_b32 v142, v107
        v_mov_b32 v143, v111
        global_store_dwordx4 v21, v[140:143], s[4:5]
        v_add_nc_u32 v21, s18, v21
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Ldone
        v_mov_b32 v140, v115
        v_mov_b32 v141, v119
        v_mov_b32 v142, v123
        v_mov_b32 v143, v127
        global_store_dwordx4 v21, v[140:143], s[4:5]
        s_branch .Ldone
.Lragged:
        // a lane whose quad lies whole in the row stores it as one run of bytes; the row's last lane pixel by pixel
        s_mov_b32 s19, exec_lo
        v_cmp_lt_u32 vcc_lo, 3, v20
        s_wait_alu 0xfffe
        s_and_b32 exec_lo, s19, vcc_lo
        s_cbranch_scc0 .Lragged_rest
        v_mov_b32 v24, v21
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v3
        v_mov_b32 v141, v7
        v_mov_b32 v142, v11
        v_mov_b32 v143, v15
        global_store_dwordx4 v24, v[140:143], s[4:5]
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v19
        v_mov_b32 v141, v23
        v_mov_b32 v142, v27
        v_mov_b32 v143, v31
        global_store_dwordx4 v24, v[140:143], s[4:5]
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v35
        v_mov_b32 v141, v39
        v_mov_b32 v142, v43
        v_mov_b32 v143, v47
        global_store_dwordx4 v24, v[140:143], s[4:5]
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v51
        v_mov_b32 v141, v55
        v_mov_b32 v142, v59
        v_mov_b32 v143, v63
        global_store_dwordx4 v24, v[140:143], s[4:5]
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v67
        v_mov_b32 v141, v71
        v_mov_b32 v142, v75
        v_mov_b32 v143, v79
        global_store_dwordx4 v24, v[140:143], s[4:5]
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v83
        v_mov_b32 v141, v87
        v_mov_b32 v142, v91
        v_mov_b32 v143, v95
        global_store_dwordx4 v24, v[140:143], s[4:5]
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v99
        v_mov_b32 v141, v103
        v_mov_b32 v142, v107
        v_mov_b32 v143, v111
        global_store_dwordx4 v24, v[140:143], s[4:5]
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lragged_rest
        v_mov_b32 v140, v115
        v_mov_b32 v141, v119
        v_mov_b32 v142, v123
        v_mov_b32 v143, v127
        global_store_dwordx4 v24, v[140:143], s[4:5]
.Lragged_rest:
        // the compare answers the lanes of exec alone: every lane of the wave again
        s_mov_b32 exec_lo, s19
        v_cmp_ge_u32 vcc_lo, 3, v20
        s_and_b32 s17, s19, vcc_lo
        s_cbranch_scc0 .Ldone
        v_cmp_lt_u32 vcc_lo, 0, v20
        s_wait_alu 0xfffe
        s_and_b32 exec_lo, s17, vcc_lo
        s_cbranch_scc0 .Lragged_0
        v_mov_b32 v24, v21
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v3, s[4:5] offset:0
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v19, s[4:5] offset:0
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v35, s[4:5] offset:0
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v51, s[4:5] offset:0
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v67, s[4:5] offset:0
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v83, s[4:5] offset:0
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v99, s[4:5] offset:0
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lragged_0
        global_store_dword v24, v115, s[4:5] offset:0
.Lragged_0:
        v_cmp_lt_u32 vcc_lo, 1, v20
        s_and_b32 exec_lo, s17, vcc_lo
        s_cbranch_scc0 .Lragged_1
        v_mov_b32 v24, v21
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v7, s[4:5] offset:4
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v23, s[4:5] offset:4
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v39, s[4:5] offset:4
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v55, s[4:5] offset:4
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v71, s[4:5] offset:4
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v87, s[4:5] offset:4
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v103, s[4:5] offset:4
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lragged_1
        global_store_dword v24, v119, s[4:5] offset:4
.Lragged_1:
        v_cmp_lt_u32 vcc_lo, 2, v20
        s_and_b32 exec_lo, s17, vcc_lo
        s_cbranch_scc0 .Lragged_2
        v_mov_b32 v24, v21
        s_cmp_le_u32 s16, 0
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v11, s[4:5] offset:8
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 1
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v27, s[4:5] offset:8
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 2
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v43, s[4:5] offset:8
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 3
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v59, s[4:5] offset:8
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 4
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v75, s[4:5] offset:8
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 5
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v91, s[4:5] offset:8
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 6
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v107, s[4:5] offset:8
        v_add_nc_u32 v24, s18, v24
        s_cmp_le_u32 s16, 7
        s_cbranch_scc1 .Lragged_2
        global_store_dword v24, v123, s[4:5] offset:8
.Lragged_2:
.Ldone:
        s_endpgm
