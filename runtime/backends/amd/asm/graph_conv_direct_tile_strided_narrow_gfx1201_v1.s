// =============================================================================
// File: graph_conv_direct_tile_strided_narrow_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11, group one, 3x3, stride 2, dilation one, NCHW f32: a wave is 4 output channels by 128 output pixels, four pixels of a row and all the channels a lane; a chunk is a kernel row of an input channel, its three taps' weights in scalars and its window columns read from the tensor two chunks ahead with the padding read as +0; input channels, kernel rows and kernel columns ascending with one rounded product and one rounded sum a term (dual-issue pairs), then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_direct_tile_strided_narrow_gfx1201_v1.s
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
        s_mul_i32 s98, s41, 4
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
        s_mov_b32 s94, 0
        s_mov_b32 s92, 0
        // every accumulator from +0; the products a first tap's pairs add are +0 too
        v_mov_b32 v3, 0
        v_mov_b32 v66, 0
        v_mov_b32 v7, 0
        v_mov_b32 v70, 0
        v_mov_b32 v11, 0
        v_mov_b32 v74, 0
        v_mov_b32 v15, 0
        v_mov_b32 v78, 0
        v_mov_b32 v19, 0
        v_mov_b32 v82, 0
        v_mov_b32 v23, 0
        v_mov_b32 v86, 0
        v_mov_b32 v27, 0
        v_mov_b32 v90, 0
        v_mov_b32 v31, 0
        v_mov_b32 v94, 0
        v_mov_b32 v35, 0
        v_mov_b32 v98, 0
        v_mov_b32 v39, 0
        v_mov_b32 v102, 0
        v_mov_b32 v43, 0
        v_mov_b32 v106, 0
        v_mov_b32 v47, 0
        v_mov_b32 v110, 0
        v_mov_b32 v51, 0
        v_mov_b32 v114, 0
        v_mov_b32 v55, 0
        v_mov_b32 v118, 0
        v_mov_b32 v59, 0
        v_mov_b32 v122, 0
        v_mov_b32 v63, 0
        v_mov_b32 v126, 0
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
        v_dual_mul_f32 v2, s12, v133 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s12, v137 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s12, v141 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s12, v145 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s16, v133 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s16, v137 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s16, v141 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s16, v145 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s20, v133 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s20, v137 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s20, v141 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s20, v145 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s24, v133 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s24, v137 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s24, v141 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s24, v145 :: v_dual_add_f32 v63, v63, v126
        v_dual_mul_f32 v66, s13, v136 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s13, v140 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s13, v144 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s13, v148 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s17, v136 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s17, v140 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s17, v144 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s17, v148 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s21, v136 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s21, v140 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s21, v144 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s21, v148 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s25, v136 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s25, v140 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s25, v144 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s25, v148 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v2, s14, v137 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s14, v141 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s14, v145 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s14, v149 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s18, v137 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s18, v141 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s18, v145 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s18, v149 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s22, v137 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s22, v141 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s22, v145 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s22, v149 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s26, v137 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s26, v141 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s26, v145 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s26, v149 :: v_dual_add_f32 v63, v63, v126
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
        v_dual_mul_f32 v66, s44, v152 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s44, v156 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s44, v160 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s44, v164 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s48, v152 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s48, v156 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s48, v160 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s48, v164 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s52, v152 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s52, v156 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s52, v160 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s52, v164 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s56, v152 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s56, v156 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s56, v160 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s56, v164 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v2, s45, v153 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s45, v157 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s45, v161 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s45, v165 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s49, v153 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s49, v157 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s49, v161 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s49, v165 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s53, v153 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s53, v157 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s53, v161 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s53, v165 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s57, v153 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s57, v157 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s57, v161 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s57, v165 :: v_dual_add_f32 v63, v63, v126
        v_dual_mul_f32 v66, s46, v156 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s46, v160 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s46, v164 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s46, v168 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s50, v156 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s50, v160 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s50, v164 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s50, v168 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s54, v156 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s54, v160 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s54, v164 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s54, v168 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s58, v156 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s58, v160 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s58, v164 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s58, v168 :: v_dual_add_f32 v63, v63, v62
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
        v_dual_mul_f32 v2, s13, v169 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s13, v173 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s13, v177 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s13, v181 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s17, v169 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s17, v173 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s17, v177 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s17, v181 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s21, v169 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s21, v173 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s21, v177 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s21, v181 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s25, v169 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s25, v173 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s25, v177 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s25, v181 :: v_dual_add_f32 v63, v63, v126
        v_dual_mul_f32 v66, s14, v172 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s14, v176 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s14, v180 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s14, v184 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s18, v172 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s18, v176 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s18, v180 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s18, v184 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s22, v172 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s22, v176 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s22, v180 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s22, v184 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s26, v172 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s26, v176 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s26, v180 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s26, v184 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v2, s15, v173 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s15, v177 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s15, v181 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s15, v185 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s19, v173 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s19, v177 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s19, v181 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s19, v185 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s23, v173 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s23, v177 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s23, v181 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s23, v185 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s27, v173 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s27, v177 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s27, v181 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s27, v185 :: v_dual_add_f32 v63, v63, v126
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
        v_dual_mul_f32 v66, s44, v133 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s44, v137 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s44, v141 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s44, v145 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s48, v133 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s48, v137 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s48, v141 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s48, v145 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s52, v133 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s52, v137 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s52, v141 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s52, v145 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s56, v133 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s56, v137 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s56, v141 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s56, v145 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v2, s45, v136 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s45, v140 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s45, v144 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s45, v148 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s49, v136 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s49, v140 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s49, v144 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s49, v148 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s53, v136 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s53, v140 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s53, v144 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s53, v148 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s57, v136 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s57, v140 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s57, v144 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s57, v148 :: v_dual_add_f32 v63, v63, v126
        v_dual_mul_f32 v66, s46, v137 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s46, v141 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s46, v145 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s46, v149 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s50, v137 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s50, v141 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s50, v145 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s50, v149 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s54, v137 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s54, v141 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s54, v145 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s54, v149 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s58, v137 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s58, v141 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s58, v145 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s58, v149 :: v_dual_add_f32 v63, v63, v62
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
        v_dual_mul_f32 v2, s12, v152 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s12, v156 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s12, v160 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s12, v164 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s16, v152 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s16, v156 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s16, v160 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s16, v164 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s20, v152 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s20, v156 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s20, v160 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s20, v164 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s24, v152 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s24, v156 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s24, v160 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s24, v164 :: v_dual_add_f32 v63, v63, v126
        v_dual_mul_f32 v66, s13, v153 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s13, v157 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s13, v161 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s13, v165 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s17, v153 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s17, v157 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s17, v161 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s17, v165 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s21, v153 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s21, v157 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s21, v161 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s21, v165 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s25, v153 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s25, v157 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s25, v161 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s25, v165 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v2, s14, v156 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s14, v160 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s14, v164 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s14, v168 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s18, v156 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s18, v160 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s18, v164 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s18, v168 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s22, v156 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s22, v160 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s22, v164 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s22, v168 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s26, v156 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s26, v160 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s26, v164 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s26, v168 :: v_dual_add_f32 v63, v63, v126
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
        v_dual_mul_f32 v66, s45, v169 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s45, v173 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s45, v177 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s45, v181 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s49, v169 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s49, v173 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s49, v177 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s49, v181 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s53, v169 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s53, v173 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s53, v177 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s53, v181 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s57, v169 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s57, v173 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s57, v177 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s57, v181 :: v_dual_add_f32 v63, v63, v62
        v_dual_mul_f32 v2, s46, v172 :: v_dual_add_f32 v3, v3, v66
        v_dual_mul_f32 v6, s46, v176 :: v_dual_add_f32 v7, v7, v70
        v_dual_mul_f32 v10, s46, v180 :: v_dual_add_f32 v11, v11, v74
        v_dual_mul_f32 v14, s46, v184 :: v_dual_add_f32 v15, v15, v78
        v_dual_mul_f32 v18, s50, v172 :: v_dual_add_f32 v19, v19, v82
        v_dual_mul_f32 v22, s50, v176 :: v_dual_add_f32 v23, v23, v86
        v_dual_mul_f32 v26, s50, v180 :: v_dual_add_f32 v27, v27, v90
        v_dual_mul_f32 v30, s50, v184 :: v_dual_add_f32 v31, v31, v94
        v_dual_mul_f32 v34, s54, v172 :: v_dual_add_f32 v35, v35, v98
        v_dual_mul_f32 v38, s54, v176 :: v_dual_add_f32 v39, v39, v102
        v_dual_mul_f32 v42, s54, v180 :: v_dual_add_f32 v43, v43, v106
        v_dual_mul_f32 v46, s54, v184 :: v_dual_add_f32 v47, v47, v110
        v_dual_mul_f32 v50, s58, v172 :: v_dual_add_f32 v51, v51, v114
        v_dual_mul_f32 v54, s58, v176 :: v_dual_add_f32 v55, v55, v118
        v_dual_mul_f32 v58, s58, v180 :: v_dual_add_f32 v59, v59, v122
        v_dual_mul_f32 v62, s58, v184 :: v_dual_add_f32 v63, v63, v126
        v_dual_mul_f32 v66, s47, v173 :: v_dual_add_f32 v3, v3, v2
        v_dual_mul_f32 v70, s47, v177 :: v_dual_add_f32 v7, v7, v6
        v_dual_mul_f32 v74, s47, v181 :: v_dual_add_f32 v11, v11, v10
        v_dual_mul_f32 v78, s47, v185 :: v_dual_add_f32 v15, v15, v14
        v_dual_mul_f32 v82, s51, v173 :: v_dual_add_f32 v19, v19, v18
        v_dual_mul_f32 v86, s51, v177 :: v_dual_add_f32 v23, v23, v22
        v_dual_mul_f32 v90, s51, v181 :: v_dual_add_f32 v27, v27, v26
        v_dual_mul_f32 v94, s51, v185 :: v_dual_add_f32 v31, v31, v30
        v_dual_mul_f32 v98, s55, v173 :: v_dual_add_f32 v35, v35, v34
        v_dual_mul_f32 v102, s55, v177 :: v_dual_add_f32 v39, v39, v38
        v_dual_mul_f32 v106, s55, v181 :: v_dual_add_f32 v43, v43, v42
        v_dual_mul_f32 v110, s55, v185 :: v_dual_add_f32 v47, v47, v46
        v_dual_mul_f32 v114, s59, v173 :: v_dual_add_f32 v51, v51, v50
        v_dual_mul_f32 v118, s59, v177 :: v_dual_add_f32 v55, v55, v54
        v_dual_mul_f32 v122, s59, v181 :: v_dual_add_f32 v59, v59, v58
        v_dual_mul_f32 v126, s59, v185 :: v_dual_add_f32 v63, v63, v62
        s_add_u32 s94, s94, 1
        s_cmp_lt_u32 s94, s95
        s_cbranch_scc1 .Lchunk_0
        // the last tap's sums: its products are the odd set after an odd chunk, the even set after an even one
.Llast_1:
        v_add_f32 v3, v3, v66
        v_add_f32 v7, v7, v70
        v_add_f32 v11, v11, v74
        v_add_f32 v15, v15, v78
        v_add_f32 v19, v19, v82
        v_add_f32 v23, v23, v86
        v_add_f32 v27, v27, v90
        v_add_f32 v31, v31, v94
        v_add_f32 v35, v35, v98
        v_add_f32 v39, v39, v102
        v_add_f32 v43, v43, v106
        v_add_f32 v47, v47, v110
        v_add_f32 v51, v51, v114
        v_add_f32 v55, v55, v118
        v_add_f32 v59, v59, v122
        v_add_f32 v63, v63, v126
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
.Lragged_2:
.Ldone:
        s_endpgm
