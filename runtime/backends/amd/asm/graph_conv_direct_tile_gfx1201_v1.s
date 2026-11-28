// =============================================================================
// File: graph_conv_direct_tile_gfx1201_v1.s
// Description: Project-owned gfx1201 tensor-graph Conv-11, group one, 3x3, stride one, dilation one, NCHW f32: a wave is eight output channels by 128 output pixels, four pixels of a row and all eight channels a lane, the weights of an input channel in scalars, the window of three rows by six columns loaded once an input channel with the padding read as +0, input channels, kernel rows and kernel columns ascending with one rounded product and one rounded sum a term, then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj graph_conv_direct_tile_gfx1201_v1.s
// =============================================================================

        .text
        // the 144-byte block (see graph_conv.rs): s4.. dst, x, w, bias, C, H, W, C/g, M/g, M, kh, kw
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
        // s30 = the tile's first output channel, s31 = the batch
        s_mul_i32 s30, s41, 8
        s_mov_b32 s31, s40
        // the quad this lane writes: q = block * 32 + lane, valid below Ho * quads a row
        s_add_u32 s43, s25, 3
        s_lshr_b32 s43, s43, 2
        s_mul_i32 s42, s24, s43
        s_mul_i32 s44, s39, 32
        v_add_nc_u32 v37, s44, v0
        v_cmp_gt_u32 vcc_lo, s42, v37
        s_and_saveexec_b32 s44, vcc_lo
        s_cbranch_execz .Ldone
        // oh = q / quads, ow = (q - oh * quads) * 4; p0 = oh * Wo + ow; the window's first row and column, signed
        v_lshlrev_b32 v38, 1, v37
        v_mul_hi_u32 v38, v38, s26
        v_lshrrev_b32 v38, s27, v38
        v_mul_lo_u32 v39, v38, s43
        v_sub_nc_u32 v39, v37, v39
        v_lshlrev_b32 v39, 2, v39
        v_mul_lo_u32 v37, v38, s25
        v_add_nc_u32 v37, v37, v39
        // v63 = how many pixels of the quad lie inside the row: Wo - ow
        v_sub_nc_u32 v63, s25, v39
        v_subrev_nc_u32 v38, s22, v38
        v_subrev_nc_u32 v39, s23, v39
        s_sub_u32 s45, s13, 1
        s_sub_u32 s46, s14, 1
        // each window position: its clamped offset in the plane, in bytes, and its mask (+0 outside)
        v_add_nc_u32 v58, 0, v38
        v_med3_i32 v60, 0, s45, v58
        v_cmp_gt_u32 s47, s13, v58
        v_add_nc_u32 v59, 0, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v19, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v1, 2, v62
        v_add_nc_u32 v59, 1, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v20, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v2, 2, v62
        v_add_nc_u32 v59, 2, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v21, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v3, 2, v62
        v_add_nc_u32 v59, 3, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v22, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v4, 2, v62
        v_add_nc_u32 v59, 4, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v23, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v5, 2, v62
        v_add_nc_u32 v59, 5, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v24, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v6, 2, v62
        v_add_nc_u32 v58, 1, v38
        v_med3_i32 v60, 0, s45, v58
        v_cmp_gt_u32 s47, s13, v58
        v_add_nc_u32 v59, 0, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v25, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v7, 2, v62
        v_add_nc_u32 v59, 1, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v26, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v8, 2, v62
        v_add_nc_u32 v59, 2, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v27, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v9, 2, v62
        v_add_nc_u32 v59, 3, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v28, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v10, 2, v62
        v_add_nc_u32 v59, 4, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v29, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v11, 2, v62
        v_add_nc_u32 v59, 5, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v30, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v12, 2, v62
        v_add_nc_u32 v58, 2, v38
        v_med3_i32 v60, 0, s45, v58
        v_cmp_gt_u32 s47, s13, v58
        v_add_nc_u32 v59, 0, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v31, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v13, 2, v62
        v_add_nc_u32 v59, 1, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v32, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v14, 2, v62
        v_add_nc_u32 v59, 2, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v33, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v15, 2, v62
        v_add_nc_u32 v59, 3, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v34, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v16, 2, v62
        v_add_nc_u32 v59, 4, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v35, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v17, 2, v62
        v_add_nc_u32 v59, 5, v39
        v_med3_i32 v61, 0, s46, v59
        v_cmp_gt_u32 vcc_lo, s14, v59
        s_and_b32 vcc_lo, vcc_lo, s47
        v_cndmask_b32 v36, 0, -1, vcc_lo
        v_mul_lo_u32 v62, v60, s14
        v_add_nc_u32 v62, v62, v61
        v_lshlrev_b32 v18, 2, v62
        // x moves to this batch's first input plane; the plane's bytes
        s_mul_i32 s47, s13, s14
        s_lshl_b32 s10, s47, 2
        s_mul_i32 s48, s31, s12
        s_mul_i32 s48, s48, s10
        s_add_u32 s6, s6, s48
        s_addc_u32 s7, s7, 0
        // the input channels to walk (s12 is about to hold the first filter pointer)
        s_mov_b32 s5, s12
        // each channel's filter pointer: w + (first + t) * C * 9 * 4
        s_mul_i32 s49, s12, 36
        s_mul_i32 s48, s30, s49
        s_add_u32 s8, s8, s48
        s_addc_u32 s9, s9, 0
        s_mov_b32 s12, s8
        s_mov_b32 s13, s9
        s_add_u32 s14, s12, s49
        s_addc_u32 s15, s13, 0
        s_add_u32 s16, s14, s49
        s_addc_u32 s17, s15, 0
        s_add_u32 s18, s16, s49
        s_addc_u32 s19, s17, 0
        s_add_u32 s20, s18, s49
        s_addc_u32 s21, s19, 0
        s_add_u32 s22, s20, s49
        s_addc_u32 s23, s21, 0
        s_add_u32 s24, s22, s49
        s_addc_u32 s25, s23, 0
        s_add_u32 s26, s24, s49
        s_addc_u32 s27, s25, 0
        s_mov_b32 s4, 0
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
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        // input channels ascending
.Lchannel:
        s_load_dwordx8 s[32:39], s[12:13], 0x0
        s_load_dword s96, s[12:13], 0x20
        s_load_dwordx8 s[40:47], s[14:15], 0x0
        s_load_dword s97, s[14:15], 0x20
        s_load_dwordx8 s[48:55], s[16:17], 0x0
        s_load_dword s98, s[16:17], 0x20
        s_load_dwordx8 s[56:63], s[18:19], 0x0
        s_load_dword s99, s[18:19], 0x20
        s_load_dwordx8 s[64:71], s[20:21], 0x0
        s_load_dword s100, s[20:21], 0x20
        s_load_dwordx8 s[72:79], s[22:23], 0x0
        s_load_dword s101, s[22:23], 0x20
        s_load_dwordx8 s[80:87], s[24:25], 0x0
        s_load_dword s102, s[24:25], 0x20
        s_load_dwordx8 s[88:95], s[26:27], 0x0
        s_load_dword s103, s[26:27], 0x20
        global_load_dword v40, v1, s[6:7]
        global_load_dword v41, v2, s[6:7]
        global_load_dword v42, v3, s[6:7]
        global_load_dword v43, v4, s[6:7]
        global_load_dword v44, v5, s[6:7]
        global_load_dword v45, v6, s[6:7]
        global_load_dword v46, v7, s[6:7]
        global_load_dword v47, v8, s[6:7]
        global_load_dword v48, v9, s[6:7]
        global_load_dword v49, v10, s[6:7]
        global_load_dword v50, v11, s[6:7]
        global_load_dword v51, v12, s[6:7]
        global_load_dword v52, v13, s[6:7]
        global_load_dword v53, v14, s[6:7]
        global_load_dword v54, v15, s[6:7]
        global_load_dword v55, v16, s[6:7]
        global_load_dword v56, v17, s[6:7]
        global_load_dword v57, v18, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_and_b32 v40, v19, v40
        v_and_b32 v41, v20, v41
        v_and_b32 v42, v21, v42
        v_and_b32 v43, v22, v43
        v_and_b32 v44, v23, v44
        v_and_b32 v45, v24, v45
        v_and_b32 v46, v25, v46
        v_and_b32 v47, v26, v47
        v_and_b32 v48, v27, v48
        v_and_b32 v49, v28, v49
        v_and_b32 v50, v29, v50
        v_and_b32 v51, v30, v51
        v_and_b32 v52, v31, v52
        v_and_b32 v53, v32, v53
        v_and_b32 v54, v33, v54
        v_and_b32 v55, v34, v55
        v_and_b32 v56, v35, v56
        v_and_b32 v57, v36, v57
        // kernel rows, then kernel columns: every output takes w * x, then the sum
        v_mul_f32 v96, s32, v40
        v_mul_f32 v97, s32, v41
        v_mul_f32 v98, s32, v42
        v_mul_f32 v99, s32, v43
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s40, v40
        v_mul_f32 v97, s40, v41
        v_mul_f32 v98, s40, v42
        v_mul_f32 v99, s40, v43
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s48, v40
        v_mul_f32 v97, s48, v41
        v_mul_f32 v98, s48, v42
        v_mul_f32 v99, s48, v43
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s56, v40
        v_mul_f32 v97, s56, v41
        v_mul_f32 v98, s56, v42
        v_mul_f32 v99, s56, v43
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s64, v40
        v_mul_f32 v97, s64, v41
        v_mul_f32 v98, s64, v42
        v_mul_f32 v99, s64, v43
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s72, v40
        v_mul_f32 v97, s72, v41
        v_mul_f32 v98, s72, v42
        v_mul_f32 v99, s72, v43
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s80, v40
        v_mul_f32 v97, s80, v41
        v_mul_f32 v98, s80, v42
        v_mul_f32 v99, s80, v43
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s88, v40
        v_mul_f32 v97, s88, v41
        v_mul_f32 v98, s88, v42
        v_mul_f32 v99, s88, v43
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s33, v41
        v_mul_f32 v97, s33, v42
        v_mul_f32 v98, s33, v43
        v_mul_f32 v99, s33, v44
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s41, v41
        v_mul_f32 v97, s41, v42
        v_mul_f32 v98, s41, v43
        v_mul_f32 v99, s41, v44
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s49, v41
        v_mul_f32 v97, s49, v42
        v_mul_f32 v98, s49, v43
        v_mul_f32 v99, s49, v44
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s57, v41
        v_mul_f32 v97, s57, v42
        v_mul_f32 v98, s57, v43
        v_mul_f32 v99, s57, v44
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s65, v41
        v_mul_f32 v97, s65, v42
        v_mul_f32 v98, s65, v43
        v_mul_f32 v99, s65, v44
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s73, v41
        v_mul_f32 v97, s73, v42
        v_mul_f32 v98, s73, v43
        v_mul_f32 v99, s73, v44
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s81, v41
        v_mul_f32 v97, s81, v42
        v_mul_f32 v98, s81, v43
        v_mul_f32 v99, s81, v44
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s89, v41
        v_mul_f32 v97, s89, v42
        v_mul_f32 v98, s89, v43
        v_mul_f32 v99, s89, v44
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s34, v42
        v_mul_f32 v97, s34, v43
        v_mul_f32 v98, s34, v44
        v_mul_f32 v99, s34, v45
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s42, v42
        v_mul_f32 v97, s42, v43
        v_mul_f32 v98, s42, v44
        v_mul_f32 v99, s42, v45
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s50, v42
        v_mul_f32 v97, s50, v43
        v_mul_f32 v98, s50, v44
        v_mul_f32 v99, s50, v45
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s58, v42
        v_mul_f32 v97, s58, v43
        v_mul_f32 v98, s58, v44
        v_mul_f32 v99, s58, v45
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s66, v42
        v_mul_f32 v97, s66, v43
        v_mul_f32 v98, s66, v44
        v_mul_f32 v99, s66, v45
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s74, v42
        v_mul_f32 v97, s74, v43
        v_mul_f32 v98, s74, v44
        v_mul_f32 v99, s74, v45
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s82, v42
        v_mul_f32 v97, s82, v43
        v_mul_f32 v98, s82, v44
        v_mul_f32 v99, s82, v45
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s90, v42
        v_mul_f32 v97, s90, v43
        v_mul_f32 v98, s90, v44
        v_mul_f32 v99, s90, v45
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s35, v46
        v_mul_f32 v97, s35, v47
        v_mul_f32 v98, s35, v48
        v_mul_f32 v99, s35, v49
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s43, v46
        v_mul_f32 v97, s43, v47
        v_mul_f32 v98, s43, v48
        v_mul_f32 v99, s43, v49
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s51, v46
        v_mul_f32 v97, s51, v47
        v_mul_f32 v98, s51, v48
        v_mul_f32 v99, s51, v49
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s59, v46
        v_mul_f32 v97, s59, v47
        v_mul_f32 v98, s59, v48
        v_mul_f32 v99, s59, v49
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s67, v46
        v_mul_f32 v97, s67, v47
        v_mul_f32 v98, s67, v48
        v_mul_f32 v99, s67, v49
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s75, v46
        v_mul_f32 v97, s75, v47
        v_mul_f32 v98, s75, v48
        v_mul_f32 v99, s75, v49
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s83, v46
        v_mul_f32 v97, s83, v47
        v_mul_f32 v98, s83, v48
        v_mul_f32 v99, s83, v49
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s91, v46
        v_mul_f32 v97, s91, v47
        v_mul_f32 v98, s91, v48
        v_mul_f32 v99, s91, v49
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s36, v47
        v_mul_f32 v97, s36, v48
        v_mul_f32 v98, s36, v49
        v_mul_f32 v99, s36, v50
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s44, v47
        v_mul_f32 v97, s44, v48
        v_mul_f32 v98, s44, v49
        v_mul_f32 v99, s44, v50
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s52, v47
        v_mul_f32 v97, s52, v48
        v_mul_f32 v98, s52, v49
        v_mul_f32 v99, s52, v50
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s60, v47
        v_mul_f32 v97, s60, v48
        v_mul_f32 v98, s60, v49
        v_mul_f32 v99, s60, v50
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s68, v47
        v_mul_f32 v97, s68, v48
        v_mul_f32 v98, s68, v49
        v_mul_f32 v99, s68, v50
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s76, v47
        v_mul_f32 v97, s76, v48
        v_mul_f32 v98, s76, v49
        v_mul_f32 v99, s76, v50
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s84, v47
        v_mul_f32 v97, s84, v48
        v_mul_f32 v98, s84, v49
        v_mul_f32 v99, s84, v50
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s92, v47
        v_mul_f32 v97, s92, v48
        v_mul_f32 v98, s92, v49
        v_mul_f32 v99, s92, v50
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s37, v48
        v_mul_f32 v97, s37, v49
        v_mul_f32 v98, s37, v50
        v_mul_f32 v99, s37, v51
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s45, v48
        v_mul_f32 v97, s45, v49
        v_mul_f32 v98, s45, v50
        v_mul_f32 v99, s45, v51
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s53, v48
        v_mul_f32 v97, s53, v49
        v_mul_f32 v98, s53, v50
        v_mul_f32 v99, s53, v51
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s61, v48
        v_mul_f32 v97, s61, v49
        v_mul_f32 v98, s61, v50
        v_mul_f32 v99, s61, v51
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s69, v48
        v_mul_f32 v97, s69, v49
        v_mul_f32 v98, s69, v50
        v_mul_f32 v99, s69, v51
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s77, v48
        v_mul_f32 v97, s77, v49
        v_mul_f32 v98, s77, v50
        v_mul_f32 v99, s77, v51
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s85, v48
        v_mul_f32 v97, s85, v49
        v_mul_f32 v98, s85, v50
        v_mul_f32 v99, s85, v51
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s93, v48
        v_mul_f32 v97, s93, v49
        v_mul_f32 v98, s93, v50
        v_mul_f32 v99, s93, v51
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s38, v52
        v_mul_f32 v97, s38, v53
        v_mul_f32 v98, s38, v54
        v_mul_f32 v99, s38, v55
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s46, v52
        v_mul_f32 v97, s46, v53
        v_mul_f32 v98, s46, v54
        v_mul_f32 v99, s46, v55
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s54, v52
        v_mul_f32 v97, s54, v53
        v_mul_f32 v98, s54, v54
        v_mul_f32 v99, s54, v55
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s62, v52
        v_mul_f32 v97, s62, v53
        v_mul_f32 v98, s62, v54
        v_mul_f32 v99, s62, v55
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s70, v52
        v_mul_f32 v97, s70, v53
        v_mul_f32 v98, s70, v54
        v_mul_f32 v99, s70, v55
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s78, v52
        v_mul_f32 v97, s78, v53
        v_mul_f32 v98, s78, v54
        v_mul_f32 v99, s78, v55
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s86, v52
        v_mul_f32 v97, s86, v53
        v_mul_f32 v98, s86, v54
        v_mul_f32 v99, s86, v55
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s94, v52
        v_mul_f32 v97, s94, v53
        v_mul_f32 v98, s94, v54
        v_mul_f32 v99, s94, v55
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s39, v53
        v_mul_f32 v97, s39, v54
        v_mul_f32 v98, s39, v55
        v_mul_f32 v99, s39, v56
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s47, v53
        v_mul_f32 v97, s47, v54
        v_mul_f32 v98, s47, v55
        v_mul_f32 v99, s47, v56
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s55, v53
        v_mul_f32 v97, s55, v54
        v_mul_f32 v98, s55, v55
        v_mul_f32 v99, s55, v56
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s63, v53
        v_mul_f32 v97, s63, v54
        v_mul_f32 v98, s63, v55
        v_mul_f32 v99, s63, v56
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s71, v53
        v_mul_f32 v97, s71, v54
        v_mul_f32 v98, s71, v55
        v_mul_f32 v99, s71, v56
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s79, v53
        v_mul_f32 v97, s79, v54
        v_mul_f32 v98, s79, v55
        v_mul_f32 v99, s79, v56
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s87, v53
        v_mul_f32 v97, s87, v54
        v_mul_f32 v98, s87, v55
        v_mul_f32 v99, s87, v56
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s95, v53
        v_mul_f32 v97, s95, v54
        v_mul_f32 v98, s95, v55
        v_mul_f32 v99, s95, v56
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        v_mul_f32 v96, s96, v54
        v_mul_f32 v97, s96, v55
        v_mul_f32 v98, s96, v56
        v_mul_f32 v99, s96, v57
        v_add_f32 v64, v64, v96
        v_add_f32 v65, v65, v97
        v_add_f32 v66, v66, v98
        v_add_f32 v67, v67, v99
        v_mul_f32 v96, s97, v54
        v_mul_f32 v97, s97, v55
        v_mul_f32 v98, s97, v56
        v_mul_f32 v99, s97, v57
        v_add_f32 v68, v68, v96
        v_add_f32 v69, v69, v97
        v_add_f32 v70, v70, v98
        v_add_f32 v71, v71, v99
        v_mul_f32 v96, s98, v54
        v_mul_f32 v97, s98, v55
        v_mul_f32 v98, s98, v56
        v_mul_f32 v99, s98, v57
        v_add_f32 v72, v72, v96
        v_add_f32 v73, v73, v97
        v_add_f32 v74, v74, v98
        v_add_f32 v75, v75, v99
        v_mul_f32 v96, s99, v54
        v_mul_f32 v97, s99, v55
        v_mul_f32 v98, s99, v56
        v_mul_f32 v99, s99, v57
        v_add_f32 v76, v76, v96
        v_add_f32 v77, v77, v97
        v_add_f32 v78, v78, v98
        v_add_f32 v79, v79, v99
        v_mul_f32 v96, s100, v54
        v_mul_f32 v97, s100, v55
        v_mul_f32 v98, s100, v56
        v_mul_f32 v99, s100, v57
        v_add_f32 v80, v80, v96
        v_add_f32 v81, v81, v97
        v_add_f32 v82, v82, v98
        v_add_f32 v83, v83, v99
        v_mul_f32 v96, s101, v54
        v_mul_f32 v97, s101, v55
        v_mul_f32 v98, s101, v56
        v_mul_f32 v99, s101, v57
        v_add_f32 v84, v84, v96
        v_add_f32 v85, v85, v97
        v_add_f32 v86, v86, v98
        v_add_f32 v87, v87, v99
        v_mul_f32 v96, s102, v54
        v_mul_f32 v97, s102, v55
        v_mul_f32 v98, s102, v56
        v_mul_f32 v99, s102, v57
        v_add_f32 v88, v88, v96
        v_add_f32 v89, v89, v97
        v_add_f32 v90, v90, v98
        v_add_f32 v91, v91, v99
        v_mul_f32 v96, s103, v54
        v_mul_f32 v97, s103, v55
        v_mul_f32 v98, s103, v56
        v_mul_f32 v99, s103, v57
        v_add_f32 v92, v92, v96
        v_add_f32 v93, v93, v97
        v_add_f32 v94, v94, v98
        v_add_f32 v95, v95, v99
        s_add_u32 s6, s6, s10
        s_addc_u32 s7, s7, 0
        s_add_u32 s12, s12, 36
        s_addc_u32 s13, s13, 0
        s_add_u32 s14, s14, 36
        s_addc_u32 s15, s15, 0
        s_add_u32 s16, s16, 36
        s_addc_u32 s17, s17, 0
        s_add_u32 s18, s18, 36
        s_addc_u32 s19, s19, 0
        s_add_u32 s20, s20, 36
        s_addc_u32 s21, s21, 0
        s_add_u32 s22, s22, 36
        s_addc_u32 s23, s23, 0
        s_add_u32 s24, s24, 36
        s_addc_u32 s25, s25, 0
        s_add_u32 s26, s26, 36
        s_addc_u32 s27, s27, 0
        s_add_u32 s4, s4, 1
        s_cmp_lt_u32 s4, s5
        s_cbranch_scc1 .Lchannel
        // the epilogue's words again: dst, bias, M, Ho, Wo and the flags
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x34
        s_load_dwordx2 s[14:15], s[0:1], 0x50
        s_load_dword s37, s[0:1], 0x84
        s_wait_kmcnt 0x0
        // the bias, after the whole sum, as the reference adds it
        s_bitcmp1_b32 s37, 1
        s_cbranch_scc0 .Lunbiased
        s_lshl_b32 s16, s30, 2
        s_add_u32 s10, s10, s16
        s_addc_u32 s11, s11, 0
        s_load_dwordx8 s[40:47], s[10:11], 0x0
        s_wait_kmcnt 0x0
        v_add_f32 v64, s40, v64
        v_add_f32 v65, s40, v65
        v_add_f32 v66, s40, v66
        v_add_f32 v67, s40, v67
        v_add_f32 v68, s41, v68
        v_add_f32 v69, s41, v69
        v_add_f32 v70, s41, v70
        v_add_f32 v71, s41, v71
        v_add_f32 v72, s42, v72
        v_add_f32 v73, s42, v73
        v_add_f32 v74, s42, v74
        v_add_f32 v75, s42, v75
        v_add_f32 v76, s43, v76
        v_add_f32 v77, s43, v77
        v_add_f32 v78, s43, v78
        v_add_f32 v79, s43, v79
        v_add_f32 v80, s44, v80
        v_add_f32 v81, s44, v81
        v_add_f32 v82, s44, v82
        v_add_f32 v83, s44, v83
        v_add_f32 v84, s45, v84
        v_add_f32 v85, s45, v85
        v_add_f32 v86, s45, v86
        v_add_f32 v87, s45, v87
        v_add_f32 v88, s46, v88
        v_add_f32 v89, s46, v89
        v_add_f32 v90, s46, v90
        v_add_f32 v91, s46, v91
        v_add_f32 v92, s47, v92
        v_add_f32 v93, s47, v93
        v_add_f32 v94, s47, v94
        v_add_f32 v95, s47, v95
.Lunbiased:
        // fusion F1: the Relu select on every output
        s_bitcmp1_b32 s37, 0
        s_cbranch_scc0 .Lunrectified
        v_cmp_nge_f32 vcc_lo, 0, v64
        v_cndmask_b32 v64, 0, v64, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v65
        v_cndmask_b32 v65, 0, v65, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v66
        v_cndmask_b32 v66, 0, v66, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v67
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v68
        v_cndmask_b32 v68, 0, v68, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v69
        v_cndmask_b32 v69, 0, v69, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v70
        v_cndmask_b32 v70, 0, v70, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v71
        v_cndmask_b32 v71, 0, v71, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v72
        v_cndmask_b32 v72, 0, v72, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v73
        v_cndmask_b32 v73, 0, v73, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v74
        v_cndmask_b32 v74, 0, v74, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v75
        v_cndmask_b32 v75, 0, v75, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v76
        v_cndmask_b32 v76, 0, v76, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v77
        v_cndmask_b32 v77, 0, v77, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v78
        v_cndmask_b32 v78, 0, v78, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v79
        v_cndmask_b32 v79, 0, v79, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v80
        v_cndmask_b32 v80, 0, v80, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v81
        v_cndmask_b32 v81, 0, v81, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v82
        v_cndmask_b32 v82, 0, v82, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v83
        v_cndmask_b32 v83, 0, v83, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v84
        v_cndmask_b32 v84, 0, v84, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v85
        v_cndmask_b32 v85, 0, v85, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v86
        v_cndmask_b32 v86, 0, v86, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v87
        v_cndmask_b32 v87, 0, v87, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v88
        v_cndmask_b32 v88, 0, v88, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v89
        v_cndmask_b32 v89, 0, v89, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v90
        v_cndmask_b32 v90, 0, v90, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v91
        v_cndmask_b32 v91, 0, v91, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v92
        v_cndmask_b32 v92, 0, v92, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v93
        v_cndmask_b32 v93, 0, v93, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v94
        v_cndmask_b32 v94, 0, v94, vcc_lo
        v_cmp_nge_f32 vcc_lo, 0, v95
        v_cndmask_b32 v95, 0, v95, vcc_lo
.Lunrectified:
        // the SiLU epilogue: x * sigmoid(x), the chain's Sigmoid and Mul on the same value
        s_bitcmp1_b32 s37, 4
        s_cbranch_scc0 .Lstore
        s_bitcmp1_b32 s37, 5
        s_cselect_b32 s16, -1, 0
        v_mov_b32 v49, v64
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v64, v49, s16
        v_cndmask_b32 v41, v49, v64, s16
        v_mul_f32 v64, v40, v41
        v_mov_b32 v49, v65
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v65, v49, s16
        v_cndmask_b32 v41, v49, v65, s16
        v_mul_f32 v65, v40, v41
        v_mov_b32 v49, v66
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v66, v49, s16
        v_cndmask_b32 v41, v49, v66, s16
        v_mul_f32 v66, v40, v41
        v_mov_b32 v49, v67
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v67, v49, s16
        v_cndmask_b32 v41, v49, v67, s16
        v_mul_f32 v67, v40, v41
        v_mov_b32 v49, v68
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v68, v49, s16
        v_cndmask_b32 v41, v49, v68, s16
        v_mul_f32 v68, v40, v41
        v_mov_b32 v49, v69
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v69, v49, s16
        v_cndmask_b32 v41, v49, v69, s16
        v_mul_f32 v69, v40, v41
        v_mov_b32 v49, v70
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v70, v49, s16
        v_cndmask_b32 v41, v49, v70, s16
        v_mul_f32 v70, v40, v41
        v_mov_b32 v49, v71
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v71, v49, s16
        v_cndmask_b32 v41, v49, v71, s16
        v_mul_f32 v71, v40, v41
        v_mov_b32 v49, v72
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v72, v49, s16
        v_cndmask_b32 v41, v49, v72, s16
        v_mul_f32 v72, v40, v41
        v_mov_b32 v49, v73
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v73, v49, s16
        v_cndmask_b32 v41, v49, v73, s16
        v_mul_f32 v73, v40, v41
        v_mov_b32 v49, v74
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v74, v49, s16
        v_cndmask_b32 v41, v49, v74, s16
        v_mul_f32 v74, v40, v41
        v_mov_b32 v49, v75
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v75, v49, s16
        v_cndmask_b32 v41, v49, v75, s16
        v_mul_f32 v75, v40, v41
        v_mov_b32 v49, v76
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v76, v49, s16
        v_cndmask_b32 v41, v49, v76, s16
        v_mul_f32 v76, v40, v41
        v_mov_b32 v49, v77
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v77, v49, s16
        v_cndmask_b32 v41, v49, v77, s16
        v_mul_f32 v77, v40, v41
        v_mov_b32 v49, v78
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v78, v49, s16
        v_cndmask_b32 v41, v49, v78, s16
        v_mul_f32 v78, v40, v41
        v_mov_b32 v49, v79
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v79, v49, s16
        v_cndmask_b32 v41, v49, v79, s16
        v_mul_f32 v79, v40, v41
        v_mov_b32 v49, v80
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v80, v49, s16
        v_cndmask_b32 v41, v49, v80, s16
        v_mul_f32 v80, v40, v41
        v_mov_b32 v49, v81
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v81, v49, s16
        v_cndmask_b32 v41, v49, v81, s16
        v_mul_f32 v81, v40, v41
        v_mov_b32 v49, v82
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v82, v49, s16
        v_cndmask_b32 v41, v49, v82, s16
        v_mul_f32 v82, v40, v41
        v_mov_b32 v49, v83
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v83, v49, s16
        v_cndmask_b32 v41, v49, v83, s16
        v_mul_f32 v83, v40, v41
        v_mov_b32 v49, v84
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v84, v49, s16
        v_cndmask_b32 v41, v49, v84, s16
        v_mul_f32 v84, v40, v41
        v_mov_b32 v49, v85
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v85, v49, s16
        v_cndmask_b32 v41, v49, v85, s16
        v_mul_f32 v85, v40, v41
        v_mov_b32 v49, v86
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v86, v49, s16
        v_cndmask_b32 v41, v49, v86, s16
        v_mul_f32 v86, v40, v41
        v_mov_b32 v49, v87
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v87, v49, s16
        v_cndmask_b32 v41, v49, v87, s16
        v_mul_f32 v87, v40, v41
        v_mov_b32 v49, v88
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v88, v49, s16
        v_cndmask_b32 v41, v49, v88, s16
        v_mul_f32 v88, v40, v41
        v_mov_b32 v49, v89
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v89, v49, s16
        v_cndmask_b32 v41, v49, v89, s16
        v_mul_f32 v89, v40, v41
        v_mov_b32 v49, v90
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v90, v49, s16
        v_cndmask_b32 v41, v49, v90, s16
        v_mul_f32 v90, v40, v41
        v_mov_b32 v49, v91
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v91, v49, s16
        v_cndmask_b32 v41, v49, v91, s16
        v_mul_f32 v91, v40, v41
        v_mov_b32 v49, v92
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v92, v49, s16
        v_cndmask_b32 v41, v49, v92, s16
        v_mul_f32 v92, v40, v41
        v_mov_b32 v49, v93
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v93, v49, s16
        v_cndmask_b32 v41, v49, v93, s16
        v_mul_f32 v93, v40, v41
        v_mov_b32 v49, v94
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v94, v49, s16
        v_cndmask_b32 v41, v49, v94, s16
        v_mul_f32 v94, v40, v41
        v_mov_b32 v49, v95
        // sigmoid: t = -x, held to [-256, 256] by compare-and-select (NaN passes)
        v_xor_b32 v40, 0x80000000, v49
        v_mov_b32 v41, 0x43800000
        v_cmp_lt_f32 vcc_lo, 0x43800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        v_mov_b32 v41, 0xc3800000
        v_cmp_gt_f32 vcc_lo, 0xc3800000, v40
        v_cndmask_b32 v40, v40, v41, vcc_lo
        // t_hi: twelve significant bits; t_lo = t - t_hi exactly
        v_and_b32 v41, 0xfffff000, v40
        v_sub_f32 v42, v40, v41
        // p_hi = t_hi * L_hi exactly; p_lo = t_lo*L_lo, + t_lo*L_hi, + t_hi*L_lo
        v_mul_f32 v43, 0x3fb8a000, v41
        v_mul_f32 v44, 0x39a3b296, v42
        v_fmac_f32 v44, 0x3fb8a000, v42
        v_fmac_f32 v44, 0x39a3b296, v41
        // n = rndne(p_hi); r = (p_hi - n) + p_lo; e = ldexp(exp2(r), n)
        v_rndne_f32 v45, v43
        v_sub_f32 v43, v43, v45
        v_add_f32 v43, v43, v44
        v_exp_f32 v46, v43
        s_nop 1
        v_cvt_i32_f32 v45, v45
        v_ldexp_f32 v46, v46, v45
        // d = 1 + e; q = rcp(d); one Newton step: y = fma(fma(-d, q, 1), q, q)
        v_add_f32 v47, 1.0, v46
        v_rcp_f32 v48, v47
        s_nop 1
        v_fma_f32 v40, -v47, v48, 1.0
        v_fma_f32 v49, v40, v48, v48
        // e = +inf: the packet's y = +0 (the flush clause), not fma(-inf, 0, 1) = NaN
        v_mov_b32 v40, 0
        v_cmp_eq_f32 vcc_lo, 0x7f800000, v46
        v_cndmask_b32 v49, v49, v40, vcc_lo
        v_cndmask_b32 v40, v95, v49, s16
        v_cndmask_b32 v41, v49, v95, s16
        v_mul_f32 v95, v40, v41
.Lstore:
        // dst moves to this batch's first output channel of the tile; a channel further is Ho * Wo * 4 bytes
        s_mul_i32 s17, s14, s15
        s_lshl_b32 s18, s17, 2
        s_mul_i32 s19, s31, s12
        s_add_u32 s19, s19, s30
        s_mul_i32 s19, s19, s18
        s_add_u32 s4, s4, s19
        s_addc_u32 s5, s5, 0
        v_lshlrev_b32 v62, 2, v37
        // a row of whole quads stores each channel's quad at once (16-byte aligned); else pixel by pixel
        s_and_b32 s19, s15, 3
        s_cmp_lg_u32 s19, 0
        s_cbranch_scc1 .Lragged
        global_store_dwordx4 v62, v[64:67], s[4:5]
        v_add_nc_u32 v62, s18, v62
        global_store_dwordx4 v62, v[68:71], s[4:5]
        v_add_nc_u32 v62, s18, v62
        global_store_dwordx4 v62, v[72:75], s[4:5]
        v_add_nc_u32 v62, s18, v62
        global_store_dwordx4 v62, v[76:79], s[4:5]
        v_add_nc_u32 v62, s18, v62
        global_store_dwordx4 v62, v[80:83], s[4:5]
        v_add_nc_u32 v62, s18, v62
        global_store_dwordx4 v62, v[84:87], s[4:5]
        v_add_nc_u32 v62, s18, v62
        global_store_dwordx4 v62, v[88:91], s[4:5]
        v_add_nc_u32 v62, s18, v62
        global_store_dwordx4 v62, v[92:95], s[4:5]
        s_branch .Ldone
.Lragged:
        s_mov_b32 s19, exec_lo
        v_cmp_lt_u32 vcc_lo, 0, v63
        s_and_b32 exec_lo, s19, vcc_lo
        v_mov_b32 v96, v62
        global_store_dword v96, v64, s[4:5] offset:0
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v68, s[4:5] offset:0
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v72, s[4:5] offset:0
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v76, s[4:5] offset:0
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v80, s[4:5] offset:0
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v84, s[4:5] offset:0
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v88, s[4:5] offset:0
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v92, s[4:5] offset:0
        v_cmp_lt_u32 vcc_lo, 1, v63
        s_and_b32 exec_lo, s19, vcc_lo
        v_mov_b32 v96, v62
        global_store_dword v96, v65, s[4:5] offset:4
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v69, s[4:5] offset:4
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v73, s[4:5] offset:4
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v77, s[4:5] offset:4
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v81, s[4:5] offset:4
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v85, s[4:5] offset:4
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v89, s[4:5] offset:4
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v93, s[4:5] offset:4
        v_cmp_lt_u32 vcc_lo, 2, v63
        s_and_b32 exec_lo, s19, vcc_lo
        v_mov_b32 v96, v62
        global_store_dword v96, v66, s[4:5] offset:8
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v70, s[4:5] offset:8
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v74, s[4:5] offset:8
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v78, s[4:5] offset:8
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v82, s[4:5] offset:8
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v86, s[4:5] offset:8
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v90, s[4:5] offset:8
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v94, s[4:5] offset:8
        v_cmp_lt_u32 vcc_lo, 3, v63
        s_and_b32 exec_lo, s19, vcc_lo
        v_mov_b32 v96, v62
        global_store_dword v96, v67, s[4:5] offset:12
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v71, s[4:5] offset:12
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v75, s[4:5] offset:12
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v79, s[4:5] offset:12
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v83, s[4:5] offset:12
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v87, s[4:5] offset:12
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v91, s[4:5] offset:12
        v_add_nc_u32 v96, s18, v96
        global_store_dword v96, v95, s[4:5] offset:12
.Ldone:
        s_endpgm
