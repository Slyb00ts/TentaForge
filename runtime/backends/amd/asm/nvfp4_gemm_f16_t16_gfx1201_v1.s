// =============================================================================
// File: nvfp4_gemm_f16_t16_gfx1201_v1.s
// Description: gfx1201 NVFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nvfp4_gemm_f16_t16_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 4
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 144
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 144, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        // the magnitude field and the sign bit of both halves of a register
        s_mov_b32 s22, 0x0e000e00
        s_mov_b32 s23, 0x80008000
        v_and_b32 v82, 7, v2
        v_mul_u32_u24 v80, 16, v82
        v_add_u32 v80, s17, v80
        v_lshrrev_b32 v81, 3, v2
        v_mul_u32_u24 v81, 16, v81
        v_add_u32 v81, s19, v81
        // this lane's half of every group: sixty-four bytes a half, after the scales
        v_lshlrev_b32 v83, 6, v4
        v_add_u32 v82, v80, v3
        v_lshrrev_b32 v86, s25, v82
        v_mul_lo_u32 v76, s18, v86
        v_and_b32 v86, s27, v82
        v_mul_u32_u24 v86, 144, v86
        v_add_u32 v76, v86, v76
        v_add_u32 v77, v83, v76
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v84, 4, v1
        v_lshrrev_b32 v85, 4, v81
        v_add_u32 v82, 0, v85
        v_mul_lo_u32 v78, s20, v82
        v_add_u32 v78, v84, v78
        v_add_u32 v79, 0x1000, v78
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // the sixteen E4M3 group scales of this lane's row, exact in single precision,
        // then times the tensor's scale and 2^14
        global_load_dwordx4 v[82:85], v76, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[60:61], v82 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[62:63], v82 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[64:65], v83 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[66:67], v83 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[68:69], v84 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[70:71], v84 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[72:73], v85 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[74:75], v85 op_sel:[1,0]
        v_mul_f32 v60, s24, v60
        v_mul_f32 v61, s24, v61
        v_mul_f32 v62, s24, v62
        v_mul_f32 v63, s24, v63
        v_mul_f32 v64, s24, v64
        v_mul_f32 v65, s24, v65
        v_mul_f32 v66, s24, v66
        v_mul_f32 v67, s24, v67
        v_mul_f32 v68, s24, v68
        v_mul_f32 v69, s24, v69
        v_mul_f32 v70, s24, v70
        v_mul_f32 v71, s24, v71
        v_mul_f32 v72, s24, v72
        v_mul_f32 v73, s24, v73
        v_mul_f32 v74, s24, v74
        v_mul_f32 v75, s24, v75
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v77, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v77, s[6:7] offset:32
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v78, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v78, s[8:9] offset:512
        global_load_dwordx4 v[28:31], v78, s[8:9] offset:1024
        global_load_dwordx4 v[32:35], v78, s[8:9] offset:1536
        global_load_dwordx4 v[36:39], v78, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v78, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v78, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v78, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v8
        v_lshlrev_b32 v87, 12, v8
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v8
        v_lshlrev_b32 v89, 4, v8
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v8
        v_lshlrev_b32 v91, 8, v8
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v8
        v_and_b32 v93, s23, v8
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v60
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[20:23], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v9
        v_lshlrev_b32 v87, 12, v9
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v9
        v_lshlrev_b32 v89, 4, v9
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v9
        v_lshlrev_b32 v91, 8, v9
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v9
        v_and_b32 v93, s23, v9
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v61
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[24:27], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v10
        v_lshlrev_b32 v87, 12, v10
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v10
        v_lshlrev_b32 v89, 4, v10
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v10
        v_lshlrev_b32 v91, 8, v10
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v10
        v_and_b32 v93, s23, v10
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v62
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[28:31], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v11
        v_lshlrev_b32 v87, 12, v11
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v11
        v_lshlrev_b32 v89, 4, v11
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v11
        v_lshlrev_b32 v91, 8, v11
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v11
        v_and_b32 v93, s23, v11
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v63
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[32:35], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v12
        v_lshlrev_b32 v87, 12, v12
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v12
        v_lshlrev_b32 v89, 4, v12
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v12
        v_lshlrev_b32 v91, 8, v12
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v12
        v_and_b32 v93, s23, v12
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v64
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[36:39], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v13
        v_lshlrev_b32 v87, 12, v13
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v13
        v_lshlrev_b32 v89, 4, v13
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v13
        v_lshlrev_b32 v91, 8, v13
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v13
        v_and_b32 v93, s23, v13
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v65
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[40:43], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v14
        v_lshlrev_b32 v87, 12, v14
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v14
        v_lshlrev_b32 v89, 4, v14
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v14
        v_lshlrev_b32 v91, 8, v14
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v14
        v_and_b32 v93, s23, v14
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v66
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[44:47], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v15
        v_lshlrev_b32 v87, 12, v15
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v15
        v_lshlrev_b32 v89, 4, v15
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v15
        v_lshlrev_b32 v91, 8, v15
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v15
        v_and_b32 v93, s23, v15
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v67
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[48:51], v[52:59]
        global_load_dwordx4 v[8:11], v77, s[6:7] offset:48
        global_load_dwordx4 v[12:15], v77, s[6:7] offset:64
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v79, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v79, s[8:9] offset:512
        global_load_dwordx4 v[28:31], v79, s[8:9] offset:1024
        global_load_dwordx4 v[32:35], v79, s[8:9] offset:1536
        global_load_dwordx4 v[36:39], v79, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v79, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v79, s[8:9] offset:3072
        global_load_dwordx4 v[48:51], v79, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v8
        v_lshlrev_b32 v87, 12, v8
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v8
        v_lshlrev_b32 v89, 4, v8
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v8
        v_lshlrev_b32 v91, 8, v8
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v8
        v_and_b32 v93, s23, v8
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v68
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[20:23], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v9
        v_lshlrev_b32 v87, 12, v9
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v9
        v_lshlrev_b32 v89, 4, v9
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v9
        v_lshlrev_b32 v91, 8, v9
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v9
        v_and_b32 v93, s23, v9
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v69
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[24:27], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v10
        v_lshlrev_b32 v87, 12, v10
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v10
        v_lshlrev_b32 v89, 4, v10
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v10
        v_lshlrev_b32 v91, 8, v10
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v10
        v_and_b32 v93, s23, v10
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v70
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[28:31], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v11
        v_lshlrev_b32 v87, 12, v11
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v11
        v_lshlrev_b32 v89, 4, v11
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v11
        v_lshlrev_b32 v91, 8, v11
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v11
        v_and_b32 v93, s23, v11
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v71
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[32:35], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v12
        v_lshlrev_b32 v87, 12, v12
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v12
        v_lshlrev_b32 v89, 4, v12
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v12
        v_lshlrev_b32 v91, 8, v12
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v12
        v_and_b32 v93, s23, v12
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v72
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[36:39], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v13
        v_lshlrev_b32 v87, 12, v13
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v13
        v_lshlrev_b32 v89, 4, v13
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v13
        v_lshlrev_b32 v91, 8, v13
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v13
        v_and_b32 v93, s23, v13
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v73
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[40:43], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v14
        v_lshlrev_b32 v87, 12, v14
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v14
        v_lshlrev_b32 v89, 4, v14
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v14
        v_lshlrev_b32 v91, 8, v14
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v14
        v_and_b32 v93, s23, v14
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v74
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[44:47], v[52:59]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v86, 9, v15
        v_lshlrev_b32 v87, 12, v15
        v_and_b32 v87, s23, v87
        v_and_or_b32 v16, v86, s22, v87
        v_lshlrev_b32 v88, 1, v15
        v_lshlrev_b32 v89, 4, v15
        v_and_b32 v89, s23, v89
        v_and_or_b32 v17, v88, s22, v89
        v_lshlrev_b32 v90, 5, v15
        v_lshlrev_b32 v91, 8, v15
        v_and_b32 v91, s23, v91
        v_and_or_b32 v18, v90, s22, v91
        v_lshrrev_b32 v92, 3, v15
        v_and_b32 v93, s23, v15
        v_and_or_b32 v19, v92, s22, v93
        v_cvt_f16_f32 v94, v75
        v_pk_mul_f16 v16, v16, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v94 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v94 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[52:59], v[16:19], v[48:51], v[52:59]
        v_add_u32 v76, s26, v76
        v_add_u32 v77, s26, v77
        v_add_u32 v78, 8192, v78
        v_add_u32 v79, 8192, v79
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v84, 3, v4
        v_add_u32 v82, v81, v3
        v_mul_lo_u32 v82, s11, v82
        v_add_u32 v83, v80, v84
        v_add_u32 v82, v83, v82
        v_lshlrev_b32 v82, 2, v82
        global_store_dwordx4 v82, v[52:55], s[4:5]
        global_store_dwordx4 v82, v[56:59], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
