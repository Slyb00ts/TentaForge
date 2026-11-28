// =============================================================================
// File: nvfp4_gemm_f16_t1_gfx1201_v1.s
// Description: gfx1201 NVFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nvfp4_gemm_f16_t1_gfx1201_v1.s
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
        s_mul_i32 s17, s16, 32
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
        v_and_b32 v58, 1, v2
        v_mul_u32_u24 v56, 16, v58
        v_add_u32 v56, s17, v56
        v_lshrrev_b32 v57, 1, v2
        v_mul_u32_u24 v57, 16, v57
        v_add_u32 v57, s19, v57
        // this lane's half of every group: sixty-four bytes a half, after the scales
        v_lshlrev_b32 v59, 6, v4
        v_add_u32 v58, v56, v3
        v_lshrrev_b32 v62, s25, v58
        v_mul_lo_u32 v52, s18, v62
        v_and_b32 v62, s27, v58
        v_mul_u32_u24 v62, 144, v62
        v_add_u32 v52, v62, v52
        v_add_u32 v53, v59, v52
        // One token, held once: the lane term is which half of the contraction step this
        // lane carries, and every column of the tile reads it.
        v_lshlrev_b32 v54, 4, v4
        v_add_u32 v55, 256, v54
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // the sixteen E4M3 group scales of this lane's row, exact in single precision,
        // then times the tensor's scale and 2^14
        global_load_dwordx4 v[58:61], v52, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[36:37], v58 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[38:39], v58 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[40:41], v59 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[42:43], v59 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[44:45], v60 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[46:47], v60 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[48:49], v61 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[50:51], v61 op_sel:[1,0]
        v_mul_f32 v36, s24, v36
        v_mul_f32 v37, s24, v37
        v_mul_f32 v38, s24, v38
        v_mul_f32 v39, s24, v39
        v_mul_f32 v40, s24, v40
        v_mul_f32 v41, s24, v41
        v_mul_f32 v42, s24, v42
        v_mul_f32 v43, s24, v43
        v_mul_f32 v44, s24, v44
        v_mul_f32 v45, s24, v45
        v_mul_f32 v46, s24, v46
        v_mul_f32 v47, s24, v47
        v_mul_f32 v48, s24, v48
        v_mul_f32 v49, s24, v49
        v_mul_f32 v50, s24, v50
        v_mul_f32 v51, s24, v51
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v53, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v53, s[6:7] offset:32
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v54, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v54, s[8:9] offset:32
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v8
        v_lshlrev_b32 v63, 12, v8
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v8
        v_lshlrev_b32 v65, 4, v8
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v8
        v_lshlrev_b32 v67, 8, v8
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v8
        v_and_b32 v69, s23, v8
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v36
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v9
        v_lshlrev_b32 v63, 12, v9
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v9
        v_lshlrev_b32 v65, 4, v9
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v9
        v_lshlrev_b32 v67, 8, v9
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v9
        v_and_b32 v69, s23, v9
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v37
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v54, s[8:9] offset:64
        global_load_dwordx4 v[24:27], v54, s[8:9] offset:96
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v10
        v_lshlrev_b32 v63, 12, v10
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v10
        v_lshlrev_b32 v65, 4, v10
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v10
        v_lshlrev_b32 v67, 8, v10
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v10
        v_and_b32 v69, s23, v10
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v38
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v11
        v_lshlrev_b32 v63, 12, v11
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v11
        v_lshlrev_b32 v65, 4, v11
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v11
        v_lshlrev_b32 v67, 8, v11
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v11
        v_and_b32 v69, s23, v11
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v39
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v54, s[8:9] offset:128
        global_load_dwordx4 v[24:27], v54, s[8:9] offset:160
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v12
        v_lshlrev_b32 v63, 12, v12
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v12
        v_lshlrev_b32 v65, 4, v12
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v12
        v_lshlrev_b32 v67, 8, v12
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v12
        v_and_b32 v69, s23, v12
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v40
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v13
        v_lshlrev_b32 v63, 12, v13
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v13
        v_lshlrev_b32 v65, 4, v13
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v13
        v_lshlrev_b32 v67, 8, v13
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v13
        v_and_b32 v69, s23, v13
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v41
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v54, s[8:9] offset:192
        global_load_dwordx4 v[24:27], v54, s[8:9] offset:224
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v14
        v_lshlrev_b32 v63, 12, v14
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v14
        v_lshlrev_b32 v65, 4, v14
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v14
        v_lshlrev_b32 v67, 8, v14
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v14
        v_and_b32 v69, s23, v14
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v42
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v15
        v_lshlrev_b32 v63, 12, v15
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v15
        v_lshlrev_b32 v65, 4, v15
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v15
        v_lshlrev_b32 v67, 8, v15
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v15
        v_and_b32 v69, s23, v15
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v43
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx4 v[8:11], v53, s[6:7] offset:48
        global_load_dwordx4 v[12:15], v53, s[6:7] offset:64
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v55, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v55, s[8:9] offset:32
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v8
        v_lshlrev_b32 v63, 12, v8
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v8
        v_lshlrev_b32 v65, 4, v8
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v8
        v_lshlrev_b32 v67, 8, v8
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v8
        v_and_b32 v69, s23, v8
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v44
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v9
        v_lshlrev_b32 v63, 12, v9
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v9
        v_lshlrev_b32 v65, 4, v9
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v9
        v_lshlrev_b32 v67, 8, v9
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v9
        v_and_b32 v69, s23, v9
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v45
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v55, s[8:9] offset:64
        global_load_dwordx4 v[24:27], v55, s[8:9] offset:96
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v10
        v_lshlrev_b32 v63, 12, v10
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v10
        v_lshlrev_b32 v65, 4, v10
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v10
        v_lshlrev_b32 v67, 8, v10
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v10
        v_and_b32 v69, s23, v10
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v46
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v11
        v_lshlrev_b32 v63, 12, v11
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v11
        v_lshlrev_b32 v65, 4, v11
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v11
        v_lshlrev_b32 v67, 8, v11
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v11
        v_and_b32 v69, s23, v11
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v47
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v55, s[8:9] offset:128
        global_load_dwordx4 v[24:27], v55, s[8:9] offset:160
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v12
        v_lshlrev_b32 v63, 12, v12
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v12
        v_lshlrev_b32 v65, 4, v12
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v12
        v_lshlrev_b32 v67, 8, v12
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v12
        v_and_b32 v69, s23, v12
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v48
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v13
        v_lshlrev_b32 v63, 12, v13
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v13
        v_lshlrev_b32 v65, 4, v13
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v13
        v_lshlrev_b32 v67, 8, v13
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v13
        v_and_b32 v69, s23, v13
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v49
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v55, s[8:9] offset:192
        global_load_dwordx4 v[24:27], v55, s[8:9] offset:224
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v14
        v_lshlrev_b32 v63, 12, v14
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v14
        v_lshlrev_b32 v65, 4, v14
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v14
        v_lshlrev_b32 v67, 8, v14
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v14
        v_and_b32 v69, s23, v14
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v50
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[20:23], v[28:35]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v62, 9, v15
        v_lshlrev_b32 v63, 12, v15
        v_and_b32 v63, s23, v63
        v_and_or_b32 v16, v62, s22, v63
        v_lshlrev_b32 v64, 1, v15
        v_lshlrev_b32 v65, 4, v15
        v_and_b32 v65, s23, v65
        v_and_or_b32 v17, v64, s22, v65
        v_lshlrev_b32 v66, 5, v15
        v_lshlrev_b32 v67, 8, v15
        v_and_b32 v67, s23, v67
        v_and_or_b32 v18, v66, s22, v67
        v_lshrrev_b32 v68, 3, v15
        v_and_b32 v69, s23, v15
        v_and_or_b32 v19, v68, s22, v69
        v_cvt_f16_f32 v70, v51
        v_pk_mul_f16 v16, v16, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v70 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v70 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        v_add_u32 v52, s26, v52
        v_add_u32 v53, s26, v53
        v_add_u32 v54, 512, v54
        v_add_u32 v55, 512, v55
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written
        // and the buffer downstream holds one token rather than sixteen copies of it.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v60, 3, v4
        v_add_u32 v58, v57, v3
        v_mul_lo_u32 v58, s11, v58
        v_add_u32 v59, v56, v60
        v_add_u32 v58, v59, v58
        v_lshlrev_b32 v58, 2, v58
        global_store_dwordx4 v58, v[28:31], s[4:5]
        global_store_dwordx4 v58, v[32:35], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
