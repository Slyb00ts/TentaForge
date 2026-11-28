// =============================================================================
// File: q5_gemm_f16_t1_gfx1201_v1.s
// Description: gfx1201 Q5_K matrix product on half-precision WMMA: the Q4_K program with each value's fifth bit placed beside its nibble before the operand is scaled. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q5_gemm_f16_t1_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        // s44: add the product to what the output already holds (the residual it feeds)
        s_load_dword s44, s[0:1], 0x30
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
        // How many rows of a group hold their steps together is the caller's layout, not
        // this program's: a shift of zero is row-major and anything else is a group stride
        // with an offset inside it. Both callers of this program store differently.
        s_mul_i32 s18, s10, 176
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 176, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        s_mov_b32 s22, 0x000f000f
        v_and_b32 v60, 1, v2
        v_mul_u32_u24 v58, 16, v60
        v_add_u32 v58, s17, v58
        v_lshrrev_b32 v59, 1, v2
        v_mul_u32_u24 v59, 16, v59
        v_add_u32 v59, s19, v59
        v_mov_b32 v52, 0x64006400
        v_mov_b32 v53, 0xe400e400
        v_lshlrev_b32 v61, 3, v4
        v_add_u32 v60, 0, v3
        v_add_u32 v60, v58, v60
        v_lshrrev_b32 v72, s25, v60
        v_mul_lo_u32 v54, s18, v72
        v_and_b32 v72, s27, v60
        v_mul_u32_u24 v72, 176, v72
        v_add_u32 v54, v72, v54
        v_add_u32 v55, v61, v54
        v_add_u32 v55, 48, v55
        // One token, held once: the lane term is which half of the contraction step this
        // lane carries, and every column of the tile reads it.
        v_lshlrev_b32 v56, 4, v4
        v_add_u32 v57, 256, v56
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
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        global_load_dwordx4 v[60:63], v54, s[6:7]
        // the fifth bits of this lane's byte positions, thirty-two and sixteen bytes
        // before its nibbles
        global_load_dwordx2 v[80:81], v55, s[6:7] offset:-32
        global_load_dwordx2 v[82:83], v55, s[6:7] offset:-16
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v72, v60
        v_lshrrev_b32 v73, 16, v60
        v_cvt_f32_f16 v73, v73
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v73, 0x80000000, v73
        v_bfe_u32 v36, v61, 0, 6
        v_bfe_u32 v44, v62, 0, 6
        v_bfe_u32 v37, v61, 8, 6
        v_bfe_u32 v45, v62, 8, 6
        v_bfe_u32 v38, v61, 16, 6
        v_bfe_u32 v46, v62, 16, 6
        v_bfe_u32 v39, v61, 24, 6
        v_bfe_u32 v47, v62, 24, 6
        v_bfe_u32 v40, v63, 0, 4
        v_bfe_u32 v76, v61, 6, 2
        v_lshl_or_b32 v40, v76, 4, v40
        v_bfe_u32 v48, v63, 4, 4
        v_bfe_u32 v76, v62, 6, 2
        v_lshl_or_b32 v48, v76, 4, v48
        v_bfe_u32 v41, v63, 8, 4
        v_bfe_u32 v77, v61, 14, 2
        v_lshl_or_b32 v41, v77, 4, v41
        v_bfe_u32 v49, v63, 12, 4
        v_bfe_u32 v77, v62, 14, 2
        v_lshl_or_b32 v49, v77, 4, v49
        v_bfe_u32 v42, v63, 16, 4
        v_bfe_u32 v78, v61, 22, 2
        v_lshl_or_b32 v42, v78, 4, v42
        v_bfe_u32 v50, v63, 20, 4
        v_bfe_u32 v78, v62, 22, 2
        v_lshl_or_b32 v50, v78, 4, v50
        v_bfe_u32 v43, v63, 24, 4
        v_bfe_u32 v79, v61, 30, 2
        v_lshl_or_b32 v43, v79, 4, v43
        v_bfe_u32 v51, v63, 28, 4
        v_bfe_u32 v79, v62, 30, 2
        v_lshl_or_b32 v51, v79, 4, v51
        v_cvt_f32_u32 v36, v36
        v_cvt_f32_u32 v44, v44
        v_cvt_f32_u32 v37, v37
        v_cvt_f32_u32 v45, v45
        v_cvt_f32_u32 v38, v38
        v_cvt_f32_u32 v46, v46
        v_cvt_f32_u32 v39, v39
        v_cvt_f32_u32 v47, v47
        v_cvt_f32_u32 v40, v40
        v_cvt_f32_u32 v48, v48
        v_cvt_f32_u32 v41, v41
        v_cvt_f32_u32 v49, v49
        v_cvt_f32_u32 v42, v42
        v_cvt_f32_u32 v50, v50
        v_cvt_f32_u32 v43, v43
        v_cvt_f32_u32 v51, v51
        v_mul_f32 v36, v72, v36
        v_mul_f32 v44, v73, v44
        v_mul_f32 v37, v72, v37
        v_mul_f32 v45, v73, v45
        v_mul_f32 v38, v72, v38
        v_mul_f32 v46, v73, v46
        v_mul_f32 v39, v72, v39
        v_mul_f32 v47, v73, v47
        v_mul_f32 v40, v72, v40
        v_mul_f32 v48, v73, v48
        v_mul_f32 v41, v72, v41
        v_mul_f32 v49, v73, v49
        v_mul_f32 v42, v72, v42
        v_mul_f32 v50, v73, v50
        v_mul_f32 v43, v72, v43
        v_mul_f32 v51, v73, v51
        // four sub-block pairs
        global_load_dwordx2 v[8:9], v55, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v55, s[6:7] offset:16
        global_load_dwordx4 v[20:23], v56, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v56, s[8:9] offset:32
        s_wait_loadcnt 2
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v12, v8, s22, v52
        v_and_or_b32 v14, v9, s22, v52
        v_and_or_b32 v16, v10, s22, v52
        v_and_or_b32 v18, v11, s22, v52
        v_lshrrev_b32 v72, 8, v8
        v_lshrrev_b32 v73, 8, v9
        v_lshrrev_b32 v74, 8, v10
        v_lshrrev_b32 v75, 8, v11
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 0, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 8, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 0, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 8, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 0, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 8, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 0, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 8, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v36
        v_cvt_f16_f32 v60, v44
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx4 v[20:23], v56, s[8:9] offset:64
        global_load_dwordx4 v[24:27], v56, s[8:9] offset:96
        s_wait_loadcnt 0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v76, 4, v8
        v_lshrrev_b32 v77, 4, v9
        v_lshrrev_b32 v78, 4, v10
        v_lshrrev_b32 v79, 4, v11
        v_and_or_b32 v12, v76, s22, v52
        v_and_or_b32 v14, v77, s22, v52
        v_and_or_b32 v16, v78, s22, v52
        v_and_or_b32 v18, v79, s22, v52
        v_lshrrev_b32 v72, 8, v76
        v_lshrrev_b32 v73, 8, v77
        v_lshrrev_b32 v74, 8, v78
        v_lshrrev_b32 v75, 8, v79
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 1, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 9, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 1, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 9, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 1, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 9, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 1, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 9, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v37
        v_cvt_f16_f32 v60, v45
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx2 v[8:9], v55, s[6:7] offset:32
        global_load_dwordx2 v[10:11], v55, s[6:7] offset:48
        global_load_dwordx4 v[20:23], v56, s[8:9] offset:128
        global_load_dwordx4 v[24:27], v56, s[8:9] offset:160
        s_wait_loadcnt 2
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v12, v8, s22, v52
        v_and_or_b32 v14, v9, s22, v52
        v_and_or_b32 v16, v10, s22, v52
        v_and_or_b32 v18, v11, s22, v52
        v_lshrrev_b32 v72, 8, v8
        v_lshrrev_b32 v73, 8, v9
        v_lshrrev_b32 v74, 8, v10
        v_lshrrev_b32 v75, 8, v11
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 2, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 10, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 2, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 10, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 2, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 10, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 2, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 10, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v38
        v_cvt_f16_f32 v60, v46
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx4 v[20:23], v56, s[8:9] offset:192
        global_load_dwordx4 v[24:27], v56, s[8:9] offset:224
        s_wait_loadcnt 0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v76, 4, v8
        v_lshrrev_b32 v77, 4, v9
        v_lshrrev_b32 v78, 4, v10
        v_lshrrev_b32 v79, 4, v11
        v_and_or_b32 v12, v76, s22, v52
        v_and_or_b32 v14, v77, s22, v52
        v_and_or_b32 v16, v78, s22, v52
        v_and_or_b32 v18, v79, s22, v52
        v_lshrrev_b32 v72, 8, v76
        v_lshrrev_b32 v73, 8, v77
        v_lshrrev_b32 v74, 8, v78
        v_lshrrev_b32 v75, 8, v79
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 3, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 11, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 3, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 11, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 3, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 11, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 3, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 11, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v39
        v_cvt_f16_f32 v60, v47
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx2 v[8:9], v55, s[6:7] offset:64
        global_load_dwordx2 v[10:11], v55, s[6:7] offset:80
        global_load_dwordx4 v[20:23], v57, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v57, s[8:9] offset:32
        s_wait_loadcnt 2
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v12, v8, s22, v52
        v_and_or_b32 v14, v9, s22, v52
        v_and_or_b32 v16, v10, s22, v52
        v_and_or_b32 v18, v11, s22, v52
        v_lshrrev_b32 v72, 8, v8
        v_lshrrev_b32 v73, 8, v9
        v_lshrrev_b32 v74, 8, v10
        v_lshrrev_b32 v75, 8, v11
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 4, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 12, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 4, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 12, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 4, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 12, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 4, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 12, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v40
        v_cvt_f16_f32 v60, v48
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx4 v[20:23], v57, s[8:9] offset:64
        global_load_dwordx4 v[24:27], v57, s[8:9] offset:96
        s_wait_loadcnt 0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v76, 4, v8
        v_lshrrev_b32 v77, 4, v9
        v_lshrrev_b32 v78, 4, v10
        v_lshrrev_b32 v79, 4, v11
        v_and_or_b32 v12, v76, s22, v52
        v_and_or_b32 v14, v77, s22, v52
        v_and_or_b32 v16, v78, s22, v52
        v_and_or_b32 v18, v79, s22, v52
        v_lshrrev_b32 v72, 8, v76
        v_lshrrev_b32 v73, 8, v77
        v_lshrrev_b32 v74, 8, v78
        v_lshrrev_b32 v75, 8, v79
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 5, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 13, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 5, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 13, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 5, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 13, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 5, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 13, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v41
        v_cvt_f16_f32 v60, v49
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx2 v[8:9], v55, s[6:7] offset:96
        global_load_dwordx2 v[10:11], v55, s[6:7] offset:112
        global_load_dwordx4 v[20:23], v57, s[8:9] offset:128
        global_load_dwordx4 v[24:27], v57, s[8:9] offset:160
        s_wait_loadcnt 2
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v12, v8, s22, v52
        v_and_or_b32 v14, v9, s22, v52
        v_and_or_b32 v16, v10, s22, v52
        v_and_or_b32 v18, v11, s22, v52
        v_lshrrev_b32 v72, 8, v8
        v_lshrrev_b32 v73, 8, v9
        v_lshrrev_b32 v74, 8, v10
        v_lshrrev_b32 v75, 8, v11
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 6, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 14, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 6, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 14, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 6, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 14, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 6, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 14, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v42
        v_cvt_f16_f32 v60, v50
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        s_wait_loadcnt 0x0
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        global_load_dwordx4 v[20:23], v57, s[8:9] offset:192
        global_load_dwordx4 v[24:27], v57, s[8:9] offset:224
        s_wait_loadcnt 0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v76, 4, v8
        v_lshrrev_b32 v77, 4, v9
        v_lshrrev_b32 v78, 4, v10
        v_lshrrev_b32 v79, 4, v11
        v_and_or_b32 v12, v76, s22, v52
        v_and_or_b32 v14, v77, s22, v52
        v_and_or_b32 v16, v78, s22, v52
        v_and_or_b32 v18, v79, s22, v52
        v_lshrrev_b32 v72, 8, v76
        v_lshrrev_b32 v73, 8, v77
        v_lshrrev_b32 v74, 8, v78
        v_lshrrev_b32 v75, 8, v79
        v_and_or_b32 v13, v72, s22, v52
        v_and_or_b32 v15, v73, s22, v52
        v_and_or_b32 v17, v74, s22, v52
        v_and_or_b32 v19, v75, s22, v52
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v72, 7, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v12, v72, 4, v12
        v_lshrrev_b32 v72, 15, v80
        v_and_b32 v72, 0x00010001, v72
        v_lshl_or_b32 v13, v72, 4, v13
        v_lshrrev_b32 v73, 7, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v14, v73, 4, v14
        v_lshrrev_b32 v73, 15, v81
        v_and_b32 v73, 0x00010001, v73
        v_lshl_or_b32 v15, v73, 4, v15
        v_lshrrev_b32 v74, 7, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v16, v74, 4, v16
        v_lshrrev_b32 v74, 15, v82
        v_and_b32 v74, 0x00010001, v74
        v_lshl_or_b32 v17, v74, 4, v17
        v_lshrrev_b32 v75, 7, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v18, v75, 4, v18
        v_lshrrev_b32 v75, 15, v83
        v_and_b32 v75, 0x00010001, v75
        v_lshl_or_b32 v19, v75, 4, v19
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v61, v43
        v_cvt_f16_f32 v60, v51
        v_pk_add_f16 v12, v12, v53
        v_pk_add_f16 v13, v13, v53
        v_pk_add_f16 v14, v14, v53
        v_pk_add_f16 v15, v15, v53
        v_pk_add_f16 v16, v16, v53
        v_pk_add_f16 v17, v17, v53
        v_pk_add_f16 v18, v18, v53
        v_pk_add_f16 v19, v19, v53
        v_pk_fma_f16 v12, v12, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v13, v13, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v14, v14, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v15, v15, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v16, v16, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v17, v17, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v18, v18, v61, v60 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v19, v19, v61, v60 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[28:35], v[12:15], v[20:23], v[28:35]
        v_wmma_f32_16x16x16_f16 v[28:35], v[16:19], v[24:27], v[28:35]
        v_add_u32 v54, s26, v54
        v_add_u32 v55, s26, v55
        v_add_u32 v56, 512, v56
        v_add_u32 v57, 512, v57
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written
        // and the buffer downstream holds one token rather than sixteen copies of it.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v62, 3, v4
        v_add_u32 v60, v59, v3
        v_mul_lo_u32 v60, s11, v60
        v_add_u32 v61, v58, v62
        v_add_u32 v60, v61, v60
        v_lshlrev_b32 v60, 2, v60
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[20:23], v60, s[4:5]
        global_load_dwordx4 v[24:27], v60, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v28, v20, v28
        v_add_f32 v29, v21, v29
        v_add_f32 v30, v22, v30
        v_add_f32 v31, v23, v31
        v_add_f32 v32, v24, v32
        v_add_f32 v33, v25, v33
        v_add_f32 v34, v26, v34
        v_add_f32 v35, v27, v35
.Lstore_0_0:
        global_store_dwordx4 v60, v[28:31], s[4:5]
        global_store_dwordx4 v60, v[32:35], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_endpgm
