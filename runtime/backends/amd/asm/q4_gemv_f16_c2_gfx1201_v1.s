// =============================================================================
// File: q4_gemv_f16_c2_gfx1201_v1.s
// Description: gfx1201 Q4_K matrix-vector product over 2 activation columns. The weight a lane dequantizes and the sub-block scales it extracts are spent on all 2 tokens, so one pass over the model answers 2 requests: a decode step is bound by that stream and not by the arithmetic. It carries no normalization epilogue, because a batched caller normalizes its rows in a dispatch of its own.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_gemv_f16_c2_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s12, s[0:1], 0x30
        // the normalization this product runs at the end of itself: the weight vector, then
        // epsilon and one over the width, where the half form goes, the counter the
        // workgroups announce themselves through and how many of them there are
        s_load_dwordx2 s[28:29], s[0:1], 0x38
        s_load_dwordx2 s[30:31], s[0:1], 0x40
        s_load_dwordx2 s[34:35], s[0:1], 0x48
        s_load_dwordx2 s[36:37], s[0:1], 0x50
        s_load_dword s38, s[0:1], 0x58
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        // Which of the group's rows this half of the wave answers. The resident layout holds
        // the group's step in one run, so a workgroup reads one stream and this is an offset
        // inside it rather than a row stride away.
        v_mul_u32_u24 v9, 2, v2
        v_add_u32 v9, v4, v9
        s_mul_i32 s14, ttmp9, 32
        v_add_u32 v5, s14, v9
        s_mul_i32 s15, s10, 4608
        s_wait_alu 0xfffe
        v_mov_b32 v6, s15
        v_mul_lo_u32 v6, ttmp9, v6
        v_mul_u32_u24 v9, 144, v9
        v_add_u32 v6, v9, v6
        // This shape's own two strides: one activation row, and one output row, both in
        // bytes. A hidden row is thousands of bytes and an instruction's offset field
        // reaches a few thousand, so the walk between columns is a register and not an
        // immediate.
        s_load_dwordx2 s[20:21], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the header, then this lane's eight bytes of the quantized run
        v_lshlrev_b32 v4, 3, v3
        v_add_u32 v4, v6, v4
        v_add_u32 v4, 16, v4
        // Which sub-block pair this lane holds, and where the two aligned groups of the
        // token that go with them sit.
        v_lshrrev_b32 v38, 2, v3
        v_and_b32 v39, 3, v3
        v_lshlrev_b32 v7, 7, v38
        v_lshl_add_u32 v7, v39, 4, v7
        // The first four sub-block pairs take their six bits whole; the last four take four
        // bits from one byte and two from the top of another, so the offsets and the widths
        // of both forms are settled once, here, and the loop only reads the header.
        v_cmp_gt_u32 vcc_lo, 2, v38
        s_mov_b32 s17, vcc_lo
        v_lshlrev_b32 v40, 4, v38
        v_add_u32 v41, -32, v40
        v_cndmask_b32 v42, v41, v40, s17
        v_add_u32 v43, 8, v42
        v_add_u32 v44, 4, v41
        v_cndmask_b32 v44, v44, v40, s17
        v_add_u32 v45, 8, v44
        v_add_u32 v46, 6, v41
        v_add_u32 v47, 8, v46
        v_mov_b32 v48, 4
        v_mov_b32 v49, 6
        v_cndmask_b32 v48, v48, v49, s17
        v_mov_b32 v49, 2
        v_mov_b32 v50, 0
        v_cndmask_b32 v49, v49, v50, s17
        // the header takes four registers of each slot, so the constants sit apart from it
        v_mov_b32 v36, 0x64006400
        v_mov_b32 v37, 0xe400e400
        // the ones a group sum is a product with, above every slot the loop loads into
        v_mov_b32 v73, 0x3c003c00
        v_mov_b32 v8, 0
        v_add_u32 v121, s20, v7
        v_mov_b32 v120, 0
        // Three steps a turn, all three in flight before the first is waited on. What is
        // left over when the count is not a multiple of three runs one step at a time.
        s_mul_hi_u32 s18, s10, 0xaaaaaaab
        s_lshr_b32 s18, s18, 1
        s_mov_b32 s16, 0
        s_cmp_eq_u32 s18, 0
        s_cbranch_scc1 .Ltail
.Ltriple:
        global_load_dwordx4 v[30:33], v6, s[6:7]
        global_load_dwordx2 v[11:12], v4, s[6:7]
        global_load_dwordx4 v[22:25], v7, s[8:9]
        global_load_dwordx4 v[26:29], v7, s[8:9] offset:64
        global_load_dwordx4 v[96:99], v121, s[8:9]
        global_load_dwordx4 v[100:103], v121, s[8:9] offset:64
        v_add_u32 v4, 4608, v4
        v_add_u32 v6, 4608, v6
        v_add_u32 v7, 512, v7
        v_add_u32 v121, 512, v121
        global_load_dwordx4 v[69:72], v6, s[6:7]
        global_load_dwordx2 v[59:60], v4, s[6:7]
        global_load_dwordx4 v[61:64], v7, s[8:9]
        global_load_dwordx4 v[65:68], v7, s[8:9] offset:64
        global_load_dwordx4 v[104:107], v121, s[8:9]
        global_load_dwordx4 v[108:111], v121, s[8:9] offset:64
        v_add_u32 v4, 4608, v4
        v_add_u32 v6, 4608, v6
        v_add_u32 v7, 512, v7
        v_add_u32 v121, 512, v121
        global_load_dwordx4 v[84:87], v6, s[6:7]
        global_load_dwordx2 v[74:75], v4, s[6:7]
        global_load_dwordx4 v[76:79], v7, s[8:9]
        global_load_dwordx4 v[80:83], v7, s[8:9] offset:64
        global_load_dwordx4 v[112:115], v121, s[8:9]
        global_load_dwordx4 v[116:119], v121, s[8:9] offset:64
        v_add_u32 v4, 4608, v4
        v_add_u32 v6, 4608, v6
        v_add_u32 v7, 512, v7
        v_add_u32 v121, 512, v121
        s_wait_loadcnt 0xc
        // A nibble in the mantissa field of a half with exponent seed 0x6400 reads back
        // as 1024 + q exactly, and one mask reaches bytes zero and two of a word, so what
        // this produces is the order the token is stored in. The seed is removed before
        // the scale is applied, not folded into a term afterwards.
        v_and_or_b32 v14, v11, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v11
        v_and_or_b32 v15, v13, 0x000f000f, v36
        v_and_or_b32 v16, v12, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v12
        v_and_or_b32 v17, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v11
        v_and_or_b32 v18, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v11
        v_and_or_b32 v19, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v12
        v_and_or_b32 v20, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v12
        v_and_or_b32 v21, v13, 0x000f000f, v36
        v_pk_add_f16 v14, v14, v37
        v_pk_add_f16 v15, v15, v37
        v_pk_add_f16 v16, v16, v37
        v_pk_add_f16 v17, v17, v37
        v_pk_add_f16 v18, v18, v37
        v_pk_add_f16 v19, v19, v37
        v_pk_add_f16 v20, v20, v37
        v_pk_add_f16 v21, v21, v37
        // the two scales and the two minima this lane's pair of sub-blocks carries
        v_cndmask_b32 v51, v33, v31, s17
        v_cndmask_b32 v52, v33, v32, s17
        v_bfe_u32 v53, v51, v42, v48
        v_bfe_u32 v13, v31, v46, v49
        v_lshl_or_b32 v53, v13, 4, v53
        v_bfe_u32 v54, v51, v43, v48
        v_bfe_u32 v13, v31, v47, v49
        v_lshl_or_b32 v54, v13, 4, v54
        v_bfe_u32 v55, v52, v44, v48
        v_bfe_u32 v13, v32, v46, v49
        v_lshl_or_b32 v55, v13, 4, v55
        v_bfe_u32 v56, v52, v45, v48
        v_bfe_u32 v13, v32, v47, v49
        v_lshl_or_b32 v56, v13, 4, v56
        v_cvt_f32_f16 v57, v30
        v_lshrrev_b32 v13, 16, v30
        v_cvt_f32_f16 v58, v13
        v_cvt_f32_u32 v53, v53
        v_cvt_f32_u32 v54, v54
        v_cvt_f32_u32 v55, v55
        v_cvt_f32_u32 v56, v56
        v_mul_f32 v53, v57, v53
        v_mul_f32 v54, v57, v54
        v_mul_f32 v55, v58, v55
        v_mul_f32 v56, v58, v56
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v22, v9
        v_dot2_f32_f16 v9, v15, v23, v9
        v_dot2_f32_f16 v9, v16, v24, v9
        v_dot2_f32_f16 v9, v17, v25, v9
        v_dot2_f32_f16 v10, v18, v26, v10
        v_dot2_f32_f16 v10, v19, v27, v10
        v_dot2_f32_f16 v10, v20, v28, v10
        v_dot2_f32_f16 v10, v21, v29, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v22, v34
        v_dot2_f32_f16 v34, v73, v23, v34
        v_dot2_f32_f16 v34, v73, v24, v34
        v_dot2_f32_f16 v34, v73, v25, v34
        v_dot2_f32_f16 v35, v73, v26, v35
        v_dot2_f32_f16 v35, v73, v27, v35
        v_dot2_f32_f16 v35, v73, v28, v35
        v_dot2_f32_f16 v35, v73, v29, v35
        v_fmac_f32 v8, v53, v9
        v_fma_f32 v8, v55, -v34, v8
        v_fmac_f32 v8, v54, v10
        v_fma_f32 v8, v56, -v35, v8
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v96, v9
        v_dot2_f32_f16 v9, v15, v97, v9
        v_dot2_f32_f16 v9, v16, v98, v9
        v_dot2_f32_f16 v9, v17, v99, v9
        v_dot2_f32_f16 v10, v18, v100, v10
        v_dot2_f32_f16 v10, v19, v101, v10
        v_dot2_f32_f16 v10, v20, v102, v10
        v_dot2_f32_f16 v10, v21, v103, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v96, v34
        v_dot2_f32_f16 v34, v73, v97, v34
        v_dot2_f32_f16 v34, v73, v98, v34
        v_dot2_f32_f16 v34, v73, v99, v34
        v_dot2_f32_f16 v35, v73, v100, v35
        v_dot2_f32_f16 v35, v73, v101, v35
        v_dot2_f32_f16 v35, v73, v102, v35
        v_dot2_f32_f16 v35, v73, v103, v35
        v_fmac_f32 v120, v53, v9
        v_fma_f32 v120, v55, -v34, v120
        v_fmac_f32 v120, v54, v10
        v_fma_f32 v120, v56, -v35, v120
        s_wait_loadcnt 0x6
        // A nibble in the mantissa field of a half with exponent seed 0x6400 reads back
        // as 1024 + q exactly, and one mask reaches bytes zero and two of a word, so what
        // this produces is the order the token is stored in. The seed is removed before
        // the scale is applied, not folded into a term afterwards.
        v_and_or_b32 v14, v59, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v59
        v_and_or_b32 v15, v13, 0x000f000f, v36
        v_and_or_b32 v16, v60, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v60
        v_and_or_b32 v17, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v59
        v_and_or_b32 v18, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v59
        v_and_or_b32 v19, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v60
        v_and_or_b32 v20, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v60
        v_and_or_b32 v21, v13, 0x000f000f, v36
        v_pk_add_f16 v14, v14, v37
        v_pk_add_f16 v15, v15, v37
        v_pk_add_f16 v16, v16, v37
        v_pk_add_f16 v17, v17, v37
        v_pk_add_f16 v18, v18, v37
        v_pk_add_f16 v19, v19, v37
        v_pk_add_f16 v20, v20, v37
        v_pk_add_f16 v21, v21, v37
        // the two scales and the two minima this lane's pair of sub-blocks carries
        v_cndmask_b32 v51, v72, v70, s17
        v_cndmask_b32 v52, v72, v71, s17
        v_bfe_u32 v53, v51, v42, v48
        v_bfe_u32 v13, v70, v46, v49
        v_lshl_or_b32 v53, v13, 4, v53
        v_bfe_u32 v54, v51, v43, v48
        v_bfe_u32 v13, v70, v47, v49
        v_lshl_or_b32 v54, v13, 4, v54
        v_bfe_u32 v55, v52, v44, v48
        v_bfe_u32 v13, v71, v46, v49
        v_lshl_or_b32 v55, v13, 4, v55
        v_bfe_u32 v56, v52, v45, v48
        v_bfe_u32 v13, v71, v47, v49
        v_lshl_or_b32 v56, v13, 4, v56
        v_cvt_f32_f16 v57, v69
        v_lshrrev_b32 v13, 16, v69
        v_cvt_f32_f16 v58, v13
        v_cvt_f32_u32 v53, v53
        v_cvt_f32_u32 v54, v54
        v_cvt_f32_u32 v55, v55
        v_cvt_f32_u32 v56, v56
        v_mul_f32 v53, v57, v53
        v_mul_f32 v54, v57, v54
        v_mul_f32 v55, v58, v55
        v_mul_f32 v56, v58, v56
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v61, v9
        v_dot2_f32_f16 v9, v15, v62, v9
        v_dot2_f32_f16 v9, v16, v63, v9
        v_dot2_f32_f16 v9, v17, v64, v9
        v_dot2_f32_f16 v10, v18, v65, v10
        v_dot2_f32_f16 v10, v19, v66, v10
        v_dot2_f32_f16 v10, v20, v67, v10
        v_dot2_f32_f16 v10, v21, v68, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v61, v34
        v_dot2_f32_f16 v34, v73, v62, v34
        v_dot2_f32_f16 v34, v73, v63, v34
        v_dot2_f32_f16 v34, v73, v64, v34
        v_dot2_f32_f16 v35, v73, v65, v35
        v_dot2_f32_f16 v35, v73, v66, v35
        v_dot2_f32_f16 v35, v73, v67, v35
        v_dot2_f32_f16 v35, v73, v68, v35
        v_fmac_f32 v8, v53, v9
        v_fma_f32 v8, v55, -v34, v8
        v_fmac_f32 v8, v54, v10
        v_fma_f32 v8, v56, -v35, v8
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v104, v9
        v_dot2_f32_f16 v9, v15, v105, v9
        v_dot2_f32_f16 v9, v16, v106, v9
        v_dot2_f32_f16 v9, v17, v107, v9
        v_dot2_f32_f16 v10, v18, v108, v10
        v_dot2_f32_f16 v10, v19, v109, v10
        v_dot2_f32_f16 v10, v20, v110, v10
        v_dot2_f32_f16 v10, v21, v111, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v104, v34
        v_dot2_f32_f16 v34, v73, v105, v34
        v_dot2_f32_f16 v34, v73, v106, v34
        v_dot2_f32_f16 v34, v73, v107, v34
        v_dot2_f32_f16 v35, v73, v108, v35
        v_dot2_f32_f16 v35, v73, v109, v35
        v_dot2_f32_f16 v35, v73, v110, v35
        v_dot2_f32_f16 v35, v73, v111, v35
        v_fmac_f32 v120, v53, v9
        v_fma_f32 v120, v55, -v34, v120
        v_fmac_f32 v120, v54, v10
        v_fma_f32 v120, v56, -v35, v120
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // A nibble in the mantissa field of a half with exponent seed 0x6400 reads back
        // as 1024 + q exactly, and one mask reaches bytes zero and two of a word, so what
        // this produces is the order the token is stored in. The seed is removed before
        // the scale is applied, not folded into a term afterwards.
        v_and_or_b32 v14, v74, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v74
        v_and_or_b32 v15, v13, 0x000f000f, v36
        v_and_or_b32 v16, v75, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v75
        v_and_or_b32 v17, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v74
        v_and_or_b32 v18, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v74
        v_and_or_b32 v19, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v75
        v_and_or_b32 v20, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v75
        v_and_or_b32 v21, v13, 0x000f000f, v36
        v_pk_add_f16 v14, v14, v37
        v_pk_add_f16 v15, v15, v37
        v_pk_add_f16 v16, v16, v37
        v_pk_add_f16 v17, v17, v37
        v_pk_add_f16 v18, v18, v37
        v_pk_add_f16 v19, v19, v37
        v_pk_add_f16 v20, v20, v37
        v_pk_add_f16 v21, v21, v37
        // the two scales and the two minima this lane's pair of sub-blocks carries
        v_cndmask_b32 v51, v87, v85, s17
        v_cndmask_b32 v52, v87, v86, s17
        v_bfe_u32 v53, v51, v42, v48
        v_bfe_u32 v13, v85, v46, v49
        v_lshl_or_b32 v53, v13, 4, v53
        v_bfe_u32 v54, v51, v43, v48
        v_bfe_u32 v13, v85, v47, v49
        v_lshl_or_b32 v54, v13, 4, v54
        v_bfe_u32 v55, v52, v44, v48
        v_bfe_u32 v13, v86, v46, v49
        v_lshl_or_b32 v55, v13, 4, v55
        v_bfe_u32 v56, v52, v45, v48
        v_bfe_u32 v13, v86, v47, v49
        v_lshl_or_b32 v56, v13, 4, v56
        v_cvt_f32_f16 v57, v84
        v_lshrrev_b32 v13, 16, v84
        v_cvt_f32_f16 v58, v13
        v_cvt_f32_u32 v53, v53
        v_cvt_f32_u32 v54, v54
        v_cvt_f32_u32 v55, v55
        v_cvt_f32_u32 v56, v56
        v_mul_f32 v53, v57, v53
        v_mul_f32 v54, v57, v54
        v_mul_f32 v55, v58, v55
        v_mul_f32 v56, v58, v56
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v76, v9
        v_dot2_f32_f16 v9, v15, v77, v9
        v_dot2_f32_f16 v9, v16, v78, v9
        v_dot2_f32_f16 v9, v17, v79, v9
        v_dot2_f32_f16 v10, v18, v80, v10
        v_dot2_f32_f16 v10, v19, v81, v10
        v_dot2_f32_f16 v10, v20, v82, v10
        v_dot2_f32_f16 v10, v21, v83, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v76, v34
        v_dot2_f32_f16 v34, v73, v77, v34
        v_dot2_f32_f16 v34, v73, v78, v34
        v_dot2_f32_f16 v34, v73, v79, v34
        v_dot2_f32_f16 v35, v73, v80, v35
        v_dot2_f32_f16 v35, v73, v81, v35
        v_dot2_f32_f16 v35, v73, v82, v35
        v_dot2_f32_f16 v35, v73, v83, v35
        v_fmac_f32 v8, v53, v9
        v_fma_f32 v8, v55, -v34, v8
        v_fmac_f32 v8, v54, v10
        v_fma_f32 v8, v56, -v35, v8
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v112, v9
        v_dot2_f32_f16 v9, v15, v113, v9
        v_dot2_f32_f16 v9, v16, v114, v9
        v_dot2_f32_f16 v9, v17, v115, v9
        v_dot2_f32_f16 v10, v18, v116, v10
        v_dot2_f32_f16 v10, v19, v117, v10
        v_dot2_f32_f16 v10, v20, v118, v10
        v_dot2_f32_f16 v10, v21, v119, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v112, v34
        v_dot2_f32_f16 v34, v73, v113, v34
        v_dot2_f32_f16 v34, v73, v114, v34
        v_dot2_f32_f16 v34, v73, v115, v34
        v_dot2_f32_f16 v35, v73, v116, v35
        v_dot2_f32_f16 v35, v73, v117, v35
        v_dot2_f32_f16 v35, v73, v118, v35
        v_dot2_f32_f16 v35, v73, v119, v35
        v_fmac_f32 v120, v53, v9
        v_fma_f32 v120, v55, -v34, v120
        v_fmac_f32 v120, v54, v10
        v_fma_f32 v120, v56, -v35, v120
        s_wait_alu 0xfffe
        s_add_u32 s16, s16, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s18
        s_cbranch_scc1 .Ltriple
.Ltail:
        s_mul_i32 s19, s18, 3
        s_sub_u32 s19, s10, s19
        s_mov_b32 s16, 0
.Lone:
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s16, s19
        s_cbranch_scc0 .Ldone
        global_load_dwordx4 v[30:33], v6, s[6:7]
        global_load_dwordx2 v[11:12], v4, s[6:7]
        global_load_dwordx4 v[22:25], v7, s[8:9]
        global_load_dwordx4 v[26:29], v7, s[8:9] offset:64
        global_load_dwordx4 v[96:99], v121, s[8:9]
        global_load_dwordx4 v[100:103], v121, s[8:9] offset:64
        v_add_u32 v4, 4608, v4
        v_add_u32 v6, 4608, v6
        v_add_u32 v7, 512, v7
        v_add_u32 v121, 512, v121
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // A nibble in the mantissa field of a half with exponent seed 0x6400 reads back
        // as 1024 + q exactly, and one mask reaches bytes zero and two of a word, so what
        // this produces is the order the token is stored in. The seed is removed before
        // the scale is applied, not folded into a term afterwards.
        v_and_or_b32 v14, v11, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v11
        v_and_or_b32 v15, v13, 0x000f000f, v36
        v_and_or_b32 v16, v12, 0x000f000f, v36
        v_lshrrev_b32 v13, 8, v12
        v_and_or_b32 v17, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v11
        v_and_or_b32 v18, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v11
        v_and_or_b32 v19, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 4, v12
        v_and_or_b32 v20, v13, 0x000f000f, v36
        v_lshrrev_b32 v13, 12, v12
        v_and_or_b32 v21, v13, 0x000f000f, v36
        v_pk_add_f16 v14, v14, v37
        v_pk_add_f16 v15, v15, v37
        v_pk_add_f16 v16, v16, v37
        v_pk_add_f16 v17, v17, v37
        v_pk_add_f16 v18, v18, v37
        v_pk_add_f16 v19, v19, v37
        v_pk_add_f16 v20, v20, v37
        v_pk_add_f16 v21, v21, v37
        // the two scales and the two minima this lane's pair of sub-blocks carries
        v_cndmask_b32 v51, v33, v31, s17
        v_cndmask_b32 v52, v33, v32, s17
        v_bfe_u32 v53, v51, v42, v48
        v_bfe_u32 v13, v31, v46, v49
        v_lshl_or_b32 v53, v13, 4, v53
        v_bfe_u32 v54, v51, v43, v48
        v_bfe_u32 v13, v31, v47, v49
        v_lshl_or_b32 v54, v13, 4, v54
        v_bfe_u32 v55, v52, v44, v48
        v_bfe_u32 v13, v32, v46, v49
        v_lshl_or_b32 v55, v13, 4, v55
        v_bfe_u32 v56, v52, v45, v48
        v_bfe_u32 v13, v32, v47, v49
        v_lshl_or_b32 v56, v13, 4, v56
        v_cvt_f32_f16 v57, v30
        v_lshrrev_b32 v13, 16, v30
        v_cvt_f32_f16 v58, v13
        v_cvt_f32_u32 v53, v53
        v_cvt_f32_u32 v54, v54
        v_cvt_f32_u32 v55, v55
        v_cvt_f32_u32 v56, v56
        v_mul_f32 v53, v57, v53
        v_mul_f32 v54, v57, v54
        v_mul_f32 v55, v58, v55
        v_mul_f32 v56, v58, v56
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v22, v9
        v_dot2_f32_f16 v9, v15, v23, v9
        v_dot2_f32_f16 v9, v16, v24, v9
        v_dot2_f32_f16 v9, v17, v25, v9
        v_dot2_f32_f16 v10, v18, v26, v10
        v_dot2_f32_f16 v10, v19, v27, v10
        v_dot2_f32_f16 v10, v20, v28, v10
        v_dot2_f32_f16 v10, v21, v29, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v22, v34
        v_dot2_f32_f16 v34, v73, v23, v34
        v_dot2_f32_f16 v34, v73, v24, v34
        v_dot2_f32_f16 v34, v73, v25, v34
        v_dot2_f32_f16 v35, v73, v26, v35
        v_dot2_f32_f16 v35, v73, v27, v35
        v_dot2_f32_f16 v35, v73, v28, v35
        v_dot2_f32_f16 v35, v73, v29, v35
        v_fmac_f32 v8, v53, v9
        v_fma_f32 v8, v55, -v34, v8
        v_fmac_f32 v8, v54, v10
        v_fma_f32 v8, v56, -v35, v8
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_dot2_f32_f16 v9, v14, v96, v9
        v_dot2_f32_f16 v9, v15, v97, v9
        v_dot2_f32_f16 v9, v16, v98, v9
        v_dot2_f32_f16 v9, v17, v99, v9
        v_dot2_f32_f16 v10, v18, v100, v10
        v_dot2_f32_f16 v10, v19, v101, v10
        v_dot2_f32_f16 v10, v20, v102, v10
        v_dot2_f32_f16 v10, v21, v103, v10
        // The minimum is a term of its own, so the sum of the token over each group is
        // needed beside the sum of the products.
        v_dot2_f32_f16 v34, v73, v96, v34
        v_dot2_f32_f16 v34, v73, v97, v34
        v_dot2_f32_f16 v34, v73, v98, v34
        v_dot2_f32_f16 v34, v73, v99, v34
        v_dot2_f32_f16 v35, v73, v100, v35
        v_dot2_f32_f16 v35, v73, v101, v35
        v_dot2_f32_f16 v35, v73, v102, v35
        v_dot2_f32_f16 v35, v73, v103, v35
        v_fmac_f32 v120, v53, v9
        v_fma_f32 v120, v55, -v34, v120
        v_fmac_f32 v120, v54, v10
        v_fma_f32 v120, v56, -v35, v120
        s_add_u32 s16, s16, 1
        s_branch .Lone
.Ldone:
        v_add_f32_dpp v8, v8, v8 row_shl:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_shl:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_shl:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v8, v8, v8 row_shl:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v120, v120, v120 row_shl:8 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v120, v120, v120 row_shl:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v120, v120, v120 row_shl:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp v120, v120, v120 row_shl:1 row_mask:0xf bank_mask:0xf
        // One lane of the sixteen carries the finished sum, and it is the one that stores.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v8, s[4:5]
        v_mad_u32_u24 v4, 1, s21, v5
        global_store_dword v4, v120, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
