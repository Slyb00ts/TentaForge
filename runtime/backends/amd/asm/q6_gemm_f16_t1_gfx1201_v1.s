// =============================================================================
// File: q6_gemm_f16_t1_gfx1201_v1.s
// Description: gfx1201 Q6_K matrix product on half-precision WMMA. The six-bit weight is assembled in the mantissa field of a half-precision number, the exponent seed and the Q6_K bias of thirty-two are removed in one exact packed add, and the group scale is applied by one packed multiply, so a single accumulator carries the whole contraction with no rescale epilogue.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_gemm_f16_t1_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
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
        // How many rows of a group hold their steps together is the caller's layout, not
        // this program's: a shift of zero is row-major and anything else is a group stride
        // with an offset inside it. Both callers of this program store differently.
        s_mul_i32 s18, s10, 210
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 210, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        s_mov_b32 s22, 0x000f000f
        s_mov_b32 s23, 0x00300030
        v_and_b32 v64, 1, v2
        v_mul_u32_u24 v62, 16, v64
        v_add_u32 v62, s17, v62
        v_lshrrev_b32 v63, 1, v2
        v_mul_u32_u24 v63, 16, v63
        v_add_u32 v63, s19, v63
        v_mov_b32 v56, 0x64006400
        v_mov_b32 v57, 0xe420e420
        v_lshlrev_b32 v65, 3, v4
        v_add_u32 v64, v62, v3
        v_lshrrev_b32 v68, s25, v64
        v_mul_lo_u32 v58, s18, v68
        v_and_b32 v68, s27, v64
        v_mul_u32_u24 v68, 210, v68
        v_add_u32 v58, v68, v58
        v_add_u32 v59, v65, v58
        // One token, held once: the lane term is which half of the contraction step this
        // lane carries, and every column of the tile reads it.
        v_lshlrev_b32 v60, 4, v4
        v_add_u32 v61, 256, v60
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // sixteen signed group scales and the super-block scale of this lane's row
        global_load_dwordx4 v[64:67], v58, s[6:7] offset:192
        global_load_u16 v68, v58, s[6:7] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v68, v68
        v_bfe_i32 v40, v64, 0, 8
        v_bfe_i32 v41, v64, 8, 8
        v_bfe_i32 v42, v64, 16, 8
        v_bfe_i32 v43, v64, 24, 8
        v_bfe_i32 v44, v65, 0, 8
        v_bfe_i32 v45, v65, 8, 8
        v_bfe_i32 v46, v65, 16, 8
        v_bfe_i32 v47, v65, 24, 8
        v_bfe_i32 v48, v66, 0, 8
        v_bfe_i32 v49, v66, 8, 8
        v_bfe_i32 v50, v66, 16, 8
        v_bfe_i32 v51, v66, 24, 8
        v_bfe_i32 v52, v67, 0, 8
        v_bfe_i32 v53, v67, 8, 8
        v_bfe_i32 v54, v67, 16, 8
        v_bfe_i32 v55, v67, 24, 8
        v_cvt_f32_i32 v40, v40
        v_cvt_f32_i32 v41, v41
        v_cvt_f32_i32 v42, v42
        v_cvt_f32_i32 v43, v43
        v_cvt_f32_i32 v44, v44
        v_cvt_f32_i32 v45, v45
        v_cvt_f32_i32 v46, v46
        v_cvt_f32_i32 v47, v47
        v_cvt_f32_i32 v48, v48
        v_cvt_f32_i32 v49, v49
        v_cvt_f32_i32 v50, v50
        v_cvt_f32_i32 v51, v51
        v_cvt_f32_i32 v52, v52
        v_cvt_f32_i32 v53, v53
        v_cvt_f32_i32 v54, v54
        v_cvt_f32_i32 v55, v55
        v_mul_f32 v40, v68, v40
        v_mul_f32 v41, v68, v41
        v_mul_f32 v42, v68, v42
        v_mul_f32 v43, v68, v43
        v_mul_f32 v44, v68, v44
        v_mul_f32 v45, v68, v45
        v_mul_f32 v46, v68, v46
        v_mul_f32 v47, v68, v47
        v_mul_f32 v48, v68, v48
        v_mul_f32 v49, v68, v49
        v_mul_f32 v50, v68, v50
        v_mul_f32 v51, v68, v51
        v_mul_f32 v52, v68, v52
        v_mul_f32 v53, v68, v53
        v_mul_f32 v54, v68, v54
        v_mul_f32 v55, v68, v55
        // two half blocks of a hundred and twenty-eight elements
        global_load_dwordx2 v[8:9], v59, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v59, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v59, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v59, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v59, s[6:7] offset:128
        global_load_dwordx2 v[18:19], v59, s[6:7] offset:144
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v60, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v60, s[8:9] offset:32
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v56
        v_and_or_b32 v22, v9, s22, v56
        v_lshrrev_b32 v68, 8, v8
        v_lshrrev_b32 v69, 8, v9
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v16
        v_lshlrev_b32 v71, 4, v17
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v16
        v_lshrrev_b32 v73, 4, v17
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v40
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v56
        v_and_or_b32 v22, v11, s22, v56
        v_lshrrev_b32 v68, 8, v10
        v_lshrrev_b32 v69, 8, v11
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v18
        v_lshlrev_b32 v71, 4, v19
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v18
        v_lshrrev_b32 v73, 4, v19
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v41
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v60, s[8:9] offset:64
        global_load_dwordx4 v[28:31], v60, s[8:9] offset:96
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v16
        v_lshrrev_b32 v67, 2, v17
        v_and_or_b32 v20, v12, s22, v56
        v_and_or_b32 v22, v13, s22, v56
        v_lshrrev_b32 v68, 8, v12
        v_lshrrev_b32 v69, 8, v13
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v42
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v18
        v_lshrrev_b32 v67, 2, v19
        v_and_or_b32 v20, v14, s22, v56
        v_and_or_b32 v22, v15, s22, v56
        v_lshrrev_b32 v68, 8, v14
        v_lshrrev_b32 v69, 8, v15
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v43
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v60, s[8:9] offset:128
        global_load_dwordx4 v[28:31], v60, s[8:9] offset:160
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v8
        v_lshrrev_b32 v65, 4, v9
        v_lshrrev_b32 v66, 4, v16
        v_lshrrev_b32 v67, 4, v17
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v44
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v10
        v_lshrrev_b32 v65, 4, v11
        v_lshrrev_b32 v66, 4, v18
        v_lshrrev_b32 v67, 4, v19
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v45
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v60, s[8:9] offset:192
        global_load_dwordx4 v[28:31], v60, s[8:9] offset:224
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v12
        v_lshrrev_b32 v65, 4, v13
        v_lshrrev_b32 v66, 6, v16
        v_lshrrev_b32 v67, 6, v17
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v46
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v14
        v_lshrrev_b32 v65, 4, v15
        v_lshrrev_b32 v66, 6, v18
        v_lshrrev_b32 v67, 6, v19
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v47
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        global_load_dwordx2 v[8:9], v59, s[6:7] offset:64
        global_load_dwordx2 v[10:11], v59, s[6:7] offset:80
        global_load_dwordx2 v[12:13], v59, s[6:7] offset:96
        global_load_dwordx2 v[14:15], v59, s[6:7] offset:112
        global_load_dwordx2 v[16:17], v59, s[6:7] offset:160
        global_load_dwordx2 v[18:19], v59, s[6:7] offset:176
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v61, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v61, s[8:9] offset:32
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v56
        v_and_or_b32 v22, v9, s22, v56
        v_lshrrev_b32 v68, 8, v8
        v_lshrrev_b32 v69, 8, v9
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v16
        v_lshlrev_b32 v71, 4, v17
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v16
        v_lshrrev_b32 v73, 4, v17
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v48
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v56
        v_and_or_b32 v22, v11, s22, v56
        v_lshrrev_b32 v68, 8, v10
        v_lshrrev_b32 v69, 8, v11
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v18
        v_lshlrev_b32 v71, 4, v19
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v18
        v_lshrrev_b32 v73, 4, v19
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v49
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v61, s[8:9] offset:64
        global_load_dwordx4 v[28:31], v61, s[8:9] offset:96
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v16
        v_lshrrev_b32 v67, 2, v17
        v_and_or_b32 v20, v12, s22, v56
        v_and_or_b32 v22, v13, s22, v56
        v_lshrrev_b32 v68, 8, v12
        v_lshrrev_b32 v69, 8, v13
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v50
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v66, 2, v18
        v_lshrrev_b32 v67, 2, v19
        v_and_or_b32 v20, v14, s22, v56
        v_and_or_b32 v22, v15, s22, v56
        v_lshrrev_b32 v68, 8, v14
        v_lshrrev_b32 v69, 8, v15
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v51
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v61, s[8:9] offset:128
        global_load_dwordx4 v[28:31], v61, s[8:9] offset:160
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v8
        v_lshrrev_b32 v65, 4, v9
        v_lshrrev_b32 v66, 4, v16
        v_lshrrev_b32 v67, 4, v17
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v52
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v10
        v_lshrrev_b32 v65, 4, v11
        v_lshrrev_b32 v66, 4, v18
        v_lshrrev_b32 v67, 4, v19
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v53
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v61, s[8:9] offset:192
        global_load_dwordx4 v[28:31], v61, s[8:9] offset:224
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v12
        v_lshrrev_b32 v65, 4, v13
        v_lshrrev_b32 v66, 6, v16
        v_lshrrev_b32 v67, 6, v17
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v54
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[24:27], v[32:39]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v64, 4, v14
        v_lshrrev_b32 v65, 4, v15
        v_lshrrev_b32 v66, 6, v18
        v_lshrrev_b32 v67, 6, v19
        v_and_or_b32 v20, v64, s22, v56
        v_and_or_b32 v22, v65, s22, v56
        v_lshrrev_b32 v68, 8, v64
        v_lshrrev_b32 v69, 8, v65
        v_and_or_b32 v21, v68, s22, v56
        v_and_or_b32 v23, v69, s22, v56
        v_lshlrev_b32 v70, 4, v66
        v_lshlrev_b32 v71, 4, v67
        v_and_or_b32 v20, v70, s23, v20
        v_and_or_b32 v22, v71, s23, v22
        v_lshrrev_b32 v72, 4, v66
        v_lshrrev_b32 v73, 4, v67
        v_and_or_b32 v21, v72, s23, v21
        v_and_or_b32 v23, v73, s23, v23
        v_cvt_f16_f32 v74, v55
        v_pk_add_f16 v20, v20, v57
        v_pk_add_f16 v21, v21, v57
        v_pk_add_f16 v22, v22, v57
        v_pk_add_f16 v23, v23, v57
        v_pk_mul_f16 v20, v20, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v74 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v74 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[20:23], v[28:31], v[32:39]
        v_add_u32 v58, s26, v58
        v_add_u32 v59, s26, v59
        v_add_u32 v60, 512, v60
        v_add_u32 v61, 512, v61
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written
        // and the buffer downstream holds one token rather than sixteen copies of it.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v66, 3, v4
        v_add_u32 v64, v63, v3
        v_mul_lo_u32 v64, s11, v64
        v_add_u32 v65, v62, v66
        v_add_u32 v64, v65, v64
        v_lshlrev_b32 v64, 2, v64
        global_store_dwordx4 v64, v[32:35], s[4:5]
        global_store_dwordx4 v64, v[36:39], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
