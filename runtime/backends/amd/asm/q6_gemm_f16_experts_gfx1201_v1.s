// =============================================================================
// File: q6_gemm_f16_experts_gfx1201_v1.s
// Description: gfx1201 Q6_K matrix product of the routed experts on half-precision WMMA (ADR-0066): the sixteen-token tile's program over one tile of a pass's expert-sorted rows, reading the plane of the tile's own expert from a per-tile table; every matrix step is the sixteen-token product's, so a row answers the bits that product answers for it over that plane.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_gemm_f16_experts_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        s_load_dwordx2 s[32:33], s[0:1], 0x80
        s_load_dword s34, s[0:1], 0x88
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_lshr_b32 s15, s14, s12
        s_and_b32 s16, s14, s13
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 4
        // the tile's expert, read from the pass's tile table
        s_lshl_b32 s35, s15, 2
        s_add_u32 s32, s32, s35
        s_addc_u32 s33, s33, 0
        s_load_dword s35, s[32:33], 0x0
        s_wait_kmcnt 0x0
        // a tile no rows were sorted into answers nothing
        s_cmp_lg_u32 s35, -1
        s_cbranch_scc1 .Lexpert
        s_endpgm
.Lexpert:
        // the expert's plane: base + expert * plane bytes
        s_mul_i32 s36, s35, s34
        s_mul_hi_u32 s37, s35, s34
        s_add_u32 s6, s6, s36
        s_addc_u32 s7, s7, s37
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
        v_and_b32 v88, 1, v2
        v_mul_u32_u24 v86, 16, v88
        v_add_u32 v86, s17, v86
        v_lshrrev_b32 v87, 1, v2
        v_mul_u32_u24 v87, 16, v87
        v_add_u32 v87, s19, v87
        v_mov_b32 v80, 0x64006400
        v_mov_b32 v81, 0xe420e420
        v_lshlrev_b32 v89, 3, v4
        v_add_u32 v88, v86, v3
        v_lshrrev_b32 v92, s25, v88
        v_mul_lo_u32 v82, s18, v92
        v_and_b32 v92, s27, v88
        v_mul_u32_u24 v92, 210, v92
        v_add_u32 v82, v92, v82
        v_add_u32 v83, v89, v82
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v90, 4, v1
        v_lshrrev_b32 v91, 4, v87
        v_add_u32 v88, 0, v91
        v_mul_lo_u32 v84, s20, v88
        v_add_u32 v84, v90, v84
        v_add_u32 v85, 0x1000, v84
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // sixteen signed group scales and the super-block scale of this lane's row
        global_load_dwordx4 v[88:91], v82, s[6:7] offset:192
        global_load_u16 v92, v82, s[6:7] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v92, v92
        v_bfe_i32 v64, v88, 0, 8
        v_bfe_i32 v65, v88, 8, 8
        v_bfe_i32 v66, v88, 16, 8
        v_bfe_i32 v67, v88, 24, 8
        v_bfe_i32 v68, v89, 0, 8
        v_bfe_i32 v69, v89, 8, 8
        v_bfe_i32 v70, v89, 16, 8
        v_bfe_i32 v71, v89, 24, 8
        v_bfe_i32 v72, v90, 0, 8
        v_bfe_i32 v73, v90, 8, 8
        v_bfe_i32 v74, v90, 16, 8
        v_bfe_i32 v75, v90, 24, 8
        v_bfe_i32 v76, v91, 0, 8
        v_bfe_i32 v77, v91, 8, 8
        v_bfe_i32 v78, v91, 16, 8
        v_bfe_i32 v79, v91, 24, 8
        v_cvt_f32_i32 v64, v64
        v_cvt_f32_i32 v65, v65
        v_cvt_f32_i32 v66, v66
        v_cvt_f32_i32 v67, v67
        v_cvt_f32_i32 v68, v68
        v_cvt_f32_i32 v69, v69
        v_cvt_f32_i32 v70, v70
        v_cvt_f32_i32 v71, v71
        v_cvt_f32_i32 v72, v72
        v_cvt_f32_i32 v73, v73
        v_cvt_f32_i32 v74, v74
        v_cvt_f32_i32 v75, v75
        v_cvt_f32_i32 v76, v76
        v_cvt_f32_i32 v77, v77
        v_cvt_f32_i32 v78, v78
        v_cvt_f32_i32 v79, v79
        v_mul_f32 v64, v92, v64
        v_mul_f32 v65, v92, v65
        v_mul_f32 v66, v92, v66
        v_mul_f32 v67, v92, v67
        v_mul_f32 v68, v92, v68
        v_mul_f32 v69, v92, v69
        v_mul_f32 v70, v92, v70
        v_mul_f32 v71, v92, v71
        v_mul_f32 v72, v92, v72
        v_mul_f32 v73, v92, v73
        v_mul_f32 v74, v92, v74
        v_mul_f32 v75, v92, v75
        v_mul_f32 v76, v92, v76
        v_mul_f32 v77, v92, v77
        v_mul_f32 v78, v92, v78
        v_mul_f32 v79, v92, v79
        // two half blocks of a hundred and twenty-eight elements
        global_load_dwordx2 v[8:9], v83, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v83, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v83, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v83, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v83, s[6:7] offset:128
        global_load_dwordx2 v[18:19], v83, s[6:7] offset:144
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v84, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v84, s[8:9] offset:512
        global_load_dwordx4 v[32:35], v84, s[8:9] offset:1024
        global_load_dwordx4 v[36:39], v84, s[8:9] offset:1536
        global_load_dwordx4 v[40:43], v84, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v84, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v84, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v84, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v80
        v_and_or_b32 v22, v9, s22, v80
        v_lshrrev_b32 v92, 8, v8
        v_lshrrev_b32 v93, 8, v9
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v16
        v_lshlrev_b32 v95, 4, v17
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v16
        v_lshrrev_b32 v97, 4, v17
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v64
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[24:27], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v80
        v_and_or_b32 v22, v11, s22, v80
        v_lshrrev_b32 v92, 8, v10
        v_lshrrev_b32 v93, 8, v11
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v18
        v_lshlrev_b32 v95, 4, v19
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v18
        v_lshrrev_b32 v97, 4, v19
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v65
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[28:31], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v90, 2, v16
        v_lshrrev_b32 v91, 2, v17
        v_and_or_b32 v20, v12, s22, v80
        v_and_or_b32 v22, v13, s22, v80
        v_lshrrev_b32 v92, 8, v12
        v_lshrrev_b32 v93, 8, v13
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v66
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[32:35], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v90, 2, v18
        v_lshrrev_b32 v91, 2, v19
        v_and_or_b32 v20, v14, s22, v80
        v_and_or_b32 v22, v15, s22, v80
        v_lshrrev_b32 v92, 8, v14
        v_lshrrev_b32 v93, 8, v15
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v67
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[36:39], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v8
        v_lshrrev_b32 v89, 4, v9
        v_lshrrev_b32 v90, 4, v16
        v_lshrrev_b32 v91, 4, v17
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v68
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[40:43], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v10
        v_lshrrev_b32 v89, 4, v11
        v_lshrrev_b32 v90, 4, v18
        v_lshrrev_b32 v91, 4, v19
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v69
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[44:47], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v12
        v_lshrrev_b32 v89, 4, v13
        v_lshrrev_b32 v90, 6, v16
        v_lshrrev_b32 v91, 6, v17
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v70
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[48:51], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v14
        v_lshrrev_b32 v89, 4, v15
        v_lshrrev_b32 v90, 6, v18
        v_lshrrev_b32 v91, 6, v19
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v71
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[52:55], v[56:63]
        global_load_dwordx2 v[8:9], v83, s[6:7] offset:64
        global_load_dwordx2 v[10:11], v83, s[6:7] offset:80
        global_load_dwordx2 v[12:13], v83, s[6:7] offset:96
        global_load_dwordx2 v[14:15], v83, s[6:7] offset:112
        global_load_dwordx2 v[16:17], v83, s[6:7] offset:160
        global_load_dwordx2 v[18:19], v83, s[6:7] offset:176
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v85, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v85, s[8:9] offset:512
        global_load_dwordx4 v[32:35], v85, s[8:9] offset:1024
        global_load_dwordx4 v[36:39], v85, s[8:9] offset:1536
        global_load_dwordx4 v[40:43], v85, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v85, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v85, s[8:9] offset:3072
        global_load_dwordx4 v[52:55], v85, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v80
        v_and_or_b32 v22, v9, s22, v80
        v_lshrrev_b32 v92, 8, v8
        v_lshrrev_b32 v93, 8, v9
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v16
        v_lshlrev_b32 v95, 4, v17
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v16
        v_lshrrev_b32 v97, 4, v17
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v72
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[24:27], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v80
        v_and_or_b32 v22, v11, s22, v80
        v_lshrrev_b32 v92, 8, v10
        v_lshrrev_b32 v93, 8, v11
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v18
        v_lshlrev_b32 v95, 4, v19
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v18
        v_lshrrev_b32 v97, 4, v19
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v73
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[28:31], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v90, 2, v16
        v_lshrrev_b32 v91, 2, v17
        v_and_or_b32 v20, v12, s22, v80
        v_and_or_b32 v22, v13, s22, v80
        v_lshrrev_b32 v92, 8, v12
        v_lshrrev_b32 v93, 8, v13
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v74
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[32:35], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v90, 2, v18
        v_lshrrev_b32 v91, 2, v19
        v_and_or_b32 v20, v14, s22, v80
        v_and_or_b32 v22, v15, s22, v80
        v_lshrrev_b32 v92, 8, v14
        v_lshrrev_b32 v93, 8, v15
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v75
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[36:39], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v8
        v_lshrrev_b32 v89, 4, v9
        v_lshrrev_b32 v90, 4, v16
        v_lshrrev_b32 v91, 4, v17
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v76
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[40:43], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v10
        v_lshrrev_b32 v89, 4, v11
        v_lshrrev_b32 v90, 4, v18
        v_lshrrev_b32 v91, 4, v19
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v77
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[44:47], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v12
        v_lshrrev_b32 v89, 4, v13
        v_lshrrev_b32 v90, 6, v16
        v_lshrrev_b32 v91, 6, v17
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v78
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[48:51], v[56:63]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v88, 4, v14
        v_lshrrev_b32 v89, 4, v15
        v_lshrrev_b32 v90, 6, v18
        v_lshrrev_b32 v91, 6, v19
        v_and_or_b32 v20, v88, s22, v80
        v_and_or_b32 v22, v89, s22, v80
        v_lshrrev_b32 v92, 8, v88
        v_lshrrev_b32 v93, 8, v89
        v_and_or_b32 v21, v92, s22, v80
        v_and_or_b32 v23, v93, s22, v80
        v_lshlrev_b32 v94, 4, v90
        v_lshlrev_b32 v95, 4, v91
        v_and_or_b32 v20, v94, s23, v20
        v_and_or_b32 v22, v95, s23, v22
        v_lshrrev_b32 v96, 4, v90
        v_lshrrev_b32 v97, 4, v91
        v_and_or_b32 v21, v96, s23, v21
        v_and_or_b32 v23, v97, s23, v23
        v_cvt_f16_f32 v98, v79
        v_pk_add_f16 v20, v20, v81
        v_pk_add_f16 v21, v21, v81
        v_pk_add_f16 v22, v22, v81
        v_pk_add_f16 v23, v23, v81
        v_pk_mul_f16 v20, v20, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v98 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v98 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[56:63], v[20:23], v[52:55], v[56:63]
        v_add_u32 v82, s26, v82
        v_add_u32 v83, s26, v83
        v_add_u32 v84, 8192, v84
        v_add_u32 v85, 8192, v85
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v90, 3, v4
        v_add_u32 v88, v87, v3
        v_mul_lo_u32 v88, s11, v88
        v_add_u32 v89, v86, v90
        v_add_u32 v88, v89, v88
        v_lshlrev_b32 v88, 2, v88
        global_store_dwordx4 v88, v[56:59], s[4:5]
        global_store_dwordx4 v88, v[60:63], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
