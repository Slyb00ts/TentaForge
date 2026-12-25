// =============================================================================
// File: q6_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 Q6_K matrix product on half-precision WMMA. The six-bit weight is assembled in the mantissa field of a half-precision number, the exponent seed and the Q6_K bias of thirty-two are removed in one exact packed add, and the group scale is applied by one packed multiply, so a single accumulator carries the whole contraction with no rescale epilogue.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_gemm_f16_t32_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v130, 1, v2
        v_mul_u32_u24 v128, 16, v130
        v_add_u32 v128, s17, v128
        v_lshrrev_b32 v129, 1, v2
        v_mul_u32_u24 v129, 32, v129
        v_add_u32 v129, s19, v129
        v_mov_b32 v120, 0x64006400
        v_mov_b32 v121, 0xe420e420
        v_lshlrev_b32 v131, 3, v4
        v_add_u32 v130, v128, v3
        v_lshrrev_b32 v134, s25, v130
        v_mul_lo_u32 v122, s18, v134
        v_and_b32 v134, s27, v130
        v_mul_u32_u24 v134, 210, v134
        v_add_u32 v122, v134, v122
        v_add_u32 v123, v131, v122
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v132, 4, v1
        v_lshrrev_b32 v133, 4, v129
        v_add_u32 v130, 0, v133
        v_mul_lo_u32 v124, s20, v130
        v_add_u32 v124, v132, v124
        v_add_u32 v126, 0x1000, v124
        v_add_u32 v130, 1, v133
        v_mul_lo_u32 v125, s20, v130
        v_add_u32 v125, v132, v125
        v_add_u32 v127, 0x1000, v125
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // sixteen signed group scales and the super-block scale of this lane's row
        global_load_dwordx4 v[130:133], v122, s[6:7] offset:192
        global_load_u16 v134, v122, s[6:7] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v134, v134
        v_bfe_i32 v104, v130, 0, 8
        v_bfe_i32 v105, v130, 8, 8
        v_bfe_i32 v106, v130, 16, 8
        v_bfe_i32 v107, v130, 24, 8
        v_bfe_i32 v108, v131, 0, 8
        v_bfe_i32 v109, v131, 8, 8
        v_bfe_i32 v110, v131, 16, 8
        v_bfe_i32 v111, v131, 24, 8
        v_bfe_i32 v112, v132, 0, 8
        v_bfe_i32 v113, v132, 8, 8
        v_bfe_i32 v114, v132, 16, 8
        v_bfe_i32 v115, v132, 24, 8
        v_bfe_i32 v116, v133, 0, 8
        v_bfe_i32 v117, v133, 8, 8
        v_bfe_i32 v118, v133, 16, 8
        v_bfe_i32 v119, v133, 24, 8
        v_cvt_f32_i32 v104, v104
        v_cvt_f32_i32 v105, v105
        v_cvt_f32_i32 v106, v106
        v_cvt_f32_i32 v107, v107
        v_cvt_f32_i32 v108, v108
        v_cvt_f32_i32 v109, v109
        v_cvt_f32_i32 v110, v110
        v_cvt_f32_i32 v111, v111
        v_cvt_f32_i32 v112, v112
        v_cvt_f32_i32 v113, v113
        v_cvt_f32_i32 v114, v114
        v_cvt_f32_i32 v115, v115
        v_cvt_f32_i32 v116, v116
        v_cvt_f32_i32 v117, v117
        v_cvt_f32_i32 v118, v118
        v_cvt_f32_i32 v119, v119
        v_mul_f32 v104, v134, v104
        v_mul_f32 v105, v134, v105
        v_mul_f32 v106, v134, v106
        v_mul_f32 v107, v134, v107
        v_mul_f32 v108, v134, v108
        v_mul_f32 v109, v134, v109
        v_mul_f32 v110, v134, v110
        v_mul_f32 v111, v134, v111
        v_mul_f32 v112, v134, v112
        v_mul_f32 v113, v134, v113
        v_mul_f32 v114, v134, v114
        v_mul_f32 v115, v134, v115
        v_mul_f32 v116, v134, v116
        v_mul_f32 v117, v134, v117
        v_mul_f32 v118, v134, v118
        v_mul_f32 v119, v134, v119
        // two half blocks of a hundred and twenty-eight elements
        global_load_dwordx2 v[8:9], v123, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v123, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v123, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v123, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v123, s[6:7] offset:128
        global_load_dwordx2 v[18:19], v123, s[6:7] offset:144
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v124, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v125, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v124, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v125, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v124, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v125, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v124, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v125, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v124, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v125, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v124, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v125, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v124, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v125, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v124, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v125, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v120
        v_and_or_b32 v22, v9, s22, v120
        v_lshrrev_b32 v134, 8, v8
        v_lshrrev_b32 v135, 8, v9
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v16
        v_lshlrev_b32 v137, 4, v17
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v16
        v_lshrrev_b32 v139, 4, v17
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v104
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[24:27], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[28:31], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v120
        v_and_or_b32 v22, v11, s22, v120
        v_lshrrev_b32 v134, 8, v10
        v_lshrrev_b32 v135, 8, v11
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v18
        v_lshlrev_b32 v137, 4, v19
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v18
        v_lshrrev_b32 v139, 4, v19
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v105
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[36:39], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v132, 2, v16
        v_lshrrev_b32 v133, 2, v17
        v_and_or_b32 v20, v12, s22, v120
        v_and_or_b32 v22, v13, s22, v120
        v_lshrrev_b32 v134, 8, v12
        v_lshrrev_b32 v135, 8, v13
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v106
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[44:47], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v132, 2, v18
        v_lshrrev_b32 v133, 2, v19
        v_and_or_b32 v20, v14, s22, v120
        v_and_or_b32 v22, v15, s22, v120
        v_lshrrev_b32 v134, 8, v14
        v_lshrrev_b32 v135, 8, v15
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v107
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[48:51], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[52:55], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v8
        v_lshrrev_b32 v131, 4, v9
        v_lshrrev_b32 v132, 4, v16
        v_lshrrev_b32 v133, 4, v17
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v108
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[56:59], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[60:63], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v10
        v_lshrrev_b32 v131, 4, v11
        v_lshrrev_b32 v132, 4, v18
        v_lshrrev_b32 v133, 4, v19
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v109
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[64:67], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[68:71], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v12
        v_lshrrev_b32 v131, 4, v13
        v_lshrrev_b32 v132, 6, v16
        v_lshrrev_b32 v133, 6, v17
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v110
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[72:75], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[76:79], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v14
        v_lshrrev_b32 v131, 4, v15
        v_lshrrev_b32 v132, 6, v18
        v_lshrrev_b32 v133, 6, v19
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v111
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[80:83], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[84:87], v[96:103]
        global_load_dwordx2 v[8:9], v123, s[6:7] offset:64
        global_load_dwordx2 v[10:11], v123, s[6:7] offset:80
        global_load_dwordx2 v[12:13], v123, s[6:7] offset:96
        global_load_dwordx2 v[14:15], v123, s[6:7] offset:112
        global_load_dwordx2 v[16:17], v123, s[6:7] offset:160
        global_load_dwordx2 v[18:19], v123, s[6:7] offset:176
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v126, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v127, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v126, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v127, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v126, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v127, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v126, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v127, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v126, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v127, s[8:9] offset:2048
        global_load_dwordx4 v[64:67], v126, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v127, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v126, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v127, s[8:9] offset:3072
        global_load_dwordx4 v[80:83], v126, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v127, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v120
        v_and_or_b32 v22, v9, s22, v120
        v_lshrrev_b32 v134, 8, v8
        v_lshrrev_b32 v135, 8, v9
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v16
        v_lshlrev_b32 v137, 4, v17
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v16
        v_lshrrev_b32 v139, 4, v17
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v112
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[24:27], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[28:31], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v120
        v_and_or_b32 v22, v11, s22, v120
        v_lshrrev_b32 v134, 8, v10
        v_lshrrev_b32 v135, 8, v11
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v18
        v_lshlrev_b32 v137, 4, v19
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v18
        v_lshrrev_b32 v139, 4, v19
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v113
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[32:35], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[36:39], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v132, 2, v16
        v_lshrrev_b32 v133, 2, v17
        v_and_or_b32 v20, v12, s22, v120
        v_and_or_b32 v22, v13, s22, v120
        v_lshrrev_b32 v134, 8, v12
        v_lshrrev_b32 v135, 8, v13
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v114
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[44:47], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v132, 2, v18
        v_lshrrev_b32 v133, 2, v19
        v_and_or_b32 v20, v14, s22, v120
        v_and_or_b32 v22, v15, s22, v120
        v_lshrrev_b32 v134, 8, v14
        v_lshrrev_b32 v135, 8, v15
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v115
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[48:51], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[52:55], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v8
        v_lshrrev_b32 v131, 4, v9
        v_lshrrev_b32 v132, 4, v16
        v_lshrrev_b32 v133, 4, v17
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v116
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[56:59], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[60:63], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v10
        v_lshrrev_b32 v131, 4, v11
        v_lshrrev_b32 v132, 4, v18
        v_lshrrev_b32 v133, 4, v19
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v117
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[64:67], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[68:71], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v12
        v_lshrrev_b32 v131, 4, v13
        v_lshrrev_b32 v132, 6, v16
        v_lshrrev_b32 v133, 6, v17
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v118
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[72:75], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[76:79], v[96:103]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v130, 4, v14
        v_lshrrev_b32 v131, 4, v15
        v_lshrrev_b32 v132, 6, v18
        v_lshrrev_b32 v133, 6, v19
        v_and_or_b32 v20, v130, s22, v120
        v_and_or_b32 v22, v131, s22, v120
        v_lshrrev_b32 v134, 8, v130
        v_lshrrev_b32 v135, 8, v131
        v_and_or_b32 v21, v134, s22, v120
        v_and_or_b32 v23, v135, s22, v120
        v_lshlrev_b32 v136, 4, v132
        v_lshlrev_b32 v137, 4, v133
        v_and_or_b32 v20, v136, s23, v20
        v_and_or_b32 v22, v137, s23, v22
        v_lshrrev_b32 v138, 4, v132
        v_lshrrev_b32 v139, 4, v133
        v_and_or_b32 v21, v138, s23, v21
        v_and_or_b32 v23, v139, s23, v23
        v_cvt_f16_f32 v140, v119
        v_pk_add_f16 v20, v20, v121
        v_pk_add_f16 v21, v21, v121
        v_pk_add_f16 v22, v22, v121
        v_pk_add_f16 v23, v23, v121
        v_pk_mul_f16 v20, v20, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v140 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v140 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[80:83], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[84:87], v[96:103]
        v_add_u32 v122, s26, v122
        v_add_u32 v123, s26, v123
        v_add_u32 v124, 8192, v124
        v_add_u32 v126, 8192, v126
        v_add_u32 v125, 8192, v125
        v_add_u32 v127, 8192, v127
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v132, 3, v4
        v_add_u32 v130, v129, v3
        v_mul_lo_u32 v130, s11, v130
        v_add_u32 v131, v128, v132
        v_add_u32 v130, v131, v130
        v_lshlrev_b32 v130, 2, v130
        global_store_dwordx4 v130, v[88:91], s[4:5]
        global_store_dwordx4 v130, v[92:95], s[4:5] offset:16
        v_add_u32 v130, v129, v3
        v_add_u32 v130, 16, v130
        v_mul_lo_u32 v130, s11, v130
        v_add_u32 v131, v128, v132
        v_add_u32 v130, v131, v130
        v_lshlrev_b32 v130, 2, v130
        global_store_dwordx4 v130, v[96:99], s[4:5]
        global_store_dwordx4 v130, v[100:103], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
