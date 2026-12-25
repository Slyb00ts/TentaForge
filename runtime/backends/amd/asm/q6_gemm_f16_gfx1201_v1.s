// =============================================================================
// File: q6_gemm_f16_gfx1201_v1.s
// Description: gfx1201 Q6_K matrix product on half-precision WMMA. The six-bit weight is assembled in the mantissa field of a half-precision number, the exponent seed and the Q6_K bias of thirty-two are removed in one exact packed add, and the group scale is applied by one packed multiply, so a single accumulator carries the whole contraction with no rescale epilogue.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_gemm_f16_gfx1201_v1.s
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
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 6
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
        v_and_b32 v150, 7, v2
        v_mul_u32_u24 v148, 16, v150
        v_add_u32 v148, s17, v148
        v_lshrrev_b32 v149, 3, v2
        v_mul_u32_u24 v149, 64, v149
        v_add_u32 v149, s19, v149
        v_mov_b32 v136, 0x64006400
        v_mov_b32 v137, 0xe420e420
        v_lshlrev_b32 v151, 3, v4
        v_add_u32 v150, v148, v3
        v_lshrrev_b32 v154, s25, v150
        v_mul_lo_u32 v138, s18, v154
        v_and_b32 v154, s27, v150
        v_mul_u32_u24 v154, 210, v154
        v_add_u32 v138, v154, v138
        v_add_u32 v139, v151, v138
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v152, 4, v1
        v_lshrrev_b32 v153, 4, v149
        v_add_u32 v150, 0, v153
        v_mul_lo_u32 v140, s20, v150
        v_add_u32 v140, v152, v140
        v_add_u32 v144, 0x1000, v140
        v_add_u32 v150, 1, v153
        v_mul_lo_u32 v141, s20, v150
        v_add_u32 v141, v152, v141
        v_add_u32 v145, 0x1000, v141
        v_add_u32 v150, 2, v153
        v_mul_lo_u32 v142, s20, v150
        v_add_u32 v142, v152, v142
        v_add_u32 v146, 0x1000, v142
        v_add_u32 v150, 3, v153
        v_mul_lo_u32 v143, s20, v150
        v_add_u32 v143, v152, v143
        v_add_u32 v147, 0x1000, v143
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
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        v_mov_b32 v108, 0
        v_mov_b32 v109, 0
        v_mov_b32 v110, 0
        v_mov_b32 v111, 0
        v_mov_b32 v112, 0
        v_mov_b32 v113, 0
        v_mov_b32 v114, 0
        v_mov_b32 v115, 0
        v_mov_b32 v116, 0
        v_mov_b32 v117, 0
        v_mov_b32 v118, 0
        v_mov_b32 v119, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // sixteen signed group scales and the super-block scale of this lane's row
        global_load_dwordx4 v[150:153], v138, s[6:7] offset:192
        global_load_u16 v154, v138, s[6:7] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_f32_f16 v154, v154
        v_bfe_i32 v120, v150, 0, 8
        v_bfe_i32 v121, v150, 8, 8
        v_bfe_i32 v122, v150, 16, 8
        v_bfe_i32 v123, v150, 24, 8
        v_bfe_i32 v124, v151, 0, 8
        v_bfe_i32 v125, v151, 8, 8
        v_bfe_i32 v126, v151, 16, 8
        v_bfe_i32 v127, v151, 24, 8
        v_bfe_i32 v128, v152, 0, 8
        v_bfe_i32 v129, v152, 8, 8
        v_bfe_i32 v130, v152, 16, 8
        v_bfe_i32 v131, v152, 24, 8
        v_bfe_i32 v132, v153, 0, 8
        v_bfe_i32 v133, v153, 8, 8
        v_bfe_i32 v134, v153, 16, 8
        v_bfe_i32 v135, v153, 24, 8
        v_cvt_f32_i32 v120, v120
        v_cvt_f32_i32 v121, v121
        v_cvt_f32_i32 v122, v122
        v_cvt_f32_i32 v123, v123
        v_cvt_f32_i32 v124, v124
        v_cvt_f32_i32 v125, v125
        v_cvt_f32_i32 v126, v126
        v_cvt_f32_i32 v127, v127
        v_cvt_f32_i32 v128, v128
        v_cvt_f32_i32 v129, v129
        v_cvt_f32_i32 v130, v130
        v_cvt_f32_i32 v131, v131
        v_cvt_f32_i32 v132, v132
        v_cvt_f32_i32 v133, v133
        v_cvt_f32_i32 v134, v134
        v_cvt_f32_i32 v135, v135
        v_mul_f32 v120, v154, v120
        v_mul_f32 v121, v154, v121
        v_mul_f32 v122, v154, v122
        v_mul_f32 v123, v154, v123
        v_mul_f32 v124, v154, v124
        v_mul_f32 v125, v154, v125
        v_mul_f32 v126, v154, v126
        v_mul_f32 v127, v154, v127
        v_mul_f32 v128, v154, v128
        v_mul_f32 v129, v154, v129
        v_mul_f32 v130, v154, v130
        v_mul_f32 v131, v154, v131
        v_mul_f32 v132, v154, v132
        v_mul_f32 v133, v154, v133
        v_mul_f32 v134, v154, v134
        v_mul_f32 v135, v154, v135
        // two half blocks of a hundred and twenty-eight elements
        global_load_dwordx2 v[8:9], v139, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v139, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v139, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v139, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v139, s[6:7] offset:128
        global_load_dwordx2 v[18:19], v139, s[6:7] offset:144
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v140, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v141, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v142, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v143, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v140, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v141, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v142, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v143, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v140, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v141, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v142, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v143, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v140, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v141, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v142, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v143, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v136
        v_and_or_b32 v22, v9, s22, v136
        v_lshrrev_b32 v154, 8, v8
        v_lshrrev_b32 v155, 8, v9
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v16
        v_lshlrev_b32 v157, 4, v17
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v16
        v_lshrrev_b32 v159, 4, v17
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v120
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[24:27], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[28:31], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[36:39], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v136
        v_and_or_b32 v22, v11, s22, v136
        v_lshrrev_b32 v154, 8, v10
        v_lshrrev_b32 v155, 8, v11
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v18
        v_lshlrev_b32 v157, 4, v19
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v18
        v_lshrrev_b32 v159, 4, v19
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v121
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[44:47], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[52:55], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v152, 2, v16
        v_lshrrev_b32 v153, 2, v17
        v_and_or_b32 v20, v12, s22, v136
        v_and_or_b32 v22, v13, s22, v136
        v_lshrrev_b32 v154, 8, v12
        v_lshrrev_b32 v155, 8, v13
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v122
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[56:59], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[60:63], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[68:71], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v152, 2, v18
        v_lshrrev_b32 v153, 2, v19
        v_and_or_b32 v20, v14, s22, v136
        v_and_or_b32 v22, v15, s22, v136
        v_lshrrev_b32 v154, 8, v14
        v_lshrrev_b32 v155, 8, v15
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v123
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[72:75], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[76:79], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[84:87], v[112:119]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v140, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v141, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v142, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v143, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v140, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v141, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v142, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v143, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v140, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v141, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v142, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v143, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v140, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v141, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v142, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v143, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v8
        v_lshrrev_b32 v151, 4, v9
        v_lshrrev_b32 v152, 4, v16
        v_lshrrev_b32 v153, 4, v17
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v124
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[24:27], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[28:31], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[36:39], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v10
        v_lshrrev_b32 v151, 4, v11
        v_lshrrev_b32 v152, 4, v18
        v_lshrrev_b32 v153, 4, v19
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v125
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[44:47], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[52:55], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v12
        v_lshrrev_b32 v151, 4, v13
        v_lshrrev_b32 v152, 6, v16
        v_lshrrev_b32 v153, 6, v17
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v126
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[56:59], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[60:63], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[68:71], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v14
        v_lshrrev_b32 v151, 4, v15
        v_lshrrev_b32 v152, 6, v18
        v_lshrrev_b32 v153, 6, v19
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v127
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[72:75], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[76:79], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[84:87], v[112:119]
        global_load_dwordx2 v[8:9], v139, s[6:7] offset:64
        global_load_dwordx2 v[10:11], v139, s[6:7] offset:80
        global_load_dwordx2 v[12:13], v139, s[6:7] offset:96
        global_load_dwordx2 v[14:15], v139, s[6:7] offset:112
        global_load_dwordx2 v[16:17], v139, s[6:7] offset:160
        global_load_dwordx2 v[18:19], v139, s[6:7] offset:176
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v144, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v145, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v146, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v147, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v144, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v145, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v146, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v147, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v144, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v145, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v146, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v147, s[8:9] offset:1024
        global_load_dwordx4 v[72:75], v144, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v145, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v146, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v147, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v8, s22, v136
        v_and_or_b32 v22, v9, s22, v136
        v_lshrrev_b32 v154, 8, v8
        v_lshrrev_b32 v155, 8, v9
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v16
        v_lshlrev_b32 v157, 4, v17
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v16
        v_lshrrev_b32 v159, 4, v17
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v128
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[24:27], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[28:31], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[36:39], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_and_or_b32 v20, v10, s22, v136
        v_and_or_b32 v22, v11, s22, v136
        v_lshrrev_b32 v154, 8, v10
        v_lshrrev_b32 v155, 8, v11
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v18
        v_lshlrev_b32 v157, 4, v19
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v18
        v_lshrrev_b32 v159, 4, v19
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v129
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[44:47], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[52:55], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v152, 2, v16
        v_lshrrev_b32 v153, 2, v17
        v_and_or_b32 v20, v12, s22, v136
        v_and_or_b32 v22, v13, s22, v136
        v_lshrrev_b32 v154, 8, v12
        v_lshrrev_b32 v155, 8, v13
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v130
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[56:59], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[60:63], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[68:71], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v152, 2, v18
        v_lshrrev_b32 v153, 2, v19
        v_and_or_b32 v20, v14, s22, v136
        v_and_or_b32 v22, v15, s22, v136
        v_lshrrev_b32 v154, 8, v14
        v_lshrrev_b32 v155, 8, v15
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v131
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[72:75], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[76:79], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[84:87], v[112:119]
        // Every group this bank holds is issued before any of them is waited
        // on, so the half-block stops on memory 8 / groups_held times rather
        // than once per pair. The load counter cannot skip an earlier request,
        // so the wait that follows covers all of them at once.
        global_load_dwordx4 v[24:27], v144, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v145, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v146, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v147, s[8:9] offset:2048
        global_load_dwordx4 v[40:43], v144, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v145, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v146, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v147, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v144, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v145, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v146, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v147, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v144, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v145, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v146, s[8:9] offset:3584
        global_load_dwordx4 v[84:87], v147, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v8
        v_lshrrev_b32 v151, 4, v9
        v_lshrrev_b32 v152, 4, v16
        v_lshrrev_b32 v153, 4, v17
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v132
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[24:27], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[28:31], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[32:35], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[36:39], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v10
        v_lshrrev_b32 v151, 4, v11
        v_lshrrev_b32 v152, 4, v18
        v_lshrrev_b32 v153, 4, v19
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v133
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[44:47], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[48:51], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[52:55], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v12
        v_lshrrev_b32 v151, 4, v13
        v_lshrrev_b32 v152, 6, v16
        v_lshrrev_b32 v153, 6, v17
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v134
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[56:59], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[60:63], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[64:67], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[68:71], v[112:119]
        // Six bits are assembled in place: the low nibble against the exponent seed,
        // then the upper pair merged into bits four and five of the same mantissa.
        // Both source words keep their own temporary, because sharing one would
        // chain what are two independent groups of work.
        v_lshrrev_b32 v150, 4, v14
        v_lshrrev_b32 v151, 4, v15
        v_lshrrev_b32 v152, 6, v18
        v_lshrrev_b32 v153, 6, v19
        v_and_or_b32 v20, v150, s22, v136
        v_and_or_b32 v22, v151, s22, v136
        v_lshrrev_b32 v154, 8, v150
        v_lshrrev_b32 v155, 8, v151
        v_and_or_b32 v21, v154, s22, v136
        v_and_or_b32 v23, v155, s22, v136
        v_lshlrev_b32 v156, 4, v152
        v_lshlrev_b32 v157, 4, v153
        v_and_or_b32 v20, v156, s23, v20
        v_and_or_b32 v22, v157, s23, v22
        v_lshrrev_b32 v158, 4, v152
        v_lshrrev_b32 v159, 4, v153
        v_and_or_b32 v21, v158, s23, v21
        v_and_or_b32 v23, v159, s23, v23
        v_cvt_f16_f32 v160, v135
        v_pk_add_f16 v20, v20, v137
        v_pk_add_f16 v21, v21, v137
        v_pk_add_f16 v22, v22, v137
        v_pk_add_f16 v23, v23, v137
        v_pk_mul_f16 v20, v20, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v21, v21, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v22, v22, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v23, v23, v160 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[88:95], v[20:23], v[72:75], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[20:23], v[76:79], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[20:23], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[20:23], v[84:87], v[112:119]
        v_add_u32 v138, s26, v138
        v_add_u32 v139, s26, v139
        v_add_u32 v140, 8192, v140
        v_add_u32 v144, 8192, v144
        v_add_u32 v141, 8192, v141
        v_add_u32 v145, 8192, v145
        v_add_u32 v142, 8192, v142
        v_add_u32 v146, 8192, v146
        v_add_u32 v143, 8192, v143
        v_add_u32 v147, 8192, v147
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v152, 3, v4
        v_add_u32 v150, v149, v3
        v_mul_lo_u32 v150, s11, v150
        v_add_u32 v151, v148, v152
        v_add_u32 v150, v151, v150
        v_lshlrev_b32 v150, 2, v150
        global_store_dwordx4 v150, v[88:91], s[4:5]
        global_store_dwordx4 v150, v[92:95], s[4:5] offset:16
        v_add_u32 v150, v149, v3
        v_add_u32 v150, 16, v150
        v_mul_lo_u32 v150, s11, v150
        v_add_u32 v151, v148, v152
        v_add_u32 v150, v151, v150
        v_lshlrev_b32 v150, 2, v150
        global_store_dwordx4 v150, v[96:99], s[4:5]
        global_store_dwordx4 v150, v[100:103], s[4:5] offset:16
        v_add_u32 v150, v149, v3
        v_add_u32 v150, 32, v150
        v_mul_lo_u32 v150, s11, v150
        v_add_u32 v151, v148, v152
        v_add_u32 v150, v151, v150
        v_lshlrev_b32 v150, 2, v150
        global_store_dwordx4 v150, v[104:107], s[4:5]
        global_store_dwordx4 v150, v[108:111], s[4:5] offset:16
        v_add_u32 v150, v149, v3
        v_add_u32 v150, 48, v150
        v_mul_lo_u32 v150, s11, v150
        v_add_u32 v151, v148, v152
        v_add_u32 v150, v151, v150
        v_lshlrev_b32 v150, 2, v150
        global_store_dwordx4 v150, v[112:115], s[4:5]
        global_store_dwordx4 v150, v[116:119], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
