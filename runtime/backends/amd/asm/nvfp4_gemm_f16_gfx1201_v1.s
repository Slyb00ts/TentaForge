// =============================================================================
// File: nvfp4_gemm_f16_gfx1201_v1.s
// Description: gfx1201 NVFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nvfp4_gemm_f16_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 6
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
        v_and_b32 v144, 7, v2
        v_mul_u32_u24 v142, 16, v144
        v_add_u32 v142, s17, v142
        v_lshrrev_b32 v143, 3, v2
        v_mul_u32_u24 v143, 64, v143
        v_add_u32 v143, s19, v143
        // this lane's half of every group: sixty-four bytes a half, after the scales
        v_lshlrev_b32 v145, 6, v4
        v_add_u32 v144, v142, v3
        v_lshrrev_b32 v148, s25, v144
        v_mul_lo_u32 v132, s18, v148
        v_and_b32 v148, s27, v144
        v_mul_u32_u24 v148, 144, v148
        v_add_u32 v132, v148, v132
        v_add_u32 v133, v145, v132
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v146, 4, v1
        v_lshrrev_b32 v147, 4, v143
        v_add_u32 v144, 0, v147
        v_mul_lo_u32 v134, s20, v144
        v_add_u32 v134, v146, v134
        v_add_u32 v138, 0x1000, v134
        v_add_u32 v144, 1, v147
        v_mul_lo_u32 v135, s20, v144
        v_add_u32 v135, v146, v135
        v_add_u32 v139, 0x1000, v135
        v_add_u32 v144, 2, v147
        v_mul_lo_u32 v136, s20, v144
        v_add_u32 v136, v146, v136
        v_add_u32 v140, 0x1000, v136
        v_add_u32 v144, 3, v147
        v_mul_lo_u32 v137, s20, v144
        v_add_u32 v137, v146, v137
        v_add_u32 v141, 0x1000, v137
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // the sixteen E4M3 group scales of this lane's row, exact in single precision,
        // then times the tensor's scale and 2^14
        global_load_dwordx4 v[144:147], v132, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[116:117], v144 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[118:119], v144 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[120:121], v145 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[122:123], v145 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[124:125], v146 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[126:127], v146 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[128:129], v147 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[130:131], v147 op_sel:[1,0]
        v_mul_f32 v116, s24, v116
        v_mul_f32 v117, s24, v117
        v_mul_f32 v118, s24, v118
        v_mul_f32 v119, s24, v119
        v_mul_f32 v120, s24, v120
        v_mul_f32 v121, s24, v121
        v_mul_f32 v122, s24, v122
        v_mul_f32 v123, s24, v123
        v_mul_f32 v124, s24, v124
        v_mul_f32 v125, s24, v125
        v_mul_f32 v126, s24, v126
        v_mul_f32 v127, s24, v127
        v_mul_f32 v128, s24, v128
        v_mul_f32 v129, s24, v129
        v_mul_f32 v130, s24, v130
        v_mul_f32 v131, s24, v131
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v133, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v133, s[6:7] offset:32
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v134, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v135, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v136, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v137, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v134, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v135, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v136, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v137, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v134, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v135, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v136, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v137, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v134, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v135, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v136, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v137, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v8
        v_lshlrev_b32 v149, 12, v8
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v8
        v_lshlrev_b32 v151, 4, v8
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v8
        v_lshlrev_b32 v153, 8, v8
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v8
        v_and_b32 v155, s23, v8
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v116
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[20:23], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[24:27], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[28:31], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[32:35], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v9
        v_lshlrev_b32 v149, 12, v9
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v9
        v_lshlrev_b32 v151, 4, v9
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v9
        v_lshlrev_b32 v153, 8, v9
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v9
        v_and_b32 v155, s23, v9
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v117
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[48:51], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v10
        v_lshlrev_b32 v149, 12, v10
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v10
        v_lshlrev_b32 v151, 4, v10
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v10
        v_lshlrev_b32 v153, 8, v10
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v10
        v_and_b32 v155, s23, v10
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v118
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[52:55], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[64:67], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v11
        v_lshlrev_b32 v149, 12, v11
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v11
        v_lshlrev_b32 v151, 4, v11
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v11
        v_lshlrev_b32 v153, 8, v11
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v11
        v_and_b32 v155, s23, v11
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v119
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[68:71], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[72:75], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[76:79], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[80:83], v[108:115]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v134, s[8:9] offset:2048
        global_load_dwordx4 v[24:27], v135, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v136, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v137, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v134, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v135, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v136, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v137, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v134, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v135, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v136, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v137, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v134, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v135, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v136, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v137, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v12
        v_lshlrev_b32 v149, 12, v12
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v12
        v_lshlrev_b32 v151, 4, v12
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v12
        v_lshlrev_b32 v153, 8, v12
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v12
        v_and_b32 v155, s23, v12
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v120
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[20:23], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[24:27], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[28:31], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[32:35], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v13
        v_lshlrev_b32 v149, 12, v13
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v13
        v_lshlrev_b32 v151, 4, v13
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v13
        v_lshlrev_b32 v153, 8, v13
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v13
        v_and_b32 v155, s23, v13
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v121
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[48:51], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v14
        v_lshlrev_b32 v149, 12, v14
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v14
        v_lshlrev_b32 v151, 4, v14
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v14
        v_lshlrev_b32 v153, 8, v14
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v14
        v_and_b32 v155, s23, v14
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v122
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[52:55], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[64:67], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v15
        v_lshlrev_b32 v149, 12, v15
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v15
        v_lshlrev_b32 v151, 4, v15
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v15
        v_lshlrev_b32 v153, 8, v15
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v15
        v_and_b32 v155, s23, v15
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v123
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[68:71], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[72:75], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[76:79], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[80:83], v[108:115]
        global_load_dwordx4 v[8:11], v133, s[6:7] offset:48
        global_load_dwordx4 v[12:15], v133, s[6:7] offset:64
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v138, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v139, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v140, s[8:9] offset:0
        global_load_dwordx4 v[32:35], v141, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v138, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v139, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v140, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v141, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v138, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v140, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v141, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v138, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v139, s[8:9] offset:1536
        global_load_dwordx4 v[76:79], v140, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v141, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v8
        v_lshlrev_b32 v149, 12, v8
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v8
        v_lshlrev_b32 v151, 4, v8
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v8
        v_lshlrev_b32 v153, 8, v8
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v8
        v_and_b32 v155, s23, v8
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v124
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[20:23], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[24:27], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[28:31], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[32:35], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v9
        v_lshlrev_b32 v149, 12, v9
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v9
        v_lshlrev_b32 v151, 4, v9
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v9
        v_lshlrev_b32 v153, 8, v9
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v9
        v_and_b32 v155, s23, v9
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v125
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[48:51], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v10
        v_lshlrev_b32 v149, 12, v10
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v10
        v_lshlrev_b32 v151, 4, v10
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v10
        v_lshlrev_b32 v153, 8, v10
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v10
        v_and_b32 v155, s23, v10
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v126
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[52:55], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[64:67], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v11
        v_lshlrev_b32 v149, 12, v11
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v11
        v_lshlrev_b32 v151, 4, v11
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v11
        v_lshlrev_b32 v153, 8, v11
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v11
        v_and_b32 v155, s23, v11
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v127
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[68:71], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[72:75], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[76:79], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[80:83], v[108:115]
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v138, s[8:9] offset:2048
        global_load_dwordx4 v[24:27], v139, s[8:9] offset:2048
        global_load_dwordx4 v[28:31], v140, s[8:9] offset:2048
        global_load_dwordx4 v[32:35], v141, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v138, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v139, s[8:9] offset:2560
        global_load_dwordx4 v[44:47], v140, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v141, s[8:9] offset:2560
        global_load_dwordx4 v[52:55], v138, s[8:9] offset:3072
        global_load_dwordx4 v[56:59], v139, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v140, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v141, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v138, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v139, s[8:9] offset:3584
        global_load_dwordx4 v[76:79], v140, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v141, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v12
        v_lshlrev_b32 v149, 12, v12
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v12
        v_lshlrev_b32 v151, 4, v12
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v12
        v_lshlrev_b32 v153, 8, v12
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v12
        v_and_b32 v155, s23, v12
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v128
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[20:23], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[24:27], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[28:31], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[32:35], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v13
        v_lshlrev_b32 v149, 12, v13
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v13
        v_lshlrev_b32 v151, 4, v13
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v13
        v_lshlrev_b32 v153, 8, v13
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v13
        v_and_b32 v155, s23, v13
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v129
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[40:43], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[48:51], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v14
        v_lshlrev_b32 v149, 12, v14
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v14
        v_lshlrev_b32 v151, 4, v14
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v14
        v_lshlrev_b32 v153, 8, v14
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v14
        v_and_b32 v155, s23, v14
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v130
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[52:55], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[56:59], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[64:67], v[108:115]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v148, 9, v15
        v_lshlrev_b32 v149, 12, v15
        v_and_b32 v149, s23, v149
        v_and_or_b32 v16, v148, s22, v149
        v_lshlrev_b32 v150, 1, v15
        v_lshlrev_b32 v151, 4, v15
        v_and_b32 v151, s23, v151
        v_and_or_b32 v17, v150, s22, v151
        v_lshlrev_b32 v152, 5, v15
        v_lshlrev_b32 v153, 8, v15
        v_and_b32 v153, s23, v153
        v_and_or_b32 v18, v152, s22, v153
        v_lshrrev_b32 v154, 3, v15
        v_and_b32 v155, s23, v15
        v_and_or_b32 v19, v154, s22, v155
        v_cvt_f16_f32 v156, v131
        v_pk_mul_f16 v16, v16, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v156 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v156 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[68:71], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[72:75], v[92:99]
        v_wmma_f32_16x16x16_f16 v[100:107], v[16:19], v[76:79], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[16:19], v[80:83], v[108:115]
        v_add_u32 v132, s26, v132
        v_add_u32 v133, s26, v133
        v_add_u32 v134, 8192, v134
        v_add_u32 v138, 8192, v138
        v_add_u32 v135, 8192, v135
        v_add_u32 v139, 8192, v139
        v_add_u32 v136, 8192, v136
        v_add_u32 v140, 8192, v140
        v_add_u32 v137, 8192, v137
        v_add_u32 v141, 8192, v141
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v146, 3, v4
        v_add_u32 v144, v143, v3
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[84:87], s[4:5]
        global_store_dwordx4 v144, v[88:91], s[4:5] offset:16
        v_add_u32 v144, v143, v3
        v_add_u32 v144, 16, v144
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[92:95], s[4:5]
        global_store_dwordx4 v144, v[96:99], s[4:5] offset:16
        v_add_u32 v144, v143, v3
        v_add_u32 v144, 32, v144
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[100:103], s[4:5]
        global_store_dwordx4 v144, v[104:107], s[4:5] offset:16
        v_add_u32 v144, v143, v3
        v_add_u32 v144, 48, v144
        v_mul_lo_u32 v144, s11, v144
        v_add_u32 v145, v142, v146
        v_add_u32 v144, v145, v144
        v_lshlrev_b32 v144, 2, v144
        global_store_dwordx4 v144, v[108:111], s[4:5]
        global_store_dwordx4 v144, v[112:115], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
