// =============================================================================
// File: nvfp4_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 NVFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nvfp4_gemm_f16_t32_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v124, 7, v2
        v_mul_u32_u24 v122, 16, v124
        v_add_u32 v122, s17, v122
        v_lshrrev_b32 v123, 3, v2
        v_mul_u32_u24 v123, 32, v123
        v_add_u32 v123, s19, v123
        // this lane's half of every group: sixty-four bytes a half, after the scales
        v_lshlrev_b32 v125, 6, v4
        v_add_u32 v124, v122, v3
        v_lshrrev_b32 v128, s25, v124
        v_mul_lo_u32 v116, s18, v128
        v_and_b32 v128, s27, v124
        v_mul_u32_u24 v128, 144, v128
        v_add_u32 v116, v128, v116
        v_add_u32 v117, v125, v116
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v126, 4, v1
        v_lshrrev_b32 v127, 4, v123
        v_add_u32 v124, 0, v127
        v_mul_lo_u32 v118, s20, v124
        v_add_u32 v118, v126, v118
        v_add_u32 v120, 0x1000, v118
        v_add_u32 v124, 1, v127
        v_mul_lo_u32 v119, s20, v124
        v_add_u32 v119, v126, v119
        v_add_u32 v121, 0x1000, v119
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // the sixteen E4M3 group scales of this lane's row, exact in single precision,
        // then times the tensor's scale and 2^14
        global_load_dwordx4 v[124:127], v116, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_cvt_pk_f32_fp8 v[100:101], v124 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[102:103], v124 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[104:105], v125 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[106:107], v125 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[108:109], v126 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[110:111], v126 op_sel:[1,0]
        v_cvt_pk_f32_fp8 v[112:113], v127 op_sel:[0,0]
        v_cvt_pk_f32_fp8 v[114:115], v127 op_sel:[1,0]
        v_mul_f32 v100, s24, v100
        v_mul_f32 v101, s24, v101
        v_mul_f32 v102, s24, v102
        v_mul_f32 v103, s24, v103
        v_mul_f32 v104, s24, v104
        v_mul_f32 v105, s24, v105
        v_mul_f32 v106, s24, v106
        v_mul_f32 v107, s24, v107
        v_mul_f32 v108, s24, v108
        v_mul_f32 v109, s24, v109
        v_mul_f32 v110, s24, v110
        v_mul_f32 v111, s24, v111
        v_mul_f32 v112, s24, v112
        v_mul_f32 v113, s24, v113
        v_mul_f32 v114, s24, v114
        v_mul_f32 v115, s24, v115
        // two half blocks of eight groups
        global_load_dwordx4 v[8:11], v117, s[6:7] offset:16
        global_load_dwordx4 v[12:15], v117, s[6:7] offset:32
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v118, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v119, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v118, s[8:9] offset:512
        global_load_dwordx4 v[32:35], v119, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v118, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v119, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v118, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v119, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v118, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v119, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v118, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v119, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v118, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v119, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v118, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v119, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v8
        v_lshlrev_b32 v129, 12, v8
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v8
        v_lshlrev_b32 v131, 4, v8
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v8
        v_lshlrev_b32 v133, 8, v8
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v8
        v_and_b32 v135, s23, v8
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v100
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[20:23], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[24:27], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v9
        v_lshlrev_b32 v129, 12, v9
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v9
        v_lshlrev_b32 v131, 4, v9
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v9
        v_lshlrev_b32 v133, 8, v9
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v9
        v_and_b32 v135, s23, v9
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v101
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[28:31], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[32:35], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v10
        v_lshlrev_b32 v129, 12, v10
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v10
        v_lshlrev_b32 v131, 4, v10
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v10
        v_lshlrev_b32 v133, 8, v10
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v10
        v_and_b32 v135, s23, v10
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v102
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[40:43], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v11
        v_lshlrev_b32 v129, 12, v11
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v11
        v_lshlrev_b32 v131, 4, v11
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v11
        v_lshlrev_b32 v133, 8, v11
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v11
        v_and_b32 v135, s23, v11
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v103
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[44:47], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[48:51], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v12
        v_lshlrev_b32 v129, 12, v12
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v12
        v_lshlrev_b32 v131, 4, v12
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v12
        v_lshlrev_b32 v133, 8, v12
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v12
        v_and_b32 v135, s23, v12
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v104
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[52:55], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[56:59], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v13
        v_lshlrev_b32 v129, 12, v13
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v13
        v_lshlrev_b32 v131, 4, v13
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v13
        v_lshlrev_b32 v133, 8, v13
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v13
        v_and_b32 v135, s23, v13
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v105
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[60:63], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[64:67], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v14
        v_lshlrev_b32 v129, 12, v14
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v14
        v_lshlrev_b32 v131, 4, v14
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v14
        v_lshlrev_b32 v133, 8, v14
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v14
        v_and_b32 v135, s23, v14
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v106
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[68:71], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[72:75], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v15
        v_lshlrev_b32 v129, 12, v15
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v15
        v_lshlrev_b32 v131, 4, v15
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v15
        v_lshlrev_b32 v133, 8, v15
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v15
        v_and_b32 v135, s23, v15
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v107
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[76:79], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[80:83], v[92:99]
        global_load_dwordx4 v[8:11], v117, s[6:7] offset:48
        global_load_dwordx4 v[12:15], v117, s[6:7] offset:64
        // Every group this bank holds is issued before any of them is waited
        // on; the wait that follows covers the codes too.
        global_load_dwordx4 v[20:23], v120, s[8:9] offset:0
        global_load_dwordx4 v[24:27], v121, s[8:9] offset:0
        global_load_dwordx4 v[28:31], v120, s[8:9] offset:512
        global_load_dwordx4 v[32:35], v121, s[8:9] offset:512
        global_load_dwordx4 v[36:39], v120, s[8:9] offset:1024
        global_load_dwordx4 v[40:43], v121, s[8:9] offset:1024
        global_load_dwordx4 v[44:47], v120, s[8:9] offset:1536
        global_load_dwordx4 v[48:51], v121, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v120, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v121, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v120, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v121, s[8:9] offset:2560
        global_load_dwordx4 v[68:71], v120, s[8:9] offset:3072
        global_load_dwordx4 v[72:75], v121, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v120, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v121, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v8
        v_lshlrev_b32 v129, 12, v8
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v8
        v_lshlrev_b32 v131, 4, v8
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v8
        v_lshlrev_b32 v133, 8, v8
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v8
        v_and_b32 v135, s23, v8
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v108
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[20:23], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[24:27], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v9
        v_lshlrev_b32 v129, 12, v9
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v9
        v_lshlrev_b32 v131, 4, v9
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v9
        v_lshlrev_b32 v133, 8, v9
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v9
        v_and_b32 v135, s23, v9
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v109
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[28:31], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[32:35], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v10
        v_lshlrev_b32 v129, 12, v10
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v10
        v_lshlrev_b32 v131, 4, v10
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v10
        v_lshlrev_b32 v133, 8, v10
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v10
        v_and_b32 v135, s23, v10
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v110
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[36:39], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[40:43], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v11
        v_lshlrev_b32 v129, 12, v11
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v11
        v_lshlrev_b32 v131, 4, v11
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v11
        v_lshlrev_b32 v133, 8, v11
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v11
        v_and_b32 v135, s23, v11
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v111
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[44:47], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[48:51], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v12
        v_lshlrev_b32 v129, 12, v12
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v12
        v_lshlrev_b32 v131, 4, v12
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v12
        v_lshlrev_b32 v133, 8, v12
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v12
        v_and_b32 v135, s23, v12
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v112
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[52:55], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[56:59], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v13
        v_lshlrev_b32 v129, 12, v13
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v13
        v_lshlrev_b32 v131, 4, v13
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v13
        v_lshlrev_b32 v133, 8, v13
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v13
        v_and_b32 v135, s23, v13
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v113
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[60:63], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[64:67], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v14
        v_lshlrev_b32 v129, 12, v14
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v14
        v_lshlrev_b32 v131, 4, v14
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v14
        v_lshlrev_b32 v133, 8, v14
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v14
        v_and_b32 v135, s23, v14
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v114
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[68:71], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[72:75], v[92:99]
        // Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude
        // shifted to bits 9..11 of each half, the sign to bit 15.
        v_lshlrev_b32 v128, 9, v15
        v_lshlrev_b32 v129, 12, v15
        v_and_b32 v129, s23, v129
        v_and_or_b32 v16, v128, s22, v129
        v_lshlrev_b32 v130, 1, v15
        v_lshlrev_b32 v131, 4, v15
        v_and_b32 v131, s23, v131
        v_and_or_b32 v17, v130, s22, v131
        v_lshlrev_b32 v132, 5, v15
        v_lshlrev_b32 v133, 8, v15
        v_and_b32 v133, s23, v133
        v_and_or_b32 v18, v132, s22, v133
        v_lshrrev_b32 v134, 3, v15
        v_and_b32 v135, s23, v15
        v_and_or_b32 v19, v134, s22, v135
        v_cvt_f16_f32 v136, v115
        v_pk_mul_f16 v16, v16, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v17, v17, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v18, v18, v136 op_sel_hi:[1,0]
        v_pk_mul_f16 v19, v19, v136 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[84:91], v[16:19], v[76:79], v[84:91]
        v_wmma_f32_16x16x16_f16 v[92:99], v[16:19], v[80:83], v[92:99]
        v_add_u32 v116, s26, v116
        v_add_u32 v117, s26, v117
        v_add_u32 v118, 8192, v118
        v_add_u32 v120, 8192, v120
        v_add_u32 v119, 8192, v119
        v_add_u32 v121, 8192, v121
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v126, 3, v4
        v_add_u32 v124, v123, v3
        v_mul_lo_u32 v124, s11, v124
        v_add_u32 v125, v122, v126
        v_add_u32 v124, v125, v124
        v_lshlrev_b32 v124, 2, v124
        global_store_dwordx4 v124, v[84:87], s[4:5]
        global_store_dwordx4 v124, v[88:91], s[4:5] offset:16
        v_add_u32 v124, v123, v3
        v_add_u32 v124, 16, v124
        v_mul_lo_u32 v124, s11, v124
        v_add_u32 v125, v122, v126
        v_add_u32 v124, v125, v124
        v_lshlrev_b32 v124, 2, v124
        global_store_dwordx4 v124, v[92:95], s[4:5]
        global_store_dwordx4 v124, v[96:99], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
