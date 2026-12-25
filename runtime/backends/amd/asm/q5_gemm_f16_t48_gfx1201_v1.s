// =============================================================================
// File: q5_gemm_f16_t48_gfx1201_v1.s
// Description: gfx1201 Q5_K matrix product on half-precision WMMA: the Q4_K program with each value's fifth bit placed beside its nibble before the operand is scaled. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q5_gemm_f16_t48_gfx1201_v1.s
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
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 6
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
        v_and_b32 v132, 7, v2
        v_mul_u32_u24 v130, 16, v132
        v_add_u32 v130, s17, v130
        v_lshrrev_b32 v131, 3, v2
        v_mul_u32_u24 v131, 48, v131
        v_add_u32 v131, s19, v131
        v_mov_b32 v120, 0x64006400
        v_mov_b32 v121, 0xe400e400
        v_lshlrev_b32 v133, 3, v4
        v_add_u32 v132, 0, v3
        v_add_u32 v132, v130, v132
        v_lshrrev_b32 v144, s25, v132
        v_mul_lo_u32 v122, s18, v144
        v_and_b32 v144, s27, v132
        v_mul_u32_u24 v144, 176, v144
        v_add_u32 v122, v144, v122
        v_add_u32 v123, v133, v122
        v_add_u32 v123, 48, v123
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v134, 4, v1
        v_lshrrev_b32 v135, 4, v131
        v_add_u32 v132, 0, v135
        v_mul_lo_u32 v124, s20, v132
        v_add_u32 v124, v134, v124
        v_add_u32 v127, 0x1000, v124
        v_add_u32 v132, 1, v135
        v_mul_lo_u32 v125, s20, v132
        v_add_u32 v125, v134, v125
        v_add_u32 v128, 0x1000, v125
        v_add_u32 v132, 2, v135
        v_mul_lo_u32 v126, s20, v132
        v_add_u32 v126, v134, v126
        v_add_u32 v129, 0x1000, v126
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        global_load_dwordx4 v[132:135], v122, s[6:7]
        // the fifth bits of this lane's byte positions, thirty-two and sixteen bytes
        // before its nibbles
        global_load_dwordx2 v[152:153], v123, s[6:7] offset:-32
        global_load_dwordx2 v[154:155], v123, s[6:7] offset:-16
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v144, v132
        v_lshrrev_b32 v145, 16, v132
        v_cvt_f32_f16 v145, v145
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v145, 0x80000000, v145
        v_bfe_u32 v104, v133, 0, 6
        v_bfe_u32 v112, v134, 0, 6
        v_bfe_u32 v105, v133, 8, 6
        v_bfe_u32 v113, v134, 8, 6
        v_bfe_u32 v106, v133, 16, 6
        v_bfe_u32 v114, v134, 16, 6
        v_bfe_u32 v107, v133, 24, 6
        v_bfe_u32 v115, v134, 24, 6
        v_bfe_u32 v108, v135, 0, 4
        v_bfe_u32 v148, v133, 6, 2
        v_lshl_or_b32 v108, v148, 4, v108
        v_bfe_u32 v116, v135, 4, 4
        v_bfe_u32 v148, v134, 6, 2
        v_lshl_or_b32 v116, v148, 4, v116
        v_bfe_u32 v109, v135, 8, 4
        v_bfe_u32 v149, v133, 14, 2
        v_lshl_or_b32 v109, v149, 4, v109
        v_bfe_u32 v117, v135, 12, 4
        v_bfe_u32 v149, v134, 14, 2
        v_lshl_or_b32 v117, v149, 4, v117
        v_bfe_u32 v110, v135, 16, 4
        v_bfe_u32 v150, v133, 22, 2
        v_lshl_or_b32 v110, v150, 4, v110
        v_bfe_u32 v118, v135, 20, 4
        v_bfe_u32 v150, v134, 22, 2
        v_lshl_or_b32 v118, v150, 4, v118
        v_bfe_u32 v111, v135, 24, 4
        v_bfe_u32 v151, v133, 30, 2
        v_lshl_or_b32 v111, v151, 4, v111
        v_bfe_u32 v119, v135, 28, 4
        v_bfe_u32 v151, v134, 30, 2
        v_lshl_or_b32 v119, v151, 4, v119
        v_cvt_f32_u32 v104, v104
        v_cvt_f32_u32 v112, v112
        v_cvt_f32_u32 v105, v105
        v_cvt_f32_u32 v113, v113
        v_cvt_f32_u32 v106, v106
        v_cvt_f32_u32 v114, v114
        v_cvt_f32_u32 v107, v107
        v_cvt_f32_u32 v115, v115
        v_cvt_f32_u32 v108, v108
        v_cvt_f32_u32 v116, v116
        v_cvt_f32_u32 v109, v109
        v_cvt_f32_u32 v117, v117
        v_cvt_f32_u32 v110, v110
        v_cvt_f32_u32 v118, v118
        v_cvt_f32_u32 v111, v111
        v_cvt_f32_u32 v119, v119
        v_mul_f32 v104, v144, v104
        v_mul_f32 v112, v145, v112
        v_mul_f32 v105, v144, v105
        v_mul_f32 v113, v145, v113
        v_mul_f32 v106, v144, v106
        v_mul_f32 v114, v145, v114
        v_mul_f32 v107, v144, v107
        v_mul_f32 v115, v145, v115
        v_mul_f32 v108, v144, v108
        v_mul_f32 v116, v145, v116
        v_mul_f32 v109, v144, v109
        v_mul_f32 v117, v145, v117
        v_mul_f32 v110, v144, v110
        v_mul_f32 v118, v145, v118
        v_mul_f32 v111, v144, v111
        v_mul_f32 v119, v145, v119
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v123, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v123, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v123, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v123, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v123, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v123, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v123, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v123, s[6:7] offset:112
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v124, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v124, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v125, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v125, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v126, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v126, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v124, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v124, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v125, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v125, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v126, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v126, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v8, s22, v120
        v_and_or_b32 v26, v9, s22, v120
        v_and_or_b32 v28, v10, s22, v120
        v_and_or_b32 v30, v11, s22, v120
        v_lshrrev_b32 v144, 8, v8
        v_lshrrev_b32 v145, 8, v9
        v_lshrrev_b32 v146, 8, v10
        v_lshrrev_b32 v147, 8, v11
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 0, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 8, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 0, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 8, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 0, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 8, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 0, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 8, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v104
        v_cvt_f16_f32 v132, v112
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[36:39], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[44:47], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v148, 4, v8
        v_lshrrev_b32 v149, 4, v9
        v_lshrrev_b32 v150, 4, v10
        v_lshrrev_b32 v151, 4, v11
        v_and_or_b32 v24, v148, s22, v120
        v_and_or_b32 v26, v149, s22, v120
        v_and_or_b32 v28, v150, s22, v120
        v_and_or_b32 v30, v151, s22, v120
        v_lshrrev_b32 v144, 8, v148
        v_lshrrev_b32 v145, 8, v149
        v_lshrrev_b32 v146, 8, v150
        v_lshrrev_b32 v147, 8, v151
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 1, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 9, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 1, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 9, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 1, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 9, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 1, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 9, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v105
        v_cvt_f16_f32 v132, v113
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[56:59], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[64:67], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[72:75], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[60:63], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[68:71], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[76:79], v[96:103]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v124, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v124, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v125, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v125, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v126, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v126, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v124, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v124, s[8:9] offset:3584
        global_load_dwordx4 v[64:67], v125, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v125, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v126, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v126, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v12, s22, v120
        v_and_or_b32 v26, v13, s22, v120
        v_and_or_b32 v28, v14, s22, v120
        v_and_or_b32 v30, v15, s22, v120
        v_lshrrev_b32 v144, 8, v12
        v_lshrrev_b32 v145, 8, v13
        v_lshrrev_b32 v146, 8, v14
        v_lshrrev_b32 v147, 8, v15
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 2, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 10, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 2, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 10, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 2, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 10, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 2, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 10, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v106
        v_cvt_f16_f32 v132, v114
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[36:39], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[44:47], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v148, 4, v12
        v_lshrrev_b32 v149, 4, v13
        v_lshrrev_b32 v150, 4, v14
        v_lshrrev_b32 v151, 4, v15
        v_and_or_b32 v24, v148, s22, v120
        v_and_or_b32 v26, v149, s22, v120
        v_and_or_b32 v28, v150, s22, v120
        v_and_or_b32 v30, v151, s22, v120
        v_lshrrev_b32 v144, 8, v148
        v_lshrrev_b32 v145, 8, v149
        v_lshrrev_b32 v146, 8, v150
        v_lshrrev_b32 v147, 8, v151
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 3, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 11, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 3, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 11, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 3, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 11, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 3, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 11, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v107
        v_cvt_f16_f32 v132, v115
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[56:59], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[64:67], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[72:75], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[60:63], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[68:71], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[76:79], v[96:103]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v127, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v127, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v128, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v128, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v129, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v129, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v127, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v127, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v128, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v128, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v129, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v129, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v16, s22, v120
        v_and_or_b32 v26, v17, s22, v120
        v_and_or_b32 v28, v18, s22, v120
        v_and_or_b32 v30, v19, s22, v120
        v_lshrrev_b32 v144, 8, v16
        v_lshrrev_b32 v145, 8, v17
        v_lshrrev_b32 v146, 8, v18
        v_lshrrev_b32 v147, 8, v19
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 4, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 12, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 4, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 12, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 4, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 12, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 4, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 12, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v108
        v_cvt_f16_f32 v132, v116
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[36:39], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[44:47], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v148, 4, v16
        v_lshrrev_b32 v149, 4, v17
        v_lshrrev_b32 v150, 4, v18
        v_lshrrev_b32 v151, 4, v19
        v_and_or_b32 v24, v148, s22, v120
        v_and_or_b32 v26, v149, s22, v120
        v_and_or_b32 v28, v150, s22, v120
        v_and_or_b32 v30, v151, s22, v120
        v_lshrrev_b32 v144, 8, v148
        v_lshrrev_b32 v145, 8, v149
        v_lshrrev_b32 v146, 8, v150
        v_lshrrev_b32 v147, 8, v151
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 5, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 13, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 5, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 13, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 5, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 13, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 5, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 13, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v109
        v_cvt_f16_f32 v132, v117
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[56:59], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[64:67], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[72:75], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[60:63], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[68:71], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[76:79], v[96:103]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v127, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v127, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v128, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v128, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v129, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v129, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v127, s[8:9] offset:3072
        global_load_dwordx4 v[60:63], v127, s[8:9] offset:3584
        global_load_dwordx4 v[64:67], v128, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v128, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v129, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v129, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v20, s22, v120
        v_and_or_b32 v26, v21, s22, v120
        v_and_or_b32 v28, v22, s22, v120
        v_and_or_b32 v30, v23, s22, v120
        v_lshrrev_b32 v144, 8, v20
        v_lshrrev_b32 v145, 8, v21
        v_lshrrev_b32 v146, 8, v22
        v_lshrrev_b32 v147, 8, v23
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 6, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 14, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 6, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 14, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 6, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 14, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 6, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 14, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v110
        v_cvt_f16_f32 v132, v118
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[32:35], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[40:43], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[36:39], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[44:47], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v148, 4, v20
        v_lshrrev_b32 v149, 4, v21
        v_lshrrev_b32 v150, 4, v22
        v_lshrrev_b32 v151, 4, v23
        v_and_or_b32 v24, v148, s22, v120
        v_and_or_b32 v26, v149, s22, v120
        v_and_or_b32 v28, v150, s22, v120
        v_and_or_b32 v30, v151, s22, v120
        v_lshrrev_b32 v144, 8, v148
        v_lshrrev_b32 v145, 8, v149
        v_lshrrev_b32 v146, 8, v150
        v_lshrrev_b32 v147, 8, v151
        v_and_or_b32 v25, v144, s22, v120
        v_and_or_b32 v27, v145, s22, v120
        v_and_or_b32 v29, v146, s22, v120
        v_and_or_b32 v31, v147, s22, v120
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v144, 7, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v24, v144, 4, v24
        v_lshrrev_b32 v144, 15, v152
        v_and_b32 v144, 0x00010001, v144
        v_lshl_or_b32 v25, v144, 4, v25
        v_lshrrev_b32 v145, 7, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v26, v145, 4, v26
        v_lshrrev_b32 v145, 15, v153
        v_and_b32 v145, 0x00010001, v145
        v_lshl_or_b32 v27, v145, 4, v27
        v_lshrrev_b32 v146, 7, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v28, v146, 4, v28
        v_lshrrev_b32 v146, 15, v154
        v_and_b32 v146, 0x00010001, v146
        v_lshl_or_b32 v29, v146, 4, v29
        v_lshrrev_b32 v147, 7, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v30, v147, 4, v30
        v_lshrrev_b32 v147, 15, v155
        v_and_b32 v147, 0x00010001, v147
        v_lshl_or_b32 v31, v147, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v133, v111
        v_cvt_f16_f32 v132, v119
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v133, v132 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v133, v132 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[80:87], v[24:27], v[56:59], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[24:27], v[64:67], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[72:75], v[96:103]
        v_wmma_f32_16x16x16_f16 v[80:87], v[28:31], v[60:63], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[28:31], v[68:71], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[76:79], v[96:103]
        v_add_u32 v122, s26, v122
        v_add_u32 v123, s26, v123
        v_add_u32 v124, 8192, v124
        v_add_u32 v127, 8192, v127
        v_add_u32 v125, 8192, v125
        v_add_u32 v128, 8192, v128
        v_add_u32 v126, 8192, v126
        v_add_u32 v129, 8192, v129
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v134, 3, v4
        v_add_u32 v132, v131, v3
        v_mul_lo_u32 v132, s11, v132
        v_add_u32 v133, v130, v134
        v_add_u32 v132, v133, v132
        v_lshlrev_b32 v132, 2, v132
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v132, s[4:5]
        global_load_dwordx4 v[36:39], v132, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v80, v32, v80
        v_add_f32 v81, v33, v81
        v_add_f32 v82, v34, v82
        v_add_f32 v83, v35, v83
        v_add_f32 v84, v36, v84
        v_add_f32 v85, v37, v85
        v_add_f32 v86, v38, v86
        v_add_f32 v87, v39, v87
.Lstore_0_0:
        global_store_dwordx4 v132, v[80:83], s[4:5]
        global_store_dwordx4 v132, v[84:87], s[4:5] offset:16
        v_add_u32 v132, v131, v3
        v_add_u32 v132, 16, v132
        v_mul_lo_u32 v132, s11, v132
        v_add_u32 v133, v130, v134
        v_add_u32 v132, v133, v132
        v_lshlrev_b32 v132, 2, v132
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v132, s[4:5]
        global_load_dwordx4 v[36:39], v132, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v88, v32, v88
        v_add_f32 v89, v33, v89
        v_add_f32 v90, v34, v90
        v_add_f32 v91, v35, v91
        v_add_f32 v92, v36, v92
        v_add_f32 v93, v37, v93
        v_add_f32 v94, v38, v94
        v_add_f32 v95, v39, v95
.Lstore_0_1:
        global_store_dwordx4 v132, v[88:91], s[4:5]
        global_store_dwordx4 v132, v[92:95], s[4:5] offset:16
        v_add_u32 v132, v131, v3
        v_add_u32 v132, 32, v132
        v_mul_lo_u32 v132, s11, v132
        v_add_u32 v133, v130, v134
        v_add_u32 v132, v133, v132
        v_lshlrev_b32 v132, 2, v132
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v132, s[4:5]
        global_load_dwordx4 v[36:39], v132, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v96, v32, v96
        v_add_f32 v97, v33, v97
        v_add_f32 v98, v34, v98
        v_add_f32 v99, v35, v99
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
.Lstore_0_2:
        global_store_dwordx4 v132, v[96:99], s[4:5]
        global_store_dwordx4 v132, v[100:103], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_endpgm
