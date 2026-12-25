// =============================================================================
// File: q5_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 Q5_K matrix product on half-precision WMMA: the Q4_K program with each value's fifth bit placed beside its nibble before the operand is scaled. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q5_gemm_f16_t32_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v138, 7, v2
        v_mul_u32_u24 v136, 16, v138
        v_add_u32 v136, s17, v136
        v_lshrrev_b32 v137, 3, v2
        v_mul_u32_u24 v137, 32, v137
        v_add_u32 v137, s19, v137
        v_mov_b32 v128, 0x64006400
        v_mov_b32 v129, 0xe400e400
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, 0, v3
        v_add_u32 v138, v136, v138
        v_lshrrev_b32 v150, s25, v138
        v_mul_lo_u32 v130, s18, v150
        v_and_b32 v150, s27, v138
        v_mul_u32_u24 v150, 176, v150
        v_add_u32 v130, v150, v130
        v_add_u32 v131, v139, v130
        v_add_u32 v131, 48, v131
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v140, 4, v1
        v_lshrrev_b32 v141, 4, v137
        v_add_u32 v138, 0, v141
        v_mul_lo_u32 v132, s20, v138
        v_add_u32 v132, v140, v132
        v_add_u32 v134, 0x1000, v132
        v_add_u32 v138, 1, v141
        v_mul_lo_u32 v133, s20, v138
        v_add_u32 v133, v140, v133
        v_add_u32 v135, 0x1000, v133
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        global_load_dwordx4 v[138:141], v130, s[6:7]
        // the fifth bits of this lane's byte positions, thirty-two and sixteen bytes
        // before its nibbles
        global_load_dwordx2 v[158:159], v131, s[6:7] offset:-32
        global_load_dwordx2 v[160:161], v131, s[6:7] offset:-16
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v150, v138
        v_lshrrev_b32 v151, 16, v138
        v_cvt_f32_f16 v151, v151
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v151, 0x80000000, v151
        v_bfe_u32 v112, v139, 0, 6
        v_bfe_u32 v120, v140, 0, 6
        v_bfe_u32 v113, v139, 8, 6
        v_bfe_u32 v121, v140, 8, 6
        v_bfe_u32 v114, v139, 16, 6
        v_bfe_u32 v122, v140, 16, 6
        v_bfe_u32 v115, v139, 24, 6
        v_bfe_u32 v123, v140, 24, 6
        v_bfe_u32 v116, v141, 0, 4
        v_bfe_u32 v154, v139, 6, 2
        v_lshl_or_b32 v116, v154, 4, v116
        v_bfe_u32 v124, v141, 4, 4
        v_bfe_u32 v154, v140, 6, 2
        v_lshl_or_b32 v124, v154, 4, v124
        v_bfe_u32 v117, v141, 8, 4
        v_bfe_u32 v155, v139, 14, 2
        v_lshl_or_b32 v117, v155, 4, v117
        v_bfe_u32 v125, v141, 12, 4
        v_bfe_u32 v155, v140, 14, 2
        v_lshl_or_b32 v125, v155, 4, v125
        v_bfe_u32 v118, v141, 16, 4
        v_bfe_u32 v156, v139, 22, 2
        v_lshl_or_b32 v118, v156, 4, v118
        v_bfe_u32 v126, v141, 20, 4
        v_bfe_u32 v156, v140, 22, 2
        v_lshl_or_b32 v126, v156, 4, v126
        v_bfe_u32 v119, v141, 24, 4
        v_bfe_u32 v157, v139, 30, 2
        v_lshl_or_b32 v119, v157, 4, v119
        v_bfe_u32 v127, v141, 28, 4
        v_bfe_u32 v157, v140, 30, 2
        v_lshl_or_b32 v127, v157, 4, v127
        v_cvt_f32_u32 v112, v112
        v_cvt_f32_u32 v120, v120
        v_cvt_f32_u32 v113, v113
        v_cvt_f32_u32 v121, v121
        v_cvt_f32_u32 v114, v114
        v_cvt_f32_u32 v122, v122
        v_cvt_f32_u32 v115, v115
        v_cvt_f32_u32 v123, v123
        v_cvt_f32_u32 v116, v116
        v_cvt_f32_u32 v124, v124
        v_cvt_f32_u32 v117, v117
        v_cvt_f32_u32 v125, v125
        v_cvt_f32_u32 v118, v118
        v_cvt_f32_u32 v126, v126
        v_cvt_f32_u32 v119, v119
        v_cvt_f32_u32 v127, v127
        v_mul_f32 v112, v150, v112
        v_mul_f32 v120, v151, v120
        v_mul_f32 v113, v150, v113
        v_mul_f32 v121, v151, v121
        v_mul_f32 v114, v150, v114
        v_mul_f32 v122, v151, v122
        v_mul_f32 v115, v150, v115
        v_mul_f32 v123, v151, v123
        v_mul_f32 v116, v150, v116
        v_mul_f32 v124, v151, v124
        v_mul_f32 v117, v150, v117
        v_mul_f32 v125, v151, v125
        v_mul_f32 v118, v150, v118
        v_mul_f32 v126, v151, v126
        v_mul_f32 v119, v150, v119
        v_mul_f32 v127, v151, v127
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v131, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v131, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v131, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v131, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v131, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v131, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v131, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v131, s[6:7] offset:112
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v132, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v132, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v133, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v133, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v132, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v132, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v133, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v133, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v132, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v132, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v133, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v133, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v132, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v132, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v133, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v133, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v8, s22, v128
        v_and_or_b32 v26, v9, s22, v128
        v_and_or_b32 v28, v10, s22, v128
        v_and_or_b32 v30, v11, s22, v128
        v_lshrrev_b32 v150, 8, v8
        v_lshrrev_b32 v151, 8, v9
        v_lshrrev_b32 v152, 8, v10
        v_lshrrev_b32 v153, 8, v11
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 0, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 8, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 0, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 8, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 0, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 8, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 0, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 8, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v112
        v_cvt_f16_f32 v138, v120
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[44:47], v[104:111]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v154, 4, v8
        v_lshrrev_b32 v155, 4, v9
        v_lshrrev_b32 v156, 4, v10
        v_lshrrev_b32 v157, 4, v11
        v_and_or_b32 v24, v154, s22, v128
        v_and_or_b32 v26, v155, s22, v128
        v_and_or_b32 v28, v156, s22, v128
        v_and_or_b32 v30, v157, s22, v128
        v_lshrrev_b32 v150, 8, v154
        v_lshrrev_b32 v151, 8, v155
        v_lshrrev_b32 v152, 8, v156
        v_lshrrev_b32 v153, 8, v157
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 1, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 9, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 1, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 9, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 1, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 9, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 1, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 9, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v113
        v_cvt_f16_f32 v138, v121
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[60:63], v[104:111]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v12, s22, v128
        v_and_or_b32 v26, v13, s22, v128
        v_and_or_b32 v28, v14, s22, v128
        v_and_or_b32 v30, v15, s22, v128
        v_lshrrev_b32 v150, 8, v12
        v_lshrrev_b32 v151, 8, v13
        v_lshrrev_b32 v152, 8, v14
        v_lshrrev_b32 v153, 8, v15
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 2, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 10, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 2, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 10, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 2, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 10, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 2, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 10, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v114
        v_cvt_f16_f32 v138, v122
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[76:79], v[104:111]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v154, 4, v12
        v_lshrrev_b32 v155, 4, v13
        v_lshrrev_b32 v156, 4, v14
        v_lshrrev_b32 v157, 4, v15
        v_and_or_b32 v24, v154, s22, v128
        v_and_or_b32 v26, v155, s22, v128
        v_and_or_b32 v28, v156, s22, v128
        v_and_or_b32 v30, v157, s22, v128
        v_lshrrev_b32 v150, 8, v154
        v_lshrrev_b32 v151, 8, v155
        v_lshrrev_b32 v152, 8, v156
        v_lshrrev_b32 v153, 8, v157
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 3, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 11, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 3, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 11, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 3, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 11, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 3, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 11, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v115
        v_cvt_f16_f32 v138, v123
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[88:91], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[84:87], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[92:95], v[104:111]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v134, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v134, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v135, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v135, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v134, s[8:9] offset:1024
        global_load_dwordx4 v[52:55], v134, s[8:9] offset:1536
        global_load_dwordx4 v[56:59], v135, s[8:9] offset:1024
        global_load_dwordx4 v[60:63], v135, s[8:9] offset:1536
        global_load_dwordx4 v[64:67], v134, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v134, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v135, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v135, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v134, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v134, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v135, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v135, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v16, s22, v128
        v_and_or_b32 v26, v17, s22, v128
        v_and_or_b32 v28, v18, s22, v128
        v_and_or_b32 v30, v19, s22, v128
        v_lshrrev_b32 v150, 8, v16
        v_lshrrev_b32 v151, 8, v17
        v_lshrrev_b32 v152, 8, v18
        v_lshrrev_b32 v153, 8, v19
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 4, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 12, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 4, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 12, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 4, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 12, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 4, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 12, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v116
        v_cvt_f16_f32 v138, v124
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[44:47], v[104:111]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v154, 4, v16
        v_lshrrev_b32 v155, 4, v17
        v_lshrrev_b32 v156, 4, v18
        v_lshrrev_b32 v157, 4, v19
        v_and_or_b32 v24, v154, s22, v128
        v_and_or_b32 v26, v155, s22, v128
        v_and_or_b32 v28, v156, s22, v128
        v_and_or_b32 v30, v157, s22, v128
        v_lshrrev_b32 v150, 8, v154
        v_lshrrev_b32 v151, 8, v155
        v_lshrrev_b32 v152, 8, v156
        v_lshrrev_b32 v153, 8, v157
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 5, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 13, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 5, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 13, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 5, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 13, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 5, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 13, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v117
        v_cvt_f16_f32 v138, v125
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[60:63], v[104:111]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v20, s22, v128
        v_and_or_b32 v26, v21, s22, v128
        v_and_or_b32 v28, v22, s22, v128
        v_and_or_b32 v30, v23, s22, v128
        v_lshrrev_b32 v150, 8, v20
        v_lshrrev_b32 v151, 8, v21
        v_lshrrev_b32 v152, 8, v22
        v_lshrrev_b32 v153, 8, v23
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 6, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 14, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 6, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 14, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 6, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 14, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 6, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 14, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v118
        v_cvt_f16_f32 v138, v126
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[76:79], v[104:111]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v154, 4, v20
        v_lshrrev_b32 v155, 4, v21
        v_lshrrev_b32 v156, 4, v22
        v_lshrrev_b32 v157, 4, v23
        v_and_or_b32 v24, v154, s22, v128
        v_and_or_b32 v26, v155, s22, v128
        v_and_or_b32 v28, v156, s22, v128
        v_and_or_b32 v30, v157, s22, v128
        v_lshrrev_b32 v150, 8, v154
        v_lshrrev_b32 v151, 8, v155
        v_lshrrev_b32 v152, 8, v156
        v_lshrrev_b32 v153, 8, v157
        v_and_or_b32 v25, v150, s22, v128
        v_and_or_b32 v27, v151, s22, v128
        v_and_or_b32 v29, v152, s22, v128
        v_and_or_b32 v31, v153, s22, v128
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v150, 7, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v24, v150, 4, v24
        v_lshrrev_b32 v150, 15, v158
        v_and_b32 v150, 0x00010001, v150
        v_lshl_or_b32 v25, v150, 4, v25
        v_lshrrev_b32 v151, 7, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v26, v151, 4, v26
        v_lshrrev_b32 v151, 15, v159
        v_and_b32 v151, 0x00010001, v151
        v_lshl_or_b32 v27, v151, 4, v27
        v_lshrrev_b32 v152, 7, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v28, v152, 4, v28
        v_lshrrev_b32 v152, 15, v160
        v_and_b32 v152, 0x00010001, v152
        v_lshl_or_b32 v29, v152, 4, v29
        v_lshrrev_b32 v153, 7, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v30, v153, 4, v30
        v_lshrrev_b32 v153, 15, v161
        v_and_b32 v153, 0x00010001, v153
        v_lshl_or_b32 v31, v153, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v139, v119
        v_cvt_f16_f32 v138, v127
        v_pk_add_f16 v24, v24, v129
        v_pk_add_f16 v25, v25, v129
        v_pk_add_f16 v26, v26, v129
        v_pk_add_f16 v27, v27, v129
        v_pk_add_f16 v28, v28, v129
        v_pk_add_f16 v29, v29, v129
        v_pk_add_f16 v30, v30, v129
        v_pk_add_f16 v31, v31, v129
        v_pk_fma_f16 v24, v24, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v139, v138 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v139, v138 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[88:91], v[104:111]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[84:87], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[92:95], v[104:111]
        v_add_u32 v130, s26, v130
        v_add_u32 v131, s26, v131
        v_add_u32 v132, 8192, v132
        v_add_u32 v134, 8192, v134
        v_add_u32 v133, 8192, v133
        v_add_u32 v135, 8192, v135
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v140, 3, v4
        v_add_u32 v138, v137, v3
        v_mul_lo_u32 v138, s11, v138
        v_add_u32 v139, v136, v140
        v_add_u32 v138, v139, v138
        v_lshlrev_b32 v138, 2, v138
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v138, s[4:5]
        global_load_dwordx4 v[36:39], v138, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v96, v32, v96
        v_add_f32 v97, v33, v97
        v_add_f32 v98, v34, v98
        v_add_f32 v99, v35, v99
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
.Lstore_0_0:
        global_store_dwordx4 v138, v[96:99], s[4:5]
        global_store_dwordx4 v138, v[100:103], s[4:5] offset:16
        v_add_u32 v138, v137, v3
        v_add_u32 v138, 16, v138
        v_mul_lo_u32 v138, s11, v138
        v_add_u32 v139, v136, v140
        v_add_u32 v138, v139, v138
        v_lshlrev_b32 v138, 2, v138
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v138, s[4:5]
        global_load_dwordx4 v[36:39], v138, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v104, v32, v104
        v_add_f32 v105, v33, v105
        v_add_f32 v106, v34, v106
        v_add_f32 v107, v35, v107
        v_add_f32 v108, v36, v108
        v_add_f32 v109, v37, v109
        v_add_f32 v110, v38, v110
        v_add_f32 v111, v39, v111
.Lstore_0_1:
        global_store_dwordx4 v138, v[104:107], s[4:5]
        global_store_dwordx4 v138, v[108:111], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_endpgm
