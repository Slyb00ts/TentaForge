// =============================================================================
// File: q5_gemm_f16_gfx1201_v1.s
// Description: gfx1201 Q5_K matrix product on half-precision WMMA: the Q4_K program with each value's fifth bit placed beside its nibble before the operand is scaled. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q5_gemm_f16_gfx1201_v1.s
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
        v_and_b32 v158, 7, v2
        v_mul_u32_u24 v156, 16, v158
        v_add_u32 v156, s17, v156
        v_lshrrev_b32 v157, 3, v2
        v_mul_u32_u24 v157, 64, v157
        v_add_u32 v157, s19, v157
        v_mov_b32 v144, 0x64006400
        v_mov_b32 v145, 0xe400e400
        v_lshlrev_b32 v159, 3, v4
        v_add_u32 v158, 0, v3
        v_add_u32 v158, v156, v158
        v_lshrrev_b32 v170, s25, v158
        v_mul_lo_u32 v146, s18, v170
        v_and_b32 v170, s27, v158
        v_mul_u32_u24 v170, 176, v170
        v_add_u32 v146, v170, v146
        v_add_u32 v147, v159, v146
        v_add_u32 v147, 48, v147
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v160, 4, v1
        v_lshrrev_b32 v161, 4, v157
        v_add_u32 v158, 0, v161
        v_mul_lo_u32 v148, s20, v158
        v_add_u32 v148, v160, v148
        v_add_u32 v152, 0x1000, v148
        v_add_u32 v158, 1, v161
        v_mul_lo_u32 v149, s20, v158
        v_add_u32 v149, v160, v149
        v_add_u32 v153, 0x1000, v149
        v_add_u32 v158, 2, v161
        v_mul_lo_u32 v150, s20, v158
        v_add_u32 v150, v160, v150
        v_add_u32 v154, 0x1000, v150
        v_add_u32 v158, 3, v161
        v_mul_lo_u32 v151, s20, v158
        v_add_u32 v151, v160, v151
        v_add_u32 v155, 0x1000, v151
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
        v_mov_b32 v120, 0
        v_mov_b32 v121, 0
        v_mov_b32 v122, 0
        v_mov_b32 v123, 0
        v_mov_b32 v124, 0
        v_mov_b32 v125, 0
        v_mov_b32 v126, 0
        v_mov_b32 v127, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        global_load_dwordx4 v[158:161], v146, s[6:7]
        // the fifth bits of this lane's byte positions, thirty-two and sixteen bytes
        // before its nibbles
        global_load_dwordx2 v[178:179], v147, s[6:7] offset:-32
        global_load_dwordx2 v[180:181], v147, s[6:7] offset:-16
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v170, v158
        v_lshrrev_b32 v171, 16, v158
        v_cvt_f32_f16 v171, v171
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v171, 0x80000000, v171
        v_bfe_u32 v128, v159, 0, 6
        v_bfe_u32 v136, v160, 0, 6
        v_bfe_u32 v129, v159, 8, 6
        v_bfe_u32 v137, v160, 8, 6
        v_bfe_u32 v130, v159, 16, 6
        v_bfe_u32 v138, v160, 16, 6
        v_bfe_u32 v131, v159, 24, 6
        v_bfe_u32 v139, v160, 24, 6
        v_bfe_u32 v132, v161, 0, 4
        v_bfe_u32 v174, v159, 6, 2
        v_lshl_or_b32 v132, v174, 4, v132
        v_bfe_u32 v140, v161, 4, 4
        v_bfe_u32 v174, v160, 6, 2
        v_lshl_or_b32 v140, v174, 4, v140
        v_bfe_u32 v133, v161, 8, 4
        v_bfe_u32 v175, v159, 14, 2
        v_lshl_or_b32 v133, v175, 4, v133
        v_bfe_u32 v141, v161, 12, 4
        v_bfe_u32 v175, v160, 14, 2
        v_lshl_or_b32 v141, v175, 4, v141
        v_bfe_u32 v134, v161, 16, 4
        v_bfe_u32 v176, v159, 22, 2
        v_lshl_or_b32 v134, v176, 4, v134
        v_bfe_u32 v142, v161, 20, 4
        v_bfe_u32 v176, v160, 22, 2
        v_lshl_or_b32 v142, v176, 4, v142
        v_bfe_u32 v135, v161, 24, 4
        v_bfe_u32 v177, v159, 30, 2
        v_lshl_or_b32 v135, v177, 4, v135
        v_bfe_u32 v143, v161, 28, 4
        v_bfe_u32 v177, v160, 30, 2
        v_lshl_or_b32 v143, v177, 4, v143
        v_cvt_f32_u32 v128, v128
        v_cvt_f32_u32 v136, v136
        v_cvt_f32_u32 v129, v129
        v_cvt_f32_u32 v137, v137
        v_cvt_f32_u32 v130, v130
        v_cvt_f32_u32 v138, v138
        v_cvt_f32_u32 v131, v131
        v_cvt_f32_u32 v139, v139
        v_cvt_f32_u32 v132, v132
        v_cvt_f32_u32 v140, v140
        v_cvt_f32_u32 v133, v133
        v_cvt_f32_u32 v141, v141
        v_cvt_f32_u32 v134, v134
        v_cvt_f32_u32 v142, v142
        v_cvt_f32_u32 v135, v135
        v_cvt_f32_u32 v143, v143
        v_mul_f32 v128, v170, v128
        v_mul_f32 v136, v171, v136
        v_mul_f32 v129, v170, v129
        v_mul_f32 v137, v171, v137
        v_mul_f32 v130, v170, v130
        v_mul_f32 v138, v171, v138
        v_mul_f32 v131, v170, v131
        v_mul_f32 v139, v171, v139
        v_mul_f32 v132, v170, v132
        v_mul_f32 v140, v171, v140
        v_mul_f32 v133, v170, v133
        v_mul_f32 v141, v171, v141
        v_mul_f32 v134, v170, v134
        v_mul_f32 v142, v171, v142
        v_mul_f32 v135, v170, v135
        v_mul_f32 v143, v171, v143
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v147, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v147, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v147, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v147, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v147, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v147, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v147, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v147, s[6:7] offset:112
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v148, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v148, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v149, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v149, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v150, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v150, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v151, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v151, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v148, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v148, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v149, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v149, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v150, s[8:9] offset:1024
        global_load_dwordx4 v[84:87], v150, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v151, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v151, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v8, s22, v144
        v_and_or_b32 v26, v9, s22, v144
        v_and_or_b32 v28, v10, s22, v144
        v_and_or_b32 v30, v11, s22, v144
        v_lshrrev_b32 v170, 8, v8
        v_lshrrev_b32 v171, 8, v9
        v_lshrrev_b32 v172, 8, v10
        v_lshrrev_b32 v173, 8, v11
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 0, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 8, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 0, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 8, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 0, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 8, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 0, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 8, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v128
        v_cvt_f16_f32 v158, v136
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[60:63], v[120:127]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v174, 4, v8
        v_lshrrev_b32 v175, 4, v9
        v_lshrrev_b32 v176, 4, v10
        v_lshrrev_b32 v177, 4, v11
        v_and_or_b32 v24, v174, s22, v144
        v_and_or_b32 v26, v175, s22, v144
        v_and_or_b32 v28, v176, s22, v144
        v_and_or_b32 v30, v177, s22, v144
        v_lshrrev_b32 v170, 8, v174
        v_lshrrev_b32 v171, 8, v175
        v_lshrrev_b32 v172, 8, v176
        v_lshrrev_b32 v173, 8, v177
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 1, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 9, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 1, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 9, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 1, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 9, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 1, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 9, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v129
        v_cvt_f16_f32 v158, v137
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[76:79], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[92:95], v[120:127]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v148, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v148, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v149, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v149, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v150, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v150, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v151, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v151, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v148, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v148, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v149, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v149, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v150, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v150, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v151, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v151, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v12, s22, v144
        v_and_or_b32 v26, v13, s22, v144
        v_and_or_b32 v28, v14, s22, v144
        v_and_or_b32 v30, v15, s22, v144
        v_lshrrev_b32 v170, 8, v12
        v_lshrrev_b32 v171, 8, v13
        v_lshrrev_b32 v172, 8, v14
        v_lshrrev_b32 v173, 8, v15
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 2, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 10, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 2, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 10, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 2, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 10, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 2, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 10, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v130
        v_cvt_f16_f32 v158, v138
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[60:63], v[120:127]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v174, 4, v12
        v_lshrrev_b32 v175, 4, v13
        v_lshrrev_b32 v176, 4, v14
        v_lshrrev_b32 v177, 4, v15
        v_and_or_b32 v24, v174, s22, v144
        v_and_or_b32 v26, v175, s22, v144
        v_and_or_b32 v28, v176, s22, v144
        v_and_or_b32 v30, v177, s22, v144
        v_lshrrev_b32 v170, 8, v174
        v_lshrrev_b32 v171, 8, v175
        v_lshrrev_b32 v172, 8, v176
        v_lshrrev_b32 v173, 8, v177
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 3, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 11, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 3, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 11, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 3, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 11, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 3, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 11, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v131
        v_cvt_f16_f32 v158, v139
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[76:79], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[92:95], v[120:127]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v152, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v152, s[8:9] offset:512
        global_load_dwordx4 v[40:43], v153, s[8:9] offset:0
        global_load_dwordx4 v[44:47], v153, s[8:9] offset:512
        global_load_dwordx4 v[48:51], v154, s[8:9] offset:0
        global_load_dwordx4 v[52:55], v154, s[8:9] offset:512
        global_load_dwordx4 v[56:59], v155, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v155, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v152, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v152, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v153, s[8:9] offset:1024
        global_load_dwordx4 v[76:79], v153, s[8:9] offset:1536
        global_load_dwordx4 v[80:83], v154, s[8:9] offset:1024
        global_load_dwordx4 v[84:87], v154, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v155, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v155, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v16, s22, v144
        v_and_or_b32 v26, v17, s22, v144
        v_and_or_b32 v28, v18, s22, v144
        v_and_or_b32 v30, v19, s22, v144
        v_lshrrev_b32 v170, 8, v16
        v_lshrrev_b32 v171, 8, v17
        v_lshrrev_b32 v172, 8, v18
        v_lshrrev_b32 v173, 8, v19
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 4, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 12, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 4, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 12, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 4, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 12, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 4, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 12, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v132
        v_cvt_f16_f32 v158, v140
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[60:63], v[120:127]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v174, 4, v16
        v_lshrrev_b32 v175, 4, v17
        v_lshrrev_b32 v176, 4, v18
        v_lshrrev_b32 v177, 4, v19
        v_and_or_b32 v24, v174, s22, v144
        v_and_or_b32 v26, v175, s22, v144
        v_and_or_b32 v28, v176, s22, v144
        v_and_or_b32 v30, v177, s22, v144
        v_lshrrev_b32 v170, 8, v174
        v_lshrrev_b32 v171, 8, v175
        v_lshrrev_b32 v172, 8, v176
        v_lshrrev_b32 v173, 8, v177
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 5, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 13, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 5, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 13, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 5, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 13, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 5, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 13, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v133
        v_cvt_f16_f32 v158, v141
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[76:79], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[92:95], v[120:127]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[32:35], v152, s[8:9] offset:2048
        global_load_dwordx4 v[36:39], v152, s[8:9] offset:2560
        global_load_dwordx4 v[40:43], v153, s[8:9] offset:2048
        global_load_dwordx4 v[44:47], v153, s[8:9] offset:2560
        global_load_dwordx4 v[48:51], v154, s[8:9] offset:2048
        global_load_dwordx4 v[52:55], v154, s[8:9] offset:2560
        global_load_dwordx4 v[56:59], v155, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v155, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v152, s[8:9] offset:3072
        global_load_dwordx4 v[68:71], v152, s[8:9] offset:3584
        global_load_dwordx4 v[72:75], v153, s[8:9] offset:3072
        global_load_dwordx4 v[76:79], v153, s[8:9] offset:3584
        global_load_dwordx4 v[80:83], v154, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v154, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v155, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v155, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v20, s22, v144
        v_and_or_b32 v26, v21, s22, v144
        v_and_or_b32 v28, v22, s22, v144
        v_and_or_b32 v30, v23, s22, v144
        v_lshrrev_b32 v170, 8, v20
        v_lshrrev_b32 v171, 8, v21
        v_lshrrev_b32 v172, 8, v22
        v_lshrrev_b32 v173, 8, v23
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 6, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 14, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 6, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 14, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 6, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 14, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 6, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 14, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v134
        v_cvt_f16_f32 v158, v142
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[40:43], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[48:51], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[44:47], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[52:55], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[60:63], v[120:127]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v174, 4, v20
        v_lshrrev_b32 v175, 4, v21
        v_lshrrev_b32 v176, 4, v22
        v_lshrrev_b32 v177, 4, v23
        v_and_or_b32 v24, v174, s22, v144
        v_and_or_b32 v26, v175, s22, v144
        v_and_or_b32 v28, v176, s22, v144
        v_and_or_b32 v30, v177, s22, v144
        v_lshrrev_b32 v170, 8, v174
        v_lshrrev_b32 v171, 8, v175
        v_lshrrev_b32 v172, 8, v176
        v_lshrrev_b32 v173, 8, v177
        v_and_or_b32 v25, v170, s22, v144
        v_and_or_b32 v27, v171, s22, v144
        v_and_or_b32 v29, v172, s22, v144
        v_and_or_b32 v31, v173, s22, v144
        // The fifth bit of sub-block j is bit j of the value's byte of fifth bits;
        // placed at bit four of each half it makes the seed read 1024 + q exactly.
        v_lshrrev_b32 v170, 7, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v24, v170, 4, v24
        v_lshrrev_b32 v170, 15, v178
        v_and_b32 v170, 0x00010001, v170
        v_lshl_or_b32 v25, v170, 4, v25
        v_lshrrev_b32 v171, 7, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v26, v171, 4, v26
        v_lshrrev_b32 v171, 15, v179
        v_and_b32 v171, 0x00010001, v171
        v_lshl_or_b32 v27, v171, 4, v27
        v_lshrrev_b32 v172, 7, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v28, v172, 4, v28
        v_lshrrev_b32 v172, 15, v180
        v_and_b32 v172, 0x00010001, v172
        v_lshl_or_b32 v29, v172, 4, v29
        v_lshrrev_b32 v173, 7, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v30, v173, 4, v30
        v_lshrrev_b32 v173, 15, v181
        v_and_b32 v173, 0x00010001, v173
        v_lshl_or_b32 v31, v173, 4, v31
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v159, v135
        v_cvt_f16_f32 v158, v143
        v_pk_add_f16 v24, v24, v145
        v_pk_add_f16 v25, v25, v145
        v_pk_add_f16 v26, v26, v145
        v_pk_add_f16 v27, v27, v145
        v_pk_add_f16 v28, v28, v145
        v_pk_add_f16 v29, v29, v145
        v_pk_add_f16 v30, v30, v145
        v_pk_add_f16 v31, v31, v145
        v_pk_fma_f16 v24, v24, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v159, v158 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v159, v158 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[24:27], v[72:75], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[24:27], v[80:83], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[24:27], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[28:31], v[76:79], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[28:31], v[84:87], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[28:31], v[92:95], v[120:127]
        v_add_u32 v146, s26, v146
        v_add_u32 v147, s26, v147
        v_add_u32 v148, 8192, v148
        v_add_u32 v152, 8192, v152
        v_add_u32 v149, 8192, v149
        v_add_u32 v153, 8192, v153
        v_add_u32 v150, 8192, v150
        v_add_u32 v154, 8192, v154
        v_add_u32 v151, 8192, v151
        v_add_u32 v155, 8192, v155
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v160, 3, v4
        v_add_u32 v158, v157, v3
        v_mul_lo_u32 v158, s11, v158
        v_add_u32 v159, v156, v160
        v_add_u32 v158, v159, v158
        v_lshlrev_b32 v158, 2, v158
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v158, s[4:5]
        global_load_dwordx4 v[36:39], v158, s[4:5] offset:16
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
        global_store_dwordx4 v158, v[96:99], s[4:5]
        global_store_dwordx4 v158, v[100:103], s[4:5] offset:16
        v_add_u32 v158, v157, v3
        v_add_u32 v158, 16, v158
        v_mul_lo_u32 v158, s11, v158
        v_add_u32 v159, v156, v160
        v_add_u32 v158, v159, v158
        v_lshlrev_b32 v158, 2, v158
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v158, s[4:5]
        global_load_dwordx4 v[36:39], v158, s[4:5] offset:16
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
        global_store_dwordx4 v158, v[104:107], s[4:5]
        global_store_dwordx4 v158, v[108:111], s[4:5] offset:16
        v_add_u32 v158, v157, v3
        v_add_u32 v158, 32, v158
        v_mul_lo_u32 v158, s11, v158
        v_add_u32 v159, v156, v160
        v_add_u32 v158, v159, v158
        v_lshlrev_b32 v158, 2, v158
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v158, s[4:5]
        global_load_dwordx4 v[36:39], v158, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v112, v32, v112
        v_add_f32 v113, v33, v113
        v_add_f32 v114, v34, v114
        v_add_f32 v115, v35, v115
        v_add_f32 v116, v36, v116
        v_add_f32 v117, v37, v117
        v_add_f32 v118, v38, v118
        v_add_f32 v119, v39, v119
.Lstore_0_2:
        global_store_dwordx4 v158, v[112:115], s[4:5]
        global_store_dwordx4 v158, v[116:119], s[4:5] offset:16
        v_add_u32 v158, v157, v3
        v_add_u32 v158, 48, v158
        v_mul_lo_u32 v158, s11, v158
        v_add_u32 v159, v156, v160
        v_add_u32 v158, v159, v158
        v_lshlrev_b32 v158, 2, v158
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_3
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v158, s[4:5]
        global_load_dwordx4 v[36:39], v158, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v120, v32, v120
        v_add_f32 v121, v33, v121
        v_add_f32 v122, v34, v122
        v_add_f32 v123, v35, v123
        v_add_f32 v124, v36, v124
        v_add_f32 v125, v37, v125
        v_add_f32 v126, v38, v126
        v_add_f32 v127, v39, v127
.Lstore_0_3:
        global_store_dwordx4 v158, v[120:123], s[4:5]
        global_store_dwordx4 v158, v[124:127], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_endpgm
