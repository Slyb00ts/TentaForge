// =============================================================================
// File: q4_0_gemm_f16_t48_gfx1201_v1.s
// Description: gfx1201 Q4_0 matrix product on half-precision WMMA over the file's row-major 18-byte blocks: the Q4_K program's walk, tile and matrix steps, a block's codes realigned from the dword below them where they sit two bytes past one, and each value d * (q - 8) folded into the matrix operand in half precision, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_0_gemm_f16_t48_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        // s44: add the product to what the output already holds (the residual it feeds)
        s_load_dword s44, s[0:1], 0x30
        // s[34:35] the mirror (zero none), s33 its tokens and the BF16 exchange's bit
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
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
        s_mul_i32 s18, s10, 144
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 144, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        s_mov_b32 s22, 0x000f000f
        v_and_b32 v190, 3, v2
        v_mul_u32_u24 v188, 32, v190
        v_add_u32 v188, s17, v188
        v_lshrrev_b32 v189, 2, v2
        v_mul_u32_u24 v189, 48, v189
        v_add_u32 v189, s19, v189
        v_mov_b32 v176, 0x64006400
        // the seed and the eight the codes are stored above, removed together: -1032
        v_mov_b32 v177, 0xe408e408
        v_lshlrev_b32 v191, 3, v4
        v_add_u32 v190, 0, v3
        v_add_u32 v190, v188, v190
        v_lshrrev_b32 v202, s25, v190
        v_mul_lo_u32 v178, s18, v202
        v_and_b32 v202, s27, v190
        v_mul_u32_u24 v202, 144, v202
        v_add_u32 v178, v202, v178
        v_add_u32 v180, v191, v178
        v_add_u32 v180, 0, v180
        v_add_u32 v190, 16, v3
        v_add_u32 v190, v188, v190
        v_lshrrev_b32 v202, s25, v190
        v_mul_lo_u32 v179, s18, v202
        v_and_b32 v202, s27, v190
        v_mul_u32_u24 v202, 144, v202
        v_add_u32 v179, v202, v179
        v_add_u32 v181, v191, v179
        v_add_u32 v181, 0, v181
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v192, 4, v1
        v_lshrrev_b32 v193, 4, v189
        v_add_u32 v190, 0, v193
        v_mul_lo_u32 v182, s20, v190
        v_add_u32 v182, v192, v182
        v_add_u32 v185, 0x1000, v182
        v_add_u32 v190, 1, v193
        v_mul_lo_u32 v183, s20, v190
        v_add_u32 v183, v192, v183
        v_add_u32 v186, 0x1000, v183
        v_add_u32 v190, 2, v193
        v_mul_lo_u32 v184, s20, v190
        v_add_u32 v184, v192, v184
        v_add_u32 v187, 0x1000, v184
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
        v_mov_b32 v128, 0
        v_mov_b32 v129, 0
        v_mov_b32 v130, 0
        v_mov_b32 v131, 0
        v_mov_b32 v132, 0
        v_mov_b32 v133, 0
        v_mov_b32 v134, 0
        v_mov_b32 v135, 0
        v_mov_b32 v136, 0
        v_mov_b32 v137, 0
        v_mov_b32 v138, 0
        v_mov_b32 v139, 0
        v_mov_b32 v140, 0
        v_mov_b32 v141, 0
        v_mov_b32 v142, 0
        v_mov_b32 v143, 0
        v_mov_b32 v144, 0
        v_mov_b32 v145, 0
        v_mov_b32 v146, 0
        v_mov_b32 v147, 0
        v_mov_b32 v148, 0
        v_mov_b32 v149, 0
        v_mov_b32 v150, 0
        v_mov_b32 v151, 0
        v_mov_b32 v152, 0
        v_mov_b32 v153, 0
        v_mov_b32 v154, 0
        v_mov_b32 v155, 0
        v_mov_b32 v156, 0
        v_mov_b32 v157, 0
        v_mov_b32 v158, 0
        v_mov_b32 v159, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        // a Q4_0 step's eight scales: block j's d is the low half of the dword at 36 (j / 2)
        // for an even block and the high half of the dword at 36 (j / 2) + 16 for an odd one
        global_load_dword v160, v178, s[6:7] offset:0
        global_load_dword v161, v178, s[6:7] offset:16
        global_load_dword v162, v178, s[6:7] offset:36
        global_load_dword v163, v178, s[6:7] offset:52
        global_load_dword v164, v178, s[6:7] offset:72
        global_load_dword v165, v178, s[6:7] offset:88
        global_load_dword v166, v178, s[6:7] offset:108
        global_load_dword v167, v178, s[6:7] offset:124
        global_load_dword v168, v179, s[6:7] offset:0
        global_load_dword v169, v179, s[6:7] offset:16
        global_load_dword v170, v179, s[6:7] offset:36
        global_load_dword v171, v179, s[6:7] offset:52
        global_load_dword v172, v179, s[6:7] offset:72
        global_load_dword v173, v179, s[6:7] offset:88
        global_load_dword v174, v179, s[6:7] offset:108
        global_load_dword v175, v179, s[6:7] offset:124
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx3 v[8:10], v180, s[6:7] offset:0
        global_load_dwordx2 v[11:12], v180, s[6:7] offset:20
        global_load_dwordx3 v[13:15], v181, s[6:7] offset:0
        global_load_dwordx2 v[16:17], v181, s[6:7] offset:20
        global_load_dwordx3 v[18:20], v180, s[6:7] offset:36
        global_load_dwordx2 v[21:22], v180, s[6:7] offset:56
        global_load_dwordx3 v[23:25], v181, s[6:7] offset:36
        global_load_dwordx2 v[26:27], v181, s[6:7] offset:56
        global_load_dwordx3 v[28:30], v180, s[6:7] offset:72
        global_load_dwordx2 v[31:32], v180, s[6:7] offset:92
        global_load_dwordx3 v[33:35], v181, s[6:7] offset:72
        global_load_dwordx2 v[36:37], v181, s[6:7] offset:92
        global_load_dwordx3 v[38:40], v180, s[6:7] offset:108
        global_load_dwordx2 v[41:42], v180, s[6:7] offset:128
        global_load_dwordx3 v[43:45], v181, s[6:7] offset:108
        global_load_dwordx2 v[46:47], v181, s[6:7] offset:128
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v182, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v182, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v183, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v183, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v184, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v184, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v182, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v182, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v183, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v183, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v184, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v184, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v8, v9, v8, 2
        v_alignbyte_b32 v9, v10, v9, 2
        v_lshrrev_b32 v208, 4, v8
        v_lshrrev_b32 v209, 4, v9
        v_and_or_b32 v48, v8, s22, v176
        v_and_or_b32 v50, v9, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v8
        v_lshrrev_b32 v203, 8, v9
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v160 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v160 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v13, v14, v13, 2
        v_alignbyte_b32 v14, v15, v14, 2
        v_lshrrev_b32 v208, 4, v13
        v_lshrrev_b32 v209, 4, v14
        v_and_or_b32 v56, v13, s22, v176
        v_and_or_b32 v58, v14, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v13
        v_lshrrev_b32 v203, 8, v14
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v168 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[80:83], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[76:79], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[84:87], v[152:159]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v11
        v_lshrrev_b32 v209, 4, v12
        v_and_or_b32 v48, v11, s22, v176
        v_and_or_b32 v50, v12, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v11
        v_lshrrev_b32 v203, 8, v12
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v161 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v161 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v161 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v161 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v161 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v161 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v161 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v161 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v16
        v_lshrrev_b32 v209, 4, v17
        v_and_or_b32 v56, v16, s22, v176
        v_and_or_b32 v58, v17, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v16
        v_lshrrev_b32 v203, 8, v17
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[104:107], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[104:107], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[108:111], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[100:103], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[108:111], v[152:159]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v182, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v182, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v183, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v183, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v184, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v184, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v182, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v182, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v183, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v183, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v184, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v184, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v18, v19, v18, 2
        v_alignbyte_b32 v19, v20, v19, 2
        v_lshrrev_b32 v208, 4, v18
        v_lshrrev_b32 v209, 4, v19
        v_and_or_b32 v48, v18, s22, v176
        v_and_or_b32 v50, v19, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v18
        v_lshrrev_b32 v203, 8, v19
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v162 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v162 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v162 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v162 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v162 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v162 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v162 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v162 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v23, v24, v23, 2
        v_alignbyte_b32 v24, v25, v24, 2
        v_lshrrev_b32 v208, 4, v23
        v_lshrrev_b32 v209, 4, v24
        v_and_or_b32 v56, v23, s22, v176
        v_and_or_b32 v58, v24, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v23
        v_lshrrev_b32 v203, 8, v24
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v170 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[80:83], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[76:79], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[84:87], v[152:159]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v21
        v_lshrrev_b32 v209, 4, v22
        v_and_or_b32 v48, v21, s22, v176
        v_and_or_b32 v50, v22, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v21
        v_lshrrev_b32 v203, 8, v22
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v163 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v163 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v163 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v163 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v163 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v163 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v163 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v163 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v26
        v_lshrrev_b32 v209, 4, v27
        v_and_or_b32 v56, v26, s22, v176
        v_and_or_b32 v58, v27, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v26
        v_lshrrev_b32 v203, 8, v27
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[104:107], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[104:107], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[108:111], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[100:103], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[108:111], v[152:159]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v185, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v185, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v186, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v186, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v187, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v187, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v185, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v185, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v186, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v186, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v187, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v187, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v28, v29, v28, 2
        v_alignbyte_b32 v29, v30, v29, 2
        v_lshrrev_b32 v208, 4, v28
        v_lshrrev_b32 v209, 4, v29
        v_and_or_b32 v48, v28, s22, v176
        v_and_or_b32 v50, v29, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v28
        v_lshrrev_b32 v203, 8, v29
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v164 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v164 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v164 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v164 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v164 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v164 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v164 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v164 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v33, v34, v33, 2
        v_alignbyte_b32 v34, v35, v34, 2
        v_lshrrev_b32 v208, 4, v33
        v_lshrrev_b32 v209, 4, v34
        v_and_or_b32 v56, v33, s22, v176
        v_and_or_b32 v58, v34, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v33
        v_lshrrev_b32 v203, 8, v34
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v172 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[80:83], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[76:79], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[84:87], v[152:159]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v31
        v_lshrrev_b32 v209, 4, v32
        v_and_or_b32 v48, v31, s22, v176
        v_and_or_b32 v50, v32, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v31
        v_lshrrev_b32 v203, 8, v32
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v165 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v165 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v165 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v165 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v165 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v165 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v165 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v165 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v36
        v_lshrrev_b32 v209, 4, v37
        v_and_or_b32 v56, v36, s22, v176
        v_and_or_b32 v58, v37, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v36
        v_lshrrev_b32 v203, 8, v37
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[104:107], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[104:107], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[108:111], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[100:103], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[108:111], v[152:159]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v185, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v185, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v186, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v186, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v187, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v187, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v185, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v185, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v186, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v186, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v187, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v187, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v38, v39, v38, 2
        v_alignbyte_b32 v39, v40, v39, 2
        v_lshrrev_b32 v208, 4, v38
        v_lshrrev_b32 v209, 4, v39
        v_and_or_b32 v48, v38, s22, v176
        v_and_or_b32 v50, v39, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v38
        v_lshrrev_b32 v203, 8, v39
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v166 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v166 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v166 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v166 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v166 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v166 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v166 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v166 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v43, v44, v43, 2
        v_alignbyte_b32 v44, v45, v44, 2
        v_lshrrev_b32 v208, 4, v43
        v_lshrrev_b32 v209, 4, v44
        v_and_or_b32 v56, v43, s22, v176
        v_and_or_b32 v58, v44, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v43
        v_lshrrev_b32 v203, 8, v44
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v174 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[80:83], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[76:79], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[84:87], v[152:159]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v41
        v_lshrrev_b32 v209, 4, v42
        v_and_or_b32 v48, v41, s22, v176
        v_and_or_b32 v50, v42, s22, v176
        v_and_or_b32 v52, v208, s22, v176
        v_and_or_b32 v54, v209, s22, v176
        v_lshrrev_b32 v202, 8, v41
        v_lshrrev_b32 v203, 8, v42
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v49, v202, s22, v176
        v_and_or_b32 v51, v203, s22, v176
        v_and_or_b32 v53, v204, s22, v176
        v_and_or_b32 v55, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v177
        v_pk_add_f16 v49, v49, v177
        v_pk_add_f16 v50, v50, v177
        v_pk_add_f16 v51, v51, v177
        v_pk_add_f16 v52, v52, v177
        v_pk_add_f16 v53, v53, v177
        v_pk_add_f16 v54, v54, v177
        v_pk_add_f16 v55, v55, v177
        v_pk_mul_f16 v48, v48, v167 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v167 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v167 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v167 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v167 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v167 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v167 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v167 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v208, 4, v46
        v_lshrrev_b32 v209, 4, v47
        v_and_or_b32 v56, v46, s22, v176
        v_and_or_b32 v58, v47, s22, v176
        v_and_or_b32 v60, v208, s22, v176
        v_and_or_b32 v62, v209, s22, v176
        v_lshrrev_b32 v202, 8, v46
        v_lshrrev_b32 v203, 8, v47
        v_lshrrev_b32 v204, 8, v208
        v_lshrrev_b32 v205, 8, v209
        v_and_or_b32 v57, v202, s22, v176
        v_and_or_b32 v59, v203, s22, v176
        v_and_or_b32 v61, v204, s22, v176
        v_and_or_b32 v63, v205, s22, v176
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v177
        v_pk_add_f16 v57, v57, v177
        v_pk_add_f16 v58, v58, v177
        v_pk_add_f16 v59, v59, v177
        v_pk_add_f16 v60, v60, v177
        v_pk_add_f16 v61, v61, v177
        v_pk_add_f16 v62, v62, v177
        v_pk_add_f16 v63, v63, v177
        v_pk_mul_f16 v56, v56, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[112:119], v[48:51], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[48:51], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[104:107], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[56:59], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[56:59], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[56:59], v[104:107], v[152:159]
        v_wmma_f32_16x16x16_f16 v[112:119], v[52:55], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[52:55], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[108:111], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[60:63], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[60:63], v[100:103], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[60:63], v[108:111], v[152:159]
        v_add_u32 v178, s26, v178
        v_add_u32 v180, s26, v180
        v_add_u32 v179, s26, v179
        v_add_u32 v181, s26, v181
        v_add_u32 v182, 8192, v182
        v_add_u32 v185, 8192, v185
        v_add_u32 v183, 8192, v183
        v_add_u32 v186, 8192, v186
        v_add_u32 v184, 8192, v184
        v_add_u32 v187, 8192, v187
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v192, 3, v4
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v112, v64, v112
        v_add_f32 v113, v65, v113
        v_add_f32 v114, v66, v114
        v_add_f32 v115, v67, v115
        v_add_f32 v116, v68, v116
        v_add_f32 v117, v69, v117
        v_add_f32 v118, v70, v118
        v_add_f32 v119, v71, v119
.Lstore_0_0:
        global_store_dwordx4 v190, v[112:115], s[4:5]
        global_store_dwordx4 v190, v[116:119], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v120, v64, v120
        v_add_f32 v121, v65, v121
        v_add_f32 v122, v66, v122
        v_add_f32 v123, v67, v123
        v_add_f32 v124, v68, v124
        v_add_f32 v125, v69, v125
        v_add_f32 v126, v70, v126
        v_add_f32 v127, v71, v127
.Lstore_0_1:
        global_store_dwordx4 v190, v[120:123], s[4:5]
        global_store_dwordx4 v190, v[124:127], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v128, v64, v128
        v_add_f32 v129, v65, v129
        v_add_f32 v130, v66, v130
        v_add_f32 v131, v67, v131
        v_add_f32 v132, v68, v132
        v_add_f32 v133, v69, v133
        v_add_f32 v134, v70, v134
        v_add_f32 v135, v71, v135
.Lstore_0_2:
        global_store_dwordx4 v190, v[128:131], s[4:5]
        global_store_dwordx4 v190, v[132:135], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v136, v64, v136
        v_add_f32 v137, v65, v137
        v_add_f32 v138, v66, v138
        v_add_f32 v139, v67, v139
        v_add_f32 v140, v68, v140
        v_add_f32 v141, v69, v141
        v_add_f32 v142, v70, v142
        v_add_f32 v143, v71, v143
.Lstore_1_0:
        global_store_dwordx4 v190, v[136:139], s[4:5]
        global_store_dwordx4 v190, v[140:143], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v144, v64, v144
        v_add_f32 v145, v65, v145
        v_add_f32 v146, v66, v146
        v_add_f32 v147, v67, v147
        v_add_f32 v148, v68, v148
        v_add_f32 v149, v69, v149
        v_add_f32 v150, v70, v150
        v_add_f32 v151, v71, v151
.Lstore_1_1:
        global_store_dwordx4 v190, v[144:147], s[4:5]
        global_store_dwordx4 v190, v[148:151], s[4:5] offset:16
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v190, s[4:5]
        global_load_dwordx4 v[68:71], v190, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v152, v64, v152
        v_add_f32 v153, v65, v153
        v_add_f32 v154, v66, v154
        v_add_f32 v155, v67, v155
        v_add_f32 v156, v68, v156
        v_add_f32 v157, v69, v157
        v_add_f32 v158, v70, v158
        v_add_f32 v159, v71, v159
.Lstore_1_2:
        global_store_dwordx4 v190, v[152:155], s[4:5]
        global_store_dwordx4 v190, v[156:159], s[4:5] offset:16
        // **the same rows into the mirror**, the tile's tokens below the mirror's (the pass's real rows), as
        // f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s48, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[112:115], s[34:35]
        global_store_dwordx4 v190, v[116:119], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[120:123], s[34:35]
        global_store_dwordx4 v190, v[124:127], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[128:131], s[34:35]
        global_store_dwordx4 v190, v[132:135], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[136:139], s[34:35]
        global_store_dwordx4 v190, v[140:143], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[144:147], s[34:35]
        global_store_dwordx4 v190, v[148:151], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        global_store_dwordx4 v190, v[152:155], s[34:35]
        global_store_dwordx4 v190, v[156:159], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        v_bfe_u32 v64, v112, 16, 1
        v_add3_u32 v64, v112, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v112, v112
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v113, 16, 1
        v_add3_u32 v65, v113, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v113, v113
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v112, v65, v64, 0x7060302
        v_bfe_u32 v64, v114, 16, 1
        v_add3_u32 v64, v114, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v114, v114
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v115, 16, 1
        v_add3_u32 v65, v115, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v115, v115
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v113, v65, v64, 0x7060302
        v_bfe_u32 v64, v116, 16, 1
        v_add3_u32 v64, v116, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v116, v116
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v117, 16, 1
        v_add3_u32 v65, v117, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v117, v117
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v114, v65, v64, 0x7060302
        v_bfe_u32 v64, v118, 16, 1
        v_add3_u32 v64, v118, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v118, v118
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v119, 16, 1
        v_add3_u32 v65, v119, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v119, v119
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v115, v65, v64, 0x7060302
        v_lshrrev_b32 v190, 1, v190
        global_store_dwordx4 v190, v[112:115], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        v_bfe_u32 v64, v120, 16, 1
        v_add3_u32 v64, v120, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v120, v120
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v121, 16, 1
        v_add3_u32 v65, v121, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v121, v121
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v120, v65, v64, 0x7060302
        v_bfe_u32 v64, v122, 16, 1
        v_add3_u32 v64, v122, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v122, v122
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v123, 16, 1
        v_add3_u32 v65, v123, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v123, v123
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v121, v65, v64, 0x7060302
        v_bfe_u32 v64, v124, 16, 1
        v_add3_u32 v64, v124, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v124, v124
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v125, 16, 1
        v_add3_u32 v65, v125, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v125, v125
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v122, v65, v64, 0x7060302
        v_bfe_u32 v64, v126, 16, 1
        v_add3_u32 v64, v126, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v126, v126
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v127, 16, 1
        v_add3_u32 v65, v127, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v127, v127
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v123, v65, v64, 0x7060302
        v_lshrrev_b32 v190, 1, v190
        global_store_dwordx4 v190, v[120:123], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        v_bfe_u32 v64, v128, 16, 1
        v_add3_u32 v64, v128, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v128, v128
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v129, 16, 1
        v_add3_u32 v65, v129, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v129, v129
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v128, v65, v64, 0x7060302
        v_bfe_u32 v64, v130, 16, 1
        v_add3_u32 v64, v130, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v130, v130
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v131, 16, 1
        v_add3_u32 v65, v131, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v131, v131
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v129, v65, v64, 0x7060302
        v_bfe_u32 v64, v132, 16, 1
        v_add3_u32 v64, v132, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v132, v132
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v133, 16, 1
        v_add3_u32 v65, v133, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v133, v133
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v130, v65, v64, 0x7060302
        v_bfe_u32 v64, v134, 16, 1
        v_add3_u32 v64, v134, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v134, v134
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v135, 16, 1
        v_add3_u32 v65, v135, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v135, v135
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v131, v65, v64, 0x7060302
        v_lshrrev_b32 v190, 1, v190
        global_store_dwordx4 v190, v[128:131], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        v_bfe_u32 v64, v136, 16, 1
        v_add3_u32 v64, v136, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v136, v136
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v137, 16, 1
        v_add3_u32 v65, v137, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v137, v137
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v136, v65, v64, 0x7060302
        v_bfe_u32 v64, v138, 16, 1
        v_add3_u32 v64, v138, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v138, v138
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v139, 16, 1
        v_add3_u32 v65, v139, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v139, v139
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v137, v65, v64, 0x7060302
        v_bfe_u32 v64, v140, 16, 1
        v_add3_u32 v64, v140, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v140, v140
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v141, 16, 1
        v_add3_u32 v65, v141, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v141, v141
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v138, v65, v64, 0x7060302
        v_bfe_u32 v64, v142, 16, 1
        v_add3_u32 v64, v142, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v142, v142
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v143, 16, 1
        v_add3_u32 v65, v143, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v143, v143
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v139, v65, v64, 0x7060302
        v_lshrrev_b32 v190, 1, v190
        global_store_dwordx4 v190, v[136:139], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 16, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        v_bfe_u32 v64, v144, 16, 1
        v_add3_u32 v64, v144, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v144, v144
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v145, 16, 1
        v_add3_u32 v65, v145, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v145, v145
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v144, v65, v64, 0x7060302
        v_bfe_u32 v64, v146, 16, 1
        v_add3_u32 v64, v146, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v146, v146
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v147, 16, 1
        v_add3_u32 v65, v147, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v147, v147
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v145, v65, v64, 0x7060302
        v_bfe_u32 v64, v148, 16, 1
        v_add3_u32 v64, v148, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v148, v148
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v149, 16, 1
        v_add3_u32 v65, v149, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v149, v149
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v146, v65, v64, 0x7060302
        v_bfe_u32 v64, v150, 16, 1
        v_add3_u32 v64, v150, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v150, v150
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v151, 16, 1
        v_add3_u32 v65, v151, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v151, v151
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v147, v65, v64, 0x7060302
        v_lshrrev_b32 v190, 1, v190
        global_store_dwordx4 v190, v[144:147], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v190, v189, v3
        v_add_u32 v190, 32, v190
        v_cmp_gt_u32 vcc_lo, s33, v190
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v190, s11, v190
        v_add_u32 v191, v188, v192
        v_add_u32 v191, 16, v191
        v_add_u32 v190, v191, v190
        v_lshlrev_b32 v190, 2, v190
        v_bfe_u32 v64, v152, 16, 1
        v_add3_u32 v64, v152, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v152, v152
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v153, 16, 1
        v_add3_u32 v65, v153, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v153, v153
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v152, v65, v64, 0x7060302
        v_bfe_u32 v64, v154, 16, 1
        v_add3_u32 v64, v154, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v154, v154
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v155, 16, 1
        v_add3_u32 v65, v155, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v155, v155
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v153, v65, v64, 0x7060302
        v_bfe_u32 v64, v156, 16, 1
        v_add3_u32 v64, v156, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v156, v156
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v157, 16, 1
        v_add3_u32 v65, v157, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v157, v157
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v154, v65, v64, 0x7060302
        v_bfe_u32 v64, v158, 16, 1
        v_add3_u32 v64, v158, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v158, v158
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v159, 16, 1
        v_add3_u32 v65, v159, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v159, v159
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v155, v65, v64, 0x7060302
        v_lshrrev_b32 v190, 1, v190
        global_store_dwordx4 v190, v[152:155], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s48
        s_wait_loadcnt 0x0
        s_endpgm
