// =============================================================================
// File: q4_0_gemm_f16_gfx1201_v1.s
// Description: gfx1201 Q4_0 matrix product on half-precision WMMA over the file's row-major 18-byte blocks: the Q4_K program's walk, tile and matrix steps, a block's codes realigned from the dword below them where they sit two bytes past one, and each value d * (q - 8) folded into the matrix operand in half precision, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_0_gemm_f16_gfx1201_v1.s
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
        v_and_b32 v224, 3, v2
        v_mul_u32_u24 v222, 32, v224
        v_add_u32 v222, s17, v222
        v_lshrrev_b32 v223, 2, v2
        v_mul_u32_u24 v223, 64, v223
        v_add_u32 v223, s19, v223
        v_mov_b32 v208, 0x64006400
        // the seed and the eight the codes are stored above, removed together: -1032
        v_mov_b32 v209, 0xe408e408
        v_lshlrev_b32 v225, 3, v4
        v_add_u32 v224, 0, v3
        v_add_u32 v224, v222, v224
        v_lshrrev_b32 v236, s25, v224
        v_mul_lo_u32 v210, s18, v236
        v_and_b32 v236, s27, v224
        v_mul_u32_u24 v236, 144, v236
        v_add_u32 v210, v236, v210
        v_add_u32 v212, v225, v210
        v_add_u32 v212, 0, v212
        v_add_u32 v224, 16, v3
        v_add_u32 v224, v222, v224
        v_lshrrev_b32 v236, s25, v224
        v_mul_lo_u32 v211, s18, v236
        v_and_b32 v236, s27, v224
        v_mul_u32_u24 v236, 144, v236
        v_add_u32 v211, v236, v211
        v_add_u32 v213, v225, v211
        v_add_u32 v213, 0, v213
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v226, 4, v1
        v_lshrrev_b32 v227, 4, v223
        v_add_u32 v224, 0, v227
        v_mul_lo_u32 v214, s20, v224
        v_add_u32 v214, v226, v214
        v_add_u32 v218, 0x1000, v214
        v_add_u32 v224, 1, v227
        v_mul_lo_u32 v215, s20, v224
        v_add_u32 v215, v226, v215
        v_add_u32 v219, 0x1000, v215
        v_add_u32 v224, 2, v227
        v_mul_lo_u32 v216, s20, v224
        v_add_u32 v216, v226, v216
        v_add_u32 v220, 0x1000, v216
        v_add_u32 v224, 3, v227
        v_mul_lo_u32 v217, s20, v224
        v_add_u32 v217, v226, v217
        v_add_u32 v221, 0x1000, v217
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
        v_mov_b32 v160, 0
        v_mov_b32 v161, 0
        v_mov_b32 v162, 0
        v_mov_b32 v163, 0
        v_mov_b32 v164, 0
        v_mov_b32 v165, 0
        v_mov_b32 v166, 0
        v_mov_b32 v167, 0
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        v_mov_b32 v176, 0
        v_mov_b32 v177, 0
        v_mov_b32 v178, 0
        v_mov_b32 v179, 0
        v_mov_b32 v180, 0
        v_mov_b32 v181, 0
        v_mov_b32 v182, 0
        v_mov_b32 v183, 0
        v_mov_b32 v184, 0
        v_mov_b32 v185, 0
        v_mov_b32 v186, 0
        v_mov_b32 v187, 0
        v_mov_b32 v188, 0
        v_mov_b32 v189, 0
        v_mov_b32 v190, 0
        v_mov_b32 v191, 0
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        // a Q4_0 step's eight scales: block j's d is the low half of the dword at 36 (j / 2)
        // for an even block and the high half of the dword at 36 (j / 2) + 16 for an odd one
        global_load_dword v192, v210, s[6:7] offset:0
        global_load_dword v193, v210, s[6:7] offset:16
        global_load_dword v194, v210, s[6:7] offset:36
        global_load_dword v195, v210, s[6:7] offset:52
        global_load_dword v196, v210, s[6:7] offset:72
        global_load_dword v197, v210, s[6:7] offset:88
        global_load_dword v198, v210, s[6:7] offset:108
        global_load_dword v199, v210, s[6:7] offset:124
        global_load_dword v200, v211, s[6:7] offset:0
        global_load_dword v201, v211, s[6:7] offset:16
        global_load_dword v202, v211, s[6:7] offset:36
        global_load_dword v203, v211, s[6:7] offset:52
        global_load_dword v204, v211, s[6:7] offset:72
        global_load_dword v205, v211, s[6:7] offset:88
        global_load_dword v206, v211, s[6:7] offset:108
        global_load_dword v207, v211, s[6:7] offset:124
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx3 v[8:10], v212, s[6:7] offset:0
        global_load_dwordx2 v[11:12], v212, s[6:7] offset:20
        global_load_dwordx3 v[13:15], v213, s[6:7] offset:0
        global_load_dwordx2 v[16:17], v213, s[6:7] offset:20
        global_load_dwordx3 v[18:20], v212, s[6:7] offset:36
        global_load_dwordx2 v[21:22], v212, s[6:7] offset:56
        global_load_dwordx3 v[23:25], v213, s[6:7] offset:36
        global_load_dwordx2 v[26:27], v213, s[6:7] offset:56
        global_load_dwordx3 v[28:30], v212, s[6:7] offset:72
        global_load_dwordx2 v[31:32], v212, s[6:7] offset:92
        global_load_dwordx3 v[33:35], v213, s[6:7] offset:72
        global_load_dwordx2 v[36:37], v213, s[6:7] offset:92
        global_load_dwordx3 v[38:40], v212, s[6:7] offset:108
        global_load_dwordx2 v[41:42], v212, s[6:7] offset:128
        global_load_dwordx3 v[43:45], v213, s[6:7] offset:108
        global_load_dwordx2 v[46:47], v213, s[6:7] offset:128
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v214, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v214, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v215, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v215, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v216, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v216, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v217, s[8:9] offset:0
        global_load_dwordx4 v[92:95], v217, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v214, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v214, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v215, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v215, s[8:9] offset:1536
        global_load_dwordx4 v[112:115], v216, s[8:9] offset:1024
        global_load_dwordx4 v[116:119], v216, s[8:9] offset:1536
        global_load_dwordx4 v[120:123], v217, s[8:9] offset:1024
        global_load_dwordx4 v[124:127], v217, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v8, v9, v8, 2
        v_alignbyte_b32 v9, v10, v9, 2
        v_lshrrev_b32 v242, 4, v8
        v_lshrrev_b32 v243, 4, v9
        v_and_or_b32 v48, v8, s22, v208
        v_and_or_b32 v50, v9, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v8
        v_lshrrev_b32 v237, 8, v9
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v192 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v192 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v192 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v192 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v192 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v192 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v192 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v192 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v13, v14, v13, 2
        v_alignbyte_b32 v14, v15, v14, 2
        v_lshrrev_b32 v242, 4, v13
        v_lshrrev_b32 v243, 4, v14
        v_and_or_b32 v56, v13, s22, v208
        v_and_or_b32 v58, v14, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v13
        v_lshrrev_b32 v237, 8, v14
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v200 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v200 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[88:91], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[84:87], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[92:95], v[184:191]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v11
        v_lshrrev_b32 v243, 4, v12
        v_and_or_b32 v48, v11, s22, v208
        v_and_or_b32 v50, v12, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v11
        v_lshrrev_b32 v237, 8, v12
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v193 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v193 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v193 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v193 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v193 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v193 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v193 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v193 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v16
        v_lshrrev_b32 v243, 4, v17
        v_and_or_b32 v56, v16, s22, v208
        v_and_or_b32 v58, v17, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v16
        v_lshrrev_b32 v237, 8, v17
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v201 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[120:123], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[120:123], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[124:127], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[116:119], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[124:127], v[184:191]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v214, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v214, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v215, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v215, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v216, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v216, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v217, s[8:9] offset:2048
        global_load_dwordx4 v[92:95], v217, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v214, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v214, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v215, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v215, s[8:9] offset:3584
        global_load_dwordx4 v[112:115], v216, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v216, s[8:9] offset:3584
        global_load_dwordx4 v[120:123], v217, s[8:9] offset:3072
        global_load_dwordx4 v[124:127], v217, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v18, v19, v18, 2
        v_alignbyte_b32 v19, v20, v19, 2
        v_lshrrev_b32 v242, 4, v18
        v_lshrrev_b32 v243, 4, v19
        v_and_or_b32 v48, v18, s22, v208
        v_and_or_b32 v50, v19, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v18
        v_lshrrev_b32 v237, 8, v19
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v194 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v194 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v194 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v194 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v194 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v194 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v194 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v194 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v23, v24, v23, 2
        v_alignbyte_b32 v24, v25, v24, 2
        v_lshrrev_b32 v242, 4, v23
        v_lshrrev_b32 v243, 4, v24
        v_and_or_b32 v56, v23, s22, v208
        v_and_or_b32 v58, v24, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v23
        v_lshrrev_b32 v237, 8, v24
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v202 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v202 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[88:91], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[84:87], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[92:95], v[184:191]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v21
        v_lshrrev_b32 v243, 4, v22
        v_and_or_b32 v48, v21, s22, v208
        v_and_or_b32 v50, v22, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v21
        v_lshrrev_b32 v237, 8, v22
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v195 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v195 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v195 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v195 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v195 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v195 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v195 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v195 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v26
        v_lshrrev_b32 v243, 4, v27
        v_and_or_b32 v56, v26, s22, v208
        v_and_or_b32 v58, v27, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v26
        v_lshrrev_b32 v237, 8, v27
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v203 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[120:123], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[120:123], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[124:127], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[116:119], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[124:127], v[184:191]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v218, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v218, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v219, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v219, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v220, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v220, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v221, s[8:9] offset:0
        global_load_dwordx4 v[92:95], v221, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v218, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v218, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v219, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v219, s[8:9] offset:1536
        global_load_dwordx4 v[112:115], v220, s[8:9] offset:1024
        global_load_dwordx4 v[116:119], v220, s[8:9] offset:1536
        global_load_dwordx4 v[120:123], v221, s[8:9] offset:1024
        global_load_dwordx4 v[124:127], v221, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v28, v29, v28, 2
        v_alignbyte_b32 v29, v30, v29, 2
        v_lshrrev_b32 v242, 4, v28
        v_lshrrev_b32 v243, 4, v29
        v_and_or_b32 v48, v28, s22, v208
        v_and_or_b32 v50, v29, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v28
        v_lshrrev_b32 v237, 8, v29
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v196 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v196 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v196 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v196 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v196 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v196 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v196 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v196 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v33, v34, v33, 2
        v_alignbyte_b32 v34, v35, v34, 2
        v_lshrrev_b32 v242, 4, v33
        v_lshrrev_b32 v243, 4, v34
        v_and_or_b32 v56, v33, s22, v208
        v_and_or_b32 v58, v34, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v33
        v_lshrrev_b32 v237, 8, v34
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v204 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v204 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v204 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v204 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v204 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v204 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v204 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v204 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[88:91], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[84:87], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[92:95], v[184:191]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v31
        v_lshrrev_b32 v243, 4, v32
        v_and_or_b32 v48, v31, s22, v208
        v_and_or_b32 v50, v32, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v31
        v_lshrrev_b32 v237, 8, v32
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v197 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v197 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v197 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v197 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v197 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v197 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v197 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v197 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v36
        v_lshrrev_b32 v243, 4, v37
        v_and_or_b32 v56, v36, s22, v208
        v_and_or_b32 v58, v37, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v36
        v_lshrrev_b32 v237, 8, v37
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v205 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[120:123], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[120:123], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[124:127], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[116:119], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[124:127], v[184:191]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[64:67], v218, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v218, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v219, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v219, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v220, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v220, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v221, s[8:9] offset:2048
        global_load_dwordx4 v[92:95], v221, s[8:9] offset:2560
        global_load_dwordx4 v[96:99], v218, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v218, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v219, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v219, s[8:9] offset:3584
        global_load_dwordx4 v[112:115], v220, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v220, s[8:9] offset:3584
        global_load_dwordx4 v[120:123], v221, s[8:9] offset:3072
        global_load_dwordx4 v[124:127], v221, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v38, v39, v38, 2
        v_alignbyte_b32 v39, v40, v39, 2
        v_lshrrev_b32 v242, 4, v38
        v_lshrrev_b32 v243, 4, v39
        v_and_or_b32 v48, v38, s22, v208
        v_and_or_b32 v50, v39, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v38
        v_lshrrev_b32 v237, 8, v39
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v198 op_sel_hi:[1,0]
        v_pk_mul_f16 v49, v49, v198 op_sel_hi:[1,0]
        v_pk_mul_f16 v50, v50, v198 op_sel_hi:[1,0]
        v_pk_mul_f16 v51, v51, v198 op_sel_hi:[1,0]
        v_pk_mul_f16 v52, v52, v198 op_sel_hi:[1,0]
        v_pk_mul_f16 v53, v53, v198 op_sel_hi:[1,0]
        v_pk_mul_f16 v54, v54, v198 op_sel_hi:[1,0]
        v_pk_mul_f16 v55, v55, v198 op_sel_hi:[1,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v43, v44, v43, 2
        v_alignbyte_b32 v44, v45, v44, 2
        v_lshrrev_b32 v242, 4, v43
        v_lshrrev_b32 v243, 4, v44
        v_and_or_b32 v56, v43, s22, v208
        v_and_or_b32 v58, v44, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v43
        v_lshrrev_b32 v237, 8, v44
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v206 op_sel_hi:[1,0]
        v_pk_mul_f16 v57, v57, v206 op_sel_hi:[1,0]
        v_pk_mul_f16 v58, v58, v206 op_sel_hi:[1,0]
        v_pk_mul_f16 v59, v59, v206 op_sel_hi:[1,0]
        v_pk_mul_f16 v60, v60, v206 op_sel_hi:[1,0]
        v_pk_mul_f16 v61, v61, v206 op_sel_hi:[1,0]
        v_pk_mul_f16 v62, v62, v206 op_sel_hi:[1,0]
        v_pk_mul_f16 v63, v63, v206 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[88:91], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[84:87], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[92:95], v[184:191]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v41
        v_lshrrev_b32 v243, 4, v42
        v_and_or_b32 v48, v41, s22, v208
        v_and_or_b32 v50, v42, s22, v208
        v_and_or_b32 v52, v242, s22, v208
        v_and_or_b32 v54, v243, s22, v208
        v_lshrrev_b32 v236, 8, v41
        v_lshrrev_b32 v237, 8, v42
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v49, v236, s22, v208
        v_and_or_b32 v51, v237, s22, v208
        v_and_or_b32 v53, v238, s22, v208
        v_and_or_b32 v55, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v48, v48, v209
        v_pk_add_f16 v49, v49, v209
        v_pk_add_f16 v50, v50, v209
        v_pk_add_f16 v51, v51, v209
        v_pk_add_f16 v52, v52, v209
        v_pk_add_f16 v53, v53, v209
        v_pk_add_f16 v54, v54, v209
        v_pk_add_f16 v55, v55, v209
        v_pk_mul_f16 v48, v48, v199 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v49, v49, v199 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v50, v50, v199 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v51, v51, v199 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v52, v52, v199 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v53, v53, v199 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v54, v54, v199 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v55, v55, v199 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v242, 4, v46
        v_lshrrev_b32 v243, 4, v47
        v_and_or_b32 v56, v46, s22, v208
        v_and_or_b32 v58, v47, s22, v208
        v_and_or_b32 v60, v242, s22, v208
        v_and_or_b32 v62, v243, s22, v208
        v_lshrrev_b32 v236, 8, v46
        v_lshrrev_b32 v237, 8, v47
        v_lshrrev_b32 v238, 8, v242
        v_lshrrev_b32 v239, 8, v243
        v_and_or_b32 v57, v236, s22, v208
        v_and_or_b32 v59, v237, s22, v208
        v_and_or_b32 v61, v238, s22, v208
        v_and_or_b32 v63, v239, s22, v208
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v56, v56, v209
        v_pk_add_f16 v57, v57, v209
        v_pk_add_f16 v58, v58, v209
        v_pk_add_f16 v59, v59, v209
        v_pk_add_f16 v60, v60, v209
        v_pk_add_f16 v61, v61, v209
        v_pk_add_f16 v62, v62, v209
        v_pk_add_f16 v63, v63, v209
        v_pk_mul_f16 v56, v56, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v57, v57, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v58, v58, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v59, v59, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v60, v60, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v61, v61, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v62, v62, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v63, v63, v207 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[120:123], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[56:59], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[56:59], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[56:59], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[56:59], v[120:123], v[184:191]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[124:127], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[60:63], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[60:63], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[60:63], v[116:119], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[60:63], v[124:127], v[184:191]
        v_add_u32 v210, s26, v210
        v_add_u32 v212, s26, v212
        v_add_u32 v211, s26, v211
        v_add_u32 v213, s26, v213
        v_add_u32 v214, 8192, v214
        v_add_u32 v218, 8192, v218
        v_add_u32 v215, 8192, v215
        v_add_u32 v219, 8192, v219
        v_add_u32 v216, 8192, v216
        v_add_u32 v220, 8192, v220
        v_add_u32 v217, 8192, v217
        v_add_u32 v221, 8192, v221
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v226, 3, v4
        v_add_u32 v224, v223, v3
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v128, v64, v128
        v_add_f32 v129, v65, v129
        v_add_f32 v130, v66, v130
        v_add_f32 v131, v67, v131
        v_add_f32 v132, v68, v132
        v_add_f32 v133, v69, v133
        v_add_f32 v134, v70, v134
        v_add_f32 v135, v71, v135
.Lstore_0_0:
        global_store_dwordx4 v224, v[128:131], s[4:5]
        global_store_dwordx4 v224, v[132:135], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 16, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v136, v64, v136
        v_add_f32 v137, v65, v137
        v_add_f32 v138, v66, v138
        v_add_f32 v139, v67, v139
        v_add_f32 v140, v68, v140
        v_add_f32 v141, v69, v141
        v_add_f32 v142, v70, v142
        v_add_f32 v143, v71, v143
.Lstore_0_1:
        global_store_dwordx4 v224, v[136:139], s[4:5]
        global_store_dwordx4 v224, v[140:143], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 32, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v144, v64, v144
        v_add_f32 v145, v65, v145
        v_add_f32 v146, v66, v146
        v_add_f32 v147, v67, v147
        v_add_f32 v148, v68, v148
        v_add_f32 v149, v69, v149
        v_add_f32 v150, v70, v150
        v_add_f32 v151, v71, v151
.Lstore_0_2:
        global_store_dwordx4 v224, v[144:147], s[4:5]
        global_store_dwordx4 v224, v[148:151], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 48, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_3
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v152, v64, v152
        v_add_f32 v153, v65, v153
        v_add_f32 v154, v66, v154
        v_add_f32 v155, v67, v155
        v_add_f32 v156, v68, v156
        v_add_f32 v157, v69, v157
        v_add_f32 v158, v70, v158
        v_add_f32 v159, v71, v159
.Lstore_0_3:
        global_store_dwordx4 v224, v[152:155], s[4:5]
        global_store_dwordx4 v224, v[156:159], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v160, v64, v160
        v_add_f32 v161, v65, v161
        v_add_f32 v162, v66, v162
        v_add_f32 v163, v67, v163
        v_add_f32 v164, v68, v164
        v_add_f32 v165, v69, v165
        v_add_f32 v166, v70, v166
        v_add_f32 v167, v71, v167
.Lstore_1_0:
        global_store_dwordx4 v224, v[160:163], s[4:5]
        global_store_dwordx4 v224, v[164:167], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 16, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v168, v64, v168
        v_add_f32 v169, v65, v169
        v_add_f32 v170, v66, v170
        v_add_f32 v171, v67, v171
        v_add_f32 v172, v68, v172
        v_add_f32 v173, v69, v173
        v_add_f32 v174, v70, v174
        v_add_f32 v175, v71, v175
.Lstore_1_1:
        global_store_dwordx4 v224, v[168:171], s[4:5]
        global_store_dwordx4 v224, v[172:175], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 32, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v176, v64, v176
        v_add_f32 v177, v65, v177
        v_add_f32 v178, v66, v178
        v_add_f32 v179, v67, v179
        v_add_f32 v180, v68, v180
        v_add_f32 v181, v69, v181
        v_add_f32 v182, v70, v182
        v_add_f32 v183, v71, v183
.Lstore_1_2:
        global_store_dwordx4 v224, v[176:179], s[4:5]
        global_store_dwordx4 v224, v[180:183], s[4:5] offset:16
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 48, v224
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_3
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[64:67], v224, s[4:5]
        global_load_dwordx4 v[68:71], v224, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v184, v64, v184
        v_add_f32 v185, v65, v185
        v_add_f32 v186, v66, v186
        v_add_f32 v187, v67, v187
        v_add_f32 v188, v68, v188
        v_add_f32 v189, v69, v189
        v_add_f32 v190, v70, v190
        v_add_f32 v191, v71, v191
.Lstore_1_3:
        global_store_dwordx4 v224, v[184:187], s[4:5]
        global_store_dwordx4 v224, v[188:191], s[4:5] offset:16
        // **the same rows into the mirror**, the tile's tokens below the mirror's (the pass's real rows), as
        // f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s48, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[128:131], s[34:35]
        global_store_dwordx4 v224, v[132:135], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 16, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[136:139], s[34:35]
        global_store_dwordx4 v224, v[140:143], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 32, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[144:147], s[34:35]
        global_store_dwordx4 v224, v[148:151], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 48, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[152:155], s[34:35]
        global_store_dwordx4 v224, v[156:159], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[160:163], s[34:35]
        global_store_dwordx4 v224, v[164:167], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 16, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[168:171], s[34:35]
        global_store_dwordx4 v224, v[172:175], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 32, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[176:179], s[34:35]
        global_store_dwordx4 v224, v[180:183], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 48, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[184:187], s[34:35]
        global_store_dwordx4 v224, v[188:191], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        v_bfe_u32 v64, v128, 16, 1
        v_add3_u32 v64, v128, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v128, v128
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
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[128:131], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 16, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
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
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[136:139], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 32, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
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
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[144:147], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 48, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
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
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[152:155], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        v_bfe_u32 v64, v160, 16, 1
        v_add3_u32 v64, v160, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v160, v160
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v161, 16, 1
        v_add3_u32 v65, v161, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v161, v161
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v160, v65, v64, 0x7060302
        v_bfe_u32 v64, v162, 16, 1
        v_add3_u32 v64, v162, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v162, v162
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v163, 16, 1
        v_add3_u32 v65, v163, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v163, v163
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v161, v65, v64, 0x7060302
        v_bfe_u32 v64, v164, 16, 1
        v_add3_u32 v64, v164, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v164, v164
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v165, 16, 1
        v_add3_u32 v65, v165, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v165, v165
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v162, v65, v64, 0x7060302
        v_bfe_u32 v64, v166, 16, 1
        v_add3_u32 v64, v166, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v166, v166
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v167, 16, 1
        v_add3_u32 v65, v167, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v167, v167
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v163, v65, v64, 0x7060302
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[160:163], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 16, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        v_bfe_u32 v64, v168, 16, 1
        v_add3_u32 v64, v168, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v168, v168
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v169, 16, 1
        v_add3_u32 v65, v169, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v169, v169
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v168, v65, v64, 0x7060302
        v_bfe_u32 v64, v170, 16, 1
        v_add3_u32 v64, v170, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v170, v170
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v171, 16, 1
        v_add3_u32 v65, v171, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v171, v171
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v169, v65, v64, 0x7060302
        v_bfe_u32 v64, v172, 16, 1
        v_add3_u32 v64, v172, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v172, v172
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v173, 16, 1
        v_add3_u32 v65, v173, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v173, v173
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v170, v65, v64, 0x7060302
        v_bfe_u32 v64, v174, 16, 1
        v_add3_u32 v64, v174, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v174, v174
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v175, 16, 1
        v_add3_u32 v65, v175, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v175, v175
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v171, v65, v64, 0x7060302
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[168:171], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 32, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        v_bfe_u32 v64, v176, 16, 1
        v_add3_u32 v64, v176, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v176, v176
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v177, 16, 1
        v_add3_u32 v65, v177, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v177, v177
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v176, v65, v64, 0x7060302
        v_bfe_u32 v64, v178, 16, 1
        v_add3_u32 v64, v178, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v178, v178
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v179, 16, 1
        v_add3_u32 v65, v179, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v179, v179
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v177, v65, v64, 0x7060302
        v_bfe_u32 v64, v180, 16, 1
        v_add3_u32 v64, v180, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v180, v180
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v181, 16, 1
        v_add3_u32 v65, v181, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v181, v181
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v178, v65, v64, 0x7060302
        v_bfe_u32 v64, v182, 16, 1
        v_add3_u32 v64, v182, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v182, v182
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v183, 16, 1
        v_add3_u32 v65, v183, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v183, v183
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v179, v65, v64, 0x7060302
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[176:179], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v224, v223, v3
        v_add_u32 v224, 48, v224
        v_cmp_gt_u32 vcc_lo, s33, v224
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v224, s11, v224
        v_add_u32 v225, v222, v226
        v_add_u32 v225, 16, v225
        v_add_u32 v224, v225, v224
        v_lshlrev_b32 v224, 2, v224
        v_bfe_u32 v64, v184, 16, 1
        v_add3_u32 v64, v184, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v184, v184
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v185, 16, 1
        v_add3_u32 v65, v185, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v185, v185
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v184, v65, v64, 0x7060302
        v_bfe_u32 v64, v186, 16, 1
        v_add3_u32 v64, v186, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v186, v186
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v187, 16, 1
        v_add3_u32 v65, v187, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v187, v187
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v185, v65, v64, 0x7060302
        v_bfe_u32 v64, v188, 16, 1
        v_add3_u32 v64, v188, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v188, v188
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v189, 16, 1
        v_add3_u32 v65, v189, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v189, v189
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v186, v65, v64, 0x7060302
        v_bfe_u32 v64, v190, 16, 1
        v_add3_u32 v64, v190, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v190, v190
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v191, 16, 1
        v_add3_u32 v65, v191, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v191, v191
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v187, v65, v64, 0x7060302
        v_lshrrev_b32 v224, 1, v224
        global_store_dwordx4 v224, v[184:187], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s48
        s_wait_loadcnt 0x0
        s_endpgm
