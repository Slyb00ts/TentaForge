// =============================================================================
// File: q4_0_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 Q4_0 matrix product on half-precision WMMA over the file's row-major 18-byte blocks: the Q4_K program's walk, tile and matrix steps, a block's codes realigned from the dword below them where they sit two bytes past one, and each value d * (q - 8) folded into the matrix operand in half precision, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_0_gemm_f16_t32_gfx1201_v1.s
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
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v134, 1, v2
        v_mul_u32_u24 v132, 16, v134
        v_add_u32 v132, s17, v132
        v_lshrrev_b32 v133, 1, v2
        v_mul_u32_u24 v133, 32, v133
        v_add_u32 v133, s19, v133
        v_mov_b32 v124, 0x64006400
        // the seed and the eight the codes are stored above, removed together: -1032
        v_mov_b32 v125, 0xe408e408
        v_lshlrev_b32 v135, 3, v4
        v_add_u32 v134, 0, v3
        v_add_u32 v134, v132, v134
        v_lshrrev_b32 v146, s25, v134
        v_mul_lo_u32 v126, s18, v146
        v_and_b32 v146, s27, v134
        v_mul_u32_u24 v146, 144, v146
        v_add_u32 v126, v146, v126
        v_add_u32 v127, v135, v126
        v_add_u32 v127, 0, v127
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v136, 4, v1
        v_lshrrev_b32 v137, 4, v133
        v_add_u32 v134, 0, v137
        v_mul_lo_u32 v128, s20, v134
        v_add_u32 v128, v136, v128
        v_add_u32 v130, 0x1000, v128
        v_add_u32 v134, 1, v137
        v_mul_lo_u32 v129, s20, v134
        v_add_u32 v129, v136, v129
        v_add_u32 v131, 0x1000, v129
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
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        // a Q4_0 step's eight scales: block j's d is the low half of the dword at 36 (j / 2)
        // for an even block and the high half of the dword at 36 (j / 2) + 16 for an odd one
        global_load_dword v116, v126, s[6:7] offset:0
        global_load_dword v117, v126, s[6:7] offset:16
        global_load_dword v118, v126, s[6:7] offset:36
        global_load_dword v119, v126, s[6:7] offset:52
        global_load_dword v120, v126, s[6:7] offset:72
        global_load_dword v121, v126, s[6:7] offset:88
        global_load_dword v122, v126, s[6:7] offset:108
        global_load_dword v123, v126, s[6:7] offset:124
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx3 v[8:10], v127, s[6:7] offset:0
        global_load_dwordx2 v[11:12], v127, s[6:7] offset:20
        global_load_dwordx3 v[13:15], v127, s[6:7] offset:36
        global_load_dwordx2 v[16:17], v127, s[6:7] offset:56
        global_load_dwordx3 v[18:20], v127, s[6:7] offset:72
        global_load_dwordx2 v[21:22], v127, s[6:7] offset:92
        global_load_dwordx3 v[23:25], v127, s[6:7] offset:108
        global_load_dwordx2 v[26:27], v127, s[6:7] offset:128
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[36:39], v128, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v128, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v129, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v129, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v128, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v128, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v129, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v129, s[8:9] offset:1536
        global_load_dwordx4 v[68:71], v128, s[8:9] offset:2048
        global_load_dwordx4 v[72:75], v128, s[8:9] offset:2560
        global_load_dwordx4 v[76:79], v129, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v129, s[8:9] offset:2560
        global_load_dwordx4 v[84:87], v128, s[8:9] offset:3072
        global_load_dwordx4 v[88:91], v128, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v129, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v129, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v8, v9, v8, 2
        v_alignbyte_b32 v9, v10, v9, 2
        v_lshrrev_b32 v152, 4, v8
        v_lshrrev_b32 v153, 4, v9
        v_and_or_b32 v28, v8, s22, v124
        v_and_or_b32 v30, v9, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v8
        v_lshrrev_b32 v147, 8, v9
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v116 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v116 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v116 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v116 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v116 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v116 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v116 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v116 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[40:43], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[48:51], v[108:115]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v152, 4, v11
        v_lshrrev_b32 v153, 4, v12
        v_and_or_b32 v28, v11, s22, v124
        v_and_or_b32 v30, v12, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v11
        v_lshrrev_b32 v147, 8, v12
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v117 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[52:55], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[56:59], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[64:67], v[108:115]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v13, v14, v13, 2
        v_alignbyte_b32 v14, v15, v14, 2
        v_lshrrev_b32 v152, 4, v13
        v_lshrrev_b32 v153, 4, v14
        v_and_or_b32 v28, v13, s22, v124
        v_and_or_b32 v30, v14, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v13
        v_lshrrev_b32 v147, 8, v14
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v118 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v118 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v118 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v118 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v118 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v118 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v118 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v118 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[68:71], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[72:75], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[80:83], v[108:115]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v152, 4, v16
        v_lshrrev_b32 v153, 4, v17
        v_and_or_b32 v28, v16, s22, v124
        v_and_or_b32 v30, v17, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v16
        v_lshrrev_b32 v147, 8, v17
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v119 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[84:87], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[88:91], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[96:99], v[108:115]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[36:39], v130, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v130, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v131, s[8:9] offset:0
        global_load_dwordx4 v[48:51], v131, s[8:9] offset:512
        global_load_dwordx4 v[52:55], v130, s[8:9] offset:1024
        global_load_dwordx4 v[56:59], v130, s[8:9] offset:1536
        global_load_dwordx4 v[60:63], v131, s[8:9] offset:1024
        global_load_dwordx4 v[64:67], v131, s[8:9] offset:1536
        global_load_dwordx4 v[68:71], v130, s[8:9] offset:2048
        global_load_dwordx4 v[72:75], v130, s[8:9] offset:2560
        global_load_dwordx4 v[76:79], v131, s[8:9] offset:2048
        global_load_dwordx4 v[80:83], v131, s[8:9] offset:2560
        global_load_dwordx4 v[84:87], v130, s[8:9] offset:3072
        global_load_dwordx4 v[88:91], v130, s[8:9] offset:3584
        global_load_dwordx4 v[92:95], v131, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v131, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v18, v19, v18, 2
        v_alignbyte_b32 v19, v20, v19, 2
        v_lshrrev_b32 v152, 4, v18
        v_lshrrev_b32 v153, 4, v19
        v_and_or_b32 v28, v18, s22, v124
        v_and_or_b32 v30, v19, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v18
        v_lshrrev_b32 v147, 8, v19
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v120 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v120 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v120 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v120 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v120 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v120 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v120 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v120 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[44:47], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[40:43], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[48:51], v[108:115]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v152, 4, v21
        v_lshrrev_b32 v153, 4, v22
        v_and_or_b32 v28, v21, s22, v124
        v_and_or_b32 v30, v22, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v21
        v_lshrrev_b32 v147, 8, v22
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v121 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[52:55], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[60:63], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[56:59], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[64:67], v[108:115]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v23, v24, v23, 2
        v_alignbyte_b32 v24, v25, v24, 2
        v_lshrrev_b32 v152, 4, v23
        v_lshrrev_b32 v153, 4, v24
        v_and_or_b32 v28, v23, s22, v124
        v_and_or_b32 v30, v24, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v23
        v_lshrrev_b32 v147, 8, v24
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v122 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v122 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v122 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v122 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v122 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v122 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v122 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v122 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[68:71], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[76:79], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[72:75], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[80:83], v[108:115]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v152, 4, v26
        v_lshrrev_b32 v153, 4, v27
        v_and_or_b32 v28, v26, s22, v124
        v_and_or_b32 v30, v27, s22, v124
        v_and_or_b32 v32, v152, s22, v124
        v_and_or_b32 v34, v153, s22, v124
        v_lshrrev_b32 v146, 8, v26
        v_lshrrev_b32 v147, 8, v27
        v_lshrrev_b32 v148, 8, v152
        v_lshrrev_b32 v149, 8, v153
        v_and_or_b32 v29, v146, s22, v124
        v_and_or_b32 v31, v147, s22, v124
        v_and_or_b32 v33, v148, s22, v124
        v_and_or_b32 v35, v149, s22, v124
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v125
        v_pk_add_f16 v29, v29, v125
        v_pk_add_f16 v30, v30, v125
        v_pk_add_f16 v31, v31, v125
        v_pk_add_f16 v32, v32, v125
        v_pk_add_f16 v33, v33, v125
        v_pk_add_f16 v34, v34, v125
        v_pk_add_f16 v35, v35, v125
        v_pk_mul_f16 v28, v28, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v123 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[84:87], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[28:31], v[92:95], v[108:115]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[88:91], v[100:107]
        v_wmma_f32_16x16x16_f16 v[108:115], v[32:35], v[96:99], v[108:115]
        v_add_u32 v126, s26, v126
        v_add_u32 v127, s26, v127
        v_add_u32 v128, 8192, v128
        v_add_u32 v130, 8192, v130
        v_add_u32 v129, 8192, v129
        v_add_u32 v131, 8192, v131
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v136, 3, v4
        v_add_u32 v134, v133, v3
        v_mul_lo_u32 v134, s11, v134
        v_add_u32 v135, v132, v136
        v_add_u32 v134, v135, v134
        v_lshlrev_b32 v134, 2, v134
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[36:39], v134, s[4:5]
        global_load_dwordx4 v[40:43], v134, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v100, v36, v100
        v_add_f32 v101, v37, v101
        v_add_f32 v102, v38, v102
        v_add_f32 v103, v39, v103
        v_add_f32 v104, v40, v104
        v_add_f32 v105, v41, v105
        v_add_f32 v106, v42, v106
        v_add_f32 v107, v43, v107
.Lstore_0_0:
        global_store_dwordx4 v134, v[100:103], s[4:5]
        global_store_dwordx4 v134, v[104:107], s[4:5] offset:16
        v_add_u32 v134, v133, v3
        v_add_u32 v134, 16, v134
        v_mul_lo_u32 v134, s11, v134
        v_add_u32 v135, v132, v136
        v_add_u32 v134, v135, v134
        v_lshlrev_b32 v134, 2, v134
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[36:39], v134, s[4:5]
        global_load_dwordx4 v[40:43], v134, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v108, v36, v108
        v_add_f32 v109, v37, v109
        v_add_f32 v110, v38, v110
        v_add_f32 v111, v39, v111
        v_add_f32 v112, v40, v112
        v_add_f32 v113, v41, v113
        v_add_f32 v114, v42, v114
        v_add_f32 v115, v43, v115
.Lstore_0_1:
        global_store_dwordx4 v134, v[108:111], s[4:5]
        global_store_dwordx4 v134, v[112:115], s[4:5] offset:16
        // **the same rows into the mirror**, the tile's tokens below the mirror's (the pass's real rows), as
        // f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s48, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s48
        v_add_u32 v134, v133, v3
        v_cmp_gt_u32 vcc_lo, s33, v134
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v134, s11, v134
        v_add_u32 v135, v132, v136
        v_add_u32 v134, v135, v134
        v_lshlrev_b32 v134, 2, v134
        global_store_dwordx4 v134, v[100:103], s[34:35]
        global_store_dwordx4 v134, v[104:107], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v134, v133, v3
        v_add_u32 v134, 16, v134
        v_cmp_gt_u32 vcc_lo, s33, v134
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v134, s11, v134
        v_add_u32 v135, v132, v136
        v_add_u32 v134, v135, v134
        v_lshlrev_b32 v134, 2, v134
        global_store_dwordx4 v134, v[108:111], s[34:35]
        global_store_dwordx4 v134, v[112:115], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s48
        v_add_u32 v134, v133, v3
        v_cmp_gt_u32 vcc_lo, s33, v134
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v134, s11, v134
        v_add_u32 v135, v132, v136
        v_add_u32 v134, v135, v134
        v_lshlrev_b32 v134, 2, v134
        v_bfe_u32 v36, v100, 16, 1
        v_add3_u32 v36, v100, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v100, v100
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v101, 16, 1
        v_add3_u32 v37, v101, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v101, v101
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v100, v37, v36, 0x7060302
        v_bfe_u32 v36, v102, 16, 1
        v_add3_u32 v36, v102, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v102, v102
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v103, 16, 1
        v_add3_u32 v37, v103, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v103, v103
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v101, v37, v36, 0x7060302
        v_bfe_u32 v36, v104, 16, 1
        v_add3_u32 v36, v104, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v104, v104
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v105, 16, 1
        v_add3_u32 v37, v105, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v105, v105
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v102, v37, v36, 0x7060302
        v_bfe_u32 v36, v106, 16, 1
        v_add3_u32 v36, v106, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v106, v106
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v107, 16, 1
        v_add3_u32 v37, v107, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v107, v107
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v103, v37, v36, 0x7060302
        v_lshrrev_b32 v134, 1, v134
        global_store_dwordx4 v134, v[100:103], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v134, v133, v3
        v_add_u32 v134, 16, v134
        v_cmp_gt_u32 vcc_lo, s33, v134
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v134, s11, v134
        v_add_u32 v135, v132, v136
        v_add_u32 v134, v135, v134
        v_lshlrev_b32 v134, 2, v134
        v_bfe_u32 v36, v108, 16, 1
        v_add3_u32 v36, v108, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v108, v108
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v109, 16, 1
        v_add3_u32 v37, v109, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v109, v109
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v108, v37, v36, 0x7060302
        v_bfe_u32 v36, v110, 16, 1
        v_add3_u32 v36, v110, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v110, v110
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v111, 16, 1
        v_add3_u32 v37, v111, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v111, v111
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v109, v37, v36, 0x7060302
        v_bfe_u32 v36, v112, 16, 1
        v_add3_u32 v36, v112, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v112, v112
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v113, 16, 1
        v_add3_u32 v37, v113, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v113, v113
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v110, v37, v36, 0x7060302
        v_bfe_u32 v36, v114, 16, 1
        v_add3_u32 v36, v114, v36, 0x7fff
        v_cmp_u_f32 vcc_lo, v114, v114
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v36, v36, 0x7fc00000, vcc_lo
        v_bfe_u32 v37, v115, 16, 1
        v_add3_u32 v37, v115, v37, 0x7fff
        v_cmp_u_f32 vcc_lo, v115, v115
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v37, v37, 0x7fc00000, vcc_lo
        v_perm_b32 v111, v37, v36, 0x7060302
        v_lshrrev_b32 v134, 1, v134
        global_store_dwordx4 v134, v[108:111], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s48
        s_wait_loadcnt 0x0
        s_endpgm
