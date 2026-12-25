// =============================================================================
// File: q4_0_gemm_f16_t1c_gfx1201_v1.s
// Description: gfx1201 Q4_0 matrix product on half-precision WMMA over the file's row-major 18-byte blocks: the Q4_K program's walk, tile and matrix steps, a block's codes realigned from the dword below them where they sit two bytes past one, and each value d * (q - 8) folded into the matrix operand in half precision, so a single accumulator carries the whole contraction.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_0_gemm_f16_t1c_gfx1201_v1.s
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
        s_lshl_b32 s19, s15, 4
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
        v_and_b32 v124, 1, v2
        v_mul_u32_u24 v122, 16, v124
        v_add_u32 v122, s17, v122
        v_lshrrev_b32 v123, 1, v2
        v_mul_u32_u24 v123, 16, v123
        v_add_u32 v123, s19, v123
        v_mov_b32 v116, 0x64006400
        // the seed and the eight the codes are stored above, removed together: -1032
        v_mov_b32 v117, 0xe408e408
        v_lshlrev_b32 v125, 3, v4
        v_add_u32 v124, 0, v3
        v_add_u32 v124, v122, v124
        v_lshrrev_b32 v136, s25, v124
        v_mul_lo_u32 v118, s18, v136
        v_and_b32 v136, s27, v124
        v_mul_u32_u24 v136, 144, v136
        v_add_u32 v118, v136, v118
        v_add_u32 v119, v125, v118
        v_add_u32 v119, 0, v119
        // One token, held once: the lane term is which half of the contraction step this
        // lane carries, and every column of the tile reads it.
        // Token zero of a lane-major tile: the half sits a sixteenth of a step on.
        v_lshlrev_b32 v120, 8, v4
        v_add_u32 v121, 4096, v120
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        v_mov_b32 v104, 0
        v_mov_b32 v105, 0
        v_mov_b32 v106, 0
        v_mov_b32 v107, 0
        s_mov_b32 s21, 0
        // the first step's scales and weights; the weight pointers then name the next step
        global_load_dword v108, v118, s[6:7] offset:0
        global_load_dword v109, v118, s[6:7] offset:16
        global_load_dword v110, v118, s[6:7] offset:36
        global_load_dword v111, v118, s[6:7] offset:52
        global_load_dword v112, v118, s[6:7] offset:72
        global_load_dword v113, v118, s[6:7] offset:88
        global_load_dword v114, v118, s[6:7] offset:108
        global_load_dword v115, v118, s[6:7] offset:124
        global_load_dwordx3 v[8:10], v119, s[6:7] offset:0
        global_load_dwordx2 v[11:12], v119, s[6:7] offset:20
        global_load_dwordx3 v[13:15], v119, s[6:7] offset:36
        global_load_dwordx2 v[16:17], v119, s[6:7] offset:56
        global_load_dwordx3 v[18:20], v119, s[6:7] offset:72
        global_load_dwordx2 v[21:22], v119, s[6:7] offset:92
        global_load_dwordx3 v[23:25], v119, s[6:7] offset:108
        global_load_dwordx2 v[26:27], v119, s[6:7] offset:128
        v_add_u32 v118, s26, v118
        v_add_u32 v119, s26, v119
.Lsuperblock:
        // a step over register set 0: its activations, then the next step's weights
        global_load_dwordx4 v[36:39], v120, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v120, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v120, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v120, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v120, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v120, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v120, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v120, s[8:9] offset:3584
        global_load_dwordx4 v[68:71], v121, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v121, s[8:9] offset:512
        global_load_dwordx4 v[76:79], v121, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v121, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v121, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v121, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v121, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v121, s[8:9] offset:3584
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lahead_0
        s_wait_loadcnt 0x0
        s_branch .Lheld_0
.Lahead_0:
        global_load_dword v168, v118, s[6:7] offset:0
        global_load_dword v169, v118, s[6:7] offset:16
        global_load_dword v170, v118, s[6:7] offset:36
        global_load_dword v171, v118, s[6:7] offset:52
        global_load_dword v172, v118, s[6:7] offset:72
        global_load_dword v173, v118, s[6:7] offset:88
        global_load_dword v174, v118, s[6:7] offset:108
        global_load_dword v175, v118, s[6:7] offset:124
        global_load_dwordx3 v[148:150], v119, s[6:7] offset:0
        global_load_dwordx2 v[151:152], v119, s[6:7] offset:20
        global_load_dwordx3 v[153:155], v119, s[6:7] offset:36
        global_load_dwordx2 v[156:157], v119, s[6:7] offset:56
        global_load_dwordx3 v[158:160], v119, s[6:7] offset:72
        global_load_dwordx2 v[161:162], v119, s[6:7] offset:92
        global_load_dwordx3 v[163:165], v119, s[6:7] offset:108
        global_load_dwordx2 v[166:167], v119, s[6:7] offset:128
        v_add_u32 v118, s26, v118
        v_add_u32 v119, s26, v119
        // everything but the next step's loads has landed
        s_wait_loadcnt 0x10
.Lheld_0:
        // four sub-block pairs
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v8, v9, v8, 2
        v_alignbyte_b32 v9, v10, v9, 2
        v_lshrrev_b32 v142, 4, v8
        v_lshrrev_b32 v143, 4, v9
        v_and_or_b32 v28, v8, s22, v116
        v_and_or_b32 v30, v9, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v8
        v_lshrrev_b32 v137, 8, v9
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v108 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v108 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v108 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v108 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v108 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v108 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v108 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v108 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[40:43], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v11
        v_lshrrev_b32 v143, 4, v12
        v_and_or_b32 v28, v11, s22, v116
        v_and_or_b32 v30, v12, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v11
        v_lshrrev_b32 v137, 8, v12
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v109 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[48:51], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v13, v14, v13, 2
        v_alignbyte_b32 v14, v15, v14, 2
        v_lshrrev_b32 v142, 4, v13
        v_lshrrev_b32 v143, 4, v14
        v_and_or_b32 v28, v13, s22, v116
        v_and_or_b32 v30, v14, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v13
        v_lshrrev_b32 v137, 8, v14
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v110 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v110 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v110 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v110 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v110 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v110 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v110 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v110 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[52:55], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[56:59], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v16
        v_lshrrev_b32 v143, 4, v17
        v_and_or_b32 v28, v16, s22, v116
        v_and_or_b32 v30, v17, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v16
        v_lshrrev_b32 v137, 8, v17
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v111 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[64:67], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v18, v19, v18, 2
        v_alignbyte_b32 v19, v20, v19, 2
        v_lshrrev_b32 v142, 4, v18
        v_lshrrev_b32 v143, 4, v19
        v_and_or_b32 v28, v18, s22, v116
        v_and_or_b32 v30, v19, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v18
        v_lshrrev_b32 v137, 8, v19
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v112 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v112 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v112 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v112 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v112 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v112 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v112 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v112 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[68:71], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[72:75], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v21
        v_lshrrev_b32 v143, 4, v22
        v_and_or_b32 v28, v21, s22, v116
        v_and_or_b32 v30, v22, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v21
        v_lshrrev_b32 v137, 8, v22
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v113 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[76:79], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[80:83], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v23, v24, v23, 2
        v_alignbyte_b32 v24, v25, v24, 2
        v_lshrrev_b32 v142, 4, v23
        v_lshrrev_b32 v143, 4, v24
        v_and_or_b32 v28, v23, s22, v116
        v_and_or_b32 v30, v24, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v23
        v_lshrrev_b32 v137, 8, v24
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v114 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v114 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v114 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v114 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v114 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v114 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v114 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v114 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[84:87], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[88:91], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v26
        v_lshrrev_b32 v143, 4, v27
        v_and_or_b32 v28, v26, s22, v116
        v_and_or_b32 v30, v27, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v26
        v_lshrrev_b32 v137, 8, v27
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v115 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[92:95], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[96:99], v[100:107]
        v_add_u32 v120, 8192, v120
        v_add_u32 v121, 8192, v121
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc0 .Lwalked
        // a step over register set 1: its activations, then the next step's weights
        global_load_dwordx4 v[36:39], v120, s[8:9] offset:0
        global_load_dwordx4 v[40:43], v120, s[8:9] offset:512
        global_load_dwordx4 v[44:47], v120, s[8:9] offset:1024
        global_load_dwordx4 v[48:51], v120, s[8:9] offset:1536
        global_load_dwordx4 v[52:55], v120, s[8:9] offset:2048
        global_load_dwordx4 v[56:59], v120, s[8:9] offset:2560
        global_load_dwordx4 v[60:63], v120, s[8:9] offset:3072
        global_load_dwordx4 v[64:67], v120, s[8:9] offset:3584
        global_load_dwordx4 v[68:71], v121, s[8:9] offset:0
        global_load_dwordx4 v[72:75], v121, s[8:9] offset:512
        global_load_dwordx4 v[76:79], v121, s[8:9] offset:1024
        global_load_dwordx4 v[80:83], v121, s[8:9] offset:1536
        global_load_dwordx4 v[84:87], v121, s[8:9] offset:2048
        global_load_dwordx4 v[88:91], v121, s[8:9] offset:2560
        global_load_dwordx4 v[92:95], v121, s[8:9] offset:3072
        global_load_dwordx4 v[96:99], v121, s[8:9] offset:3584
        s_add_u32 s21, s21, 1
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lahead_1
        s_wait_loadcnt 0x0
        s_branch .Lheld_1
.Lahead_1:
        global_load_dword v108, v118, s[6:7] offset:0
        global_load_dword v109, v118, s[6:7] offset:16
        global_load_dword v110, v118, s[6:7] offset:36
        global_load_dword v111, v118, s[6:7] offset:52
        global_load_dword v112, v118, s[6:7] offset:72
        global_load_dword v113, v118, s[6:7] offset:88
        global_load_dword v114, v118, s[6:7] offset:108
        global_load_dword v115, v118, s[6:7] offset:124
        global_load_dwordx3 v[8:10], v119, s[6:7] offset:0
        global_load_dwordx2 v[11:12], v119, s[6:7] offset:20
        global_load_dwordx3 v[13:15], v119, s[6:7] offset:36
        global_load_dwordx2 v[16:17], v119, s[6:7] offset:56
        global_load_dwordx3 v[18:20], v119, s[6:7] offset:72
        global_load_dwordx2 v[21:22], v119, s[6:7] offset:92
        global_load_dwordx3 v[23:25], v119, s[6:7] offset:108
        global_load_dwordx2 v[26:27], v119, s[6:7] offset:128
        v_add_u32 v118, s26, v118
        v_add_u32 v119, s26, v119
        // everything but the next step's loads has landed
        s_wait_loadcnt 0x10
.Lheld_1:
        // four sub-block pairs
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v148, v149, v148, 2
        v_alignbyte_b32 v149, v150, v149, 2
        v_lshrrev_b32 v142, 4, v148
        v_lshrrev_b32 v143, 4, v149
        v_and_or_b32 v28, v148, s22, v116
        v_and_or_b32 v30, v149, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v148
        v_lshrrev_b32 v137, 8, v149
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v168 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v168 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[36:39], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[40:43], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v151
        v_lshrrev_b32 v143, 4, v152
        v_and_or_b32 v28, v151, s22, v116
        v_and_or_b32 v30, v152, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v151
        v_lshrrev_b32 v137, 8, v152
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v169 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[44:47], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[48:51], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v153, v154, v153, 2
        v_alignbyte_b32 v154, v155, v154, 2
        v_lshrrev_b32 v142, 4, v153
        v_lshrrev_b32 v143, 4, v154
        v_and_or_b32 v28, v153, s22, v116
        v_and_or_b32 v30, v154, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v153
        v_lshrrev_b32 v137, 8, v154
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v170 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v170 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[52:55], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[56:59], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v156
        v_lshrrev_b32 v143, 4, v157
        v_and_or_b32 v28, v156, s22, v116
        v_and_or_b32 v30, v157, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v156
        v_lshrrev_b32 v137, 8, v157
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v171 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[60:63], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[64:67], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v158, v159, v158, 2
        v_alignbyte_b32 v159, v160, v159, 2
        v_lshrrev_b32 v142, 4, v158
        v_lshrrev_b32 v143, 4, v159
        v_and_or_b32 v28, v158, s22, v116
        v_and_or_b32 v30, v159, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v158
        v_lshrrev_b32 v137, 8, v159
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v172 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v172 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[68:71], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[72:75], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v161
        v_lshrrev_b32 v143, 4, v162
        v_and_or_b32 v28, v161, s22, v116
        v_and_or_b32 v30, v162, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v161
        v_lshrrev_b32 v137, 8, v162
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v173 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[76:79], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[80:83], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_alignbyte_b32 v163, v164, v163, 2
        v_alignbyte_b32 v164, v165, v164, 2
        v_lshrrev_b32 v142, 4, v163
        v_lshrrev_b32 v143, 4, v164
        v_and_or_b32 v28, v163, s22, v116
        v_and_or_b32 v30, v164, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v163
        v_lshrrev_b32 v137, 8, v164
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v29, v29, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v30, v30, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v31, v31, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v32, v32, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v33, v33, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v34, v34, v174 op_sel_hi:[1,0]
        v_pk_mul_f16 v35, v35, v174 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[84:87], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[88:91], v[100:107]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v142, 4, v166
        v_lshrrev_b32 v143, 4, v167
        v_and_or_b32 v28, v166, s22, v116
        v_and_or_b32 v30, v167, s22, v116
        v_and_or_b32 v32, v142, s22, v116
        v_and_or_b32 v34, v143, s22, v116
        v_lshrrev_b32 v136, 8, v166
        v_lshrrev_b32 v137, 8, v167
        v_lshrrev_b32 v138, 8, v142
        v_lshrrev_b32 v139, 8, v143
        v_and_or_b32 v29, v136, s22, v116
        v_and_or_b32 v31, v137, s22, v116
        v_and_or_b32 v33, v138, s22, v116
        v_and_or_b32 v35, v139, s22, v116
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_pk_add_f16 v28, v28, v117
        v_pk_add_f16 v29, v29, v117
        v_pk_add_f16 v30, v30, v117
        v_pk_add_f16 v31, v31, v117
        v_pk_add_f16 v32, v32, v117
        v_pk_add_f16 v33, v33, v117
        v_pk_add_f16 v34, v34, v117
        v_pk_add_f16 v35, v35, v117
        v_pk_mul_f16 v28, v28, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v29, v29, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v30, v30, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v31, v31, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v32, v32, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v33, v33, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v34, v34, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v35, v35, v175 op_sel:[0,1] op_sel_hi:[1,1]
        v_wmma_f32_16x16x16_f16 v[100:107], v[28:31], v[92:95], v[100:107]
        v_wmma_f32_16x16x16_f16 v[100:107], v[32:35], v[96:99], v[100:107]
        v_add_u32 v120, 8192, v120
        v_add_u32 v121, 8192, v121
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
.Lwalked:
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written
        // and the buffer downstream holds one token rather than sixteen copies of it.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v126, 3, v4
        v_add_u32 v124, v123, v3
        v_mul_lo_u32 v124, s11, v124
        v_add_u32 v125, v122, v126
        v_add_u32 v124, v125, v124
        v_lshlrev_b32 v124, 2, v124
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[36:39], v124, s[4:5]
        global_load_dwordx4 v[40:43], v124, s[4:5] offset:16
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
        global_store_dwordx4 v124, v[100:103], s[4:5]
        global_store_dwordx4 v124, v[104:107], s[4:5] offset:16
        // **the same rows into the mirror**, the tile's tokens below the mirror's (the pass's real rows), as
        // f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s48, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s48
        v_add_u32 v124, v123, v3
        v_cmp_gt_u32 vcc_lo, s33, v124
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v124, s11, v124
        v_add_u32 v125, v122, v126
        v_add_u32 v124, v125, v124
        v_lshlrev_b32 v124, 2, v124
        global_store_dwordx4 v124, v[100:103], s[34:35]
        global_store_dwordx4 v124, v[104:107], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s48
        v_add_u32 v124, v123, v3
        v_cmp_gt_u32 vcc_lo, s33, v124
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v124, s11, v124
        v_add_u32 v125, v122, v126
        v_add_u32 v124, v125, v124
        v_lshlrev_b32 v124, 2, v124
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
        v_lshrrev_b32 v124, 1, v124
        global_store_dwordx4 v124, v[100:103], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s48
        s_wait_loadcnt 0x0
        s_endpgm
