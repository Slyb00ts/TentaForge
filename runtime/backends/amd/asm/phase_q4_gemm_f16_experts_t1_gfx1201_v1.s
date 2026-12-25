// =============================================================================
// File: phase_q4_gemm_f16_experts_t1_gfx1201_v1.s
// Description: Project-owned gfx1201 body of `q4_gemm_f16_experts_t1_gfx1201_v1.s` called by the persistent program (`phases_gfx1201_v1.s`): its workgroup id read from s92, its end a return through s[102:103], its denormal mode its launched form's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj phase_q4_gemm_f16_experts_t1_gfx1201_v1.s
// =============================================================================

        .text
        // the launched form's denormal mode (its compute_pgm_rsrc1)
        s_denorm_mode 0xc
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[2:3], s[0:1], 0x20
        s_load_dword s42, s[0:1], 0x78
        // s53: add the product to what the output already holds (the residual it feeds)
        s_load_dword s53, s[0:1], 0x30
        s_load_dwordx2 s[28:29], s[0:1], 0x80
        s_load_dword s45, s[0:1], 0x88
        // s[30:31]: the up plane (the fused gate and up); s49, s50: a tile's half row bytes in, out
        s_load_dwordx2 s[30:31], s[0:1], 0x90
        s_load_dword s49, s[0:1], 0x98
        s_load_dword s50, s[0:1], 0x9c
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s34, s92
        s_wait_alu 0xfffe
        s_lshr_b32 s35, s34, s2
        s_and_b32 s36, s34, s3
        s_wait_alu 0xfffe
        s_mul_i32 s37, s36, 32
        s_lshl_b32 s39, s35, 4
        // the tile's expert, read from the pass's tile table
        s_lshl_b32 s46, s35, 2
        s_wait_alu 0xfffe
        s_add_u32 s28, s28, s46
        s_addc_u32 s29, s29, 0
        s_load_dword s46, s[28:29], 0x0
        s_wait_kmcnt 0x0
        // a tile no rows were sorted into answers nothing
        s_cmp_lg_u32 s46, -1
        s_cbranch_scc1 .Lexpert
        s_wait_alu 0xfffe
        s_setpc_b64 s[102:103]
.Lexpert:
        // the expert's plane: base + expert * plane bytes
        s_mul_i32 s47, s46, s45
        s_mul_hi_u32 s48, s46, s45
        s_wait_alu 0xfffe
        s_add_u32 s6, s6, s47
        s_addc_u32 s7, s7, s48
        // the tile's own half row in and out: base + tile * bytes
        s_mul_i32 s51, s35, s49
        s_mul_hi_u32 s52, s35, s49
        s_wait_alu 0xfffe
        s_add_u32 s8, s8, s51
        s_addc_u32 s9, s9, s52
        s_mul_i32 s51, s35, s50
        s_mul_hi_u32 s52, s35, s50
        s_wait_alu 0xfffe
        s_add_u32 s4, s4, s51
        s_addc_u32 s5, s5, s52
        // How many rows of a group hold their steps together is the caller's layout, not
        // this program's: a shift of zero is row-major and anything else is a group stride
        // with an offset inside it. Both callers of this program store differently.
        s_mul_i32 s38, s10, 144
        s_wait_alu 0xfffe
        s_lshl_b32 s38, s38, s42
        s_lshl_b32 s43, 144, s42
        s_lshl_b32 s44, 1, s42
        s_wait_alu 0xfffe
        s_add_i32 s44, s44, -1
        s_mul_i32 s40, s10, 8192
        s_mov_b32 s41, 0x000f000f
        v_and_b32 v128, 1, v2
        v_mul_u32_u24 v126, 16, v128
        v_add_u32 v126, s37, v126
        v_lshrrev_b32 v127, 1, v2
        v_mul_u32_u24 v127, 16, v127
        v_add_u32 v127, s39, v127
        v_mov_b32 v120, 0x64006400
        v_mov_b32 v121, 0xe400e400
        v_lshlrev_b32 v129, 3, v4
        v_add_u32 v128, 0, v3
        v_add_u32 v128, v126, v128
        v_lshrrev_b32 v140, s42, v128
        v_mul_lo_u32 v122, s38, v140
        s_wait_alu 0xfffe
        v_and_b32 v140, s44, v128
        v_mul_u32_u24 v140, 144, v140
        v_add_u32 v122, v140, v122
        v_add_u32 v123, v129, v122
        v_add_u32 v123, 16, v123
        // One token, held once: the lane term is which half of the contraction step this
        // lane carries, and every column of the tile reads it.
        v_lshlrev_b32 v124, 4, v4
        v_add_u32 v125, 256, v124
        v_mov_b32 v96, 0
        v_mov_b32 v97, 0
        v_mov_b32 v98, 0
        v_mov_b32 v99, 0
        v_mov_b32 v100, 0
        v_mov_b32 v101, 0
        v_mov_b32 v102, 0
        v_mov_b32 v103, 0
        s_mov_b32 s75, 0
        // the first step's scales and weights; the weight pointers then name the next step
        global_load_dwordx4 v[168:171], v122, s[6:7]
        global_load_dwordx2 v[8:9], v123, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v123, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v123, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v123, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v123, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v123, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v123, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v123, s[6:7] offset:112
        v_add_u32 v122, s43, v122
        v_add_u32 v123, s43, v123
.Lsuperblock:
        // a step over register set 0: its activations, then the next step's weights
        global_load_dwordx4 v[32:35], v124, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v124, s[8:9] offset:32
        global_load_dwordx4 v[40:43], v124, s[8:9] offset:64
        global_load_dwordx4 v[44:47], v124, s[8:9] offset:96
        global_load_dwordx4 v[48:51], v124, s[8:9] offset:128
        global_load_dwordx4 v[52:55], v124, s[8:9] offset:160
        global_load_dwordx4 v[56:59], v124, s[8:9] offset:192
        global_load_dwordx4 v[60:63], v124, s[8:9] offset:224
        global_load_dwordx4 v[64:67], v125, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v125, s[8:9] offset:32
        global_load_dwordx4 v[72:75], v125, s[8:9] offset:64
        global_load_dwordx4 v[76:79], v125, s[8:9] offset:96
        global_load_dwordx4 v[80:83], v125, s[8:9] offset:128
        global_load_dwordx4 v[84:87], v125, s[8:9] offset:160
        global_load_dwordx4 v[88:91], v125, s[8:9] offset:192
        global_load_dwordx4 v[92:95], v125, s[8:9] offset:224
        s_add_u32 s75, s75, 1
        s_cmp_lt_u32 s75, s10
        s_cbranch_scc1 .Lahead_0
        s_wait_loadcnt 0x0
        s_branch .Lheld_0
.Lahead_0:
        global_load_dwordx4 v[172:175], v122, s[6:7]
        global_load_dwordx2 v[152:153], v123, s[6:7] offset:0
        global_load_dwordx2 v[154:155], v123, s[6:7] offset:16
        global_load_dwordx2 v[156:157], v123, s[6:7] offset:32
        global_load_dwordx2 v[158:159], v123, s[6:7] offset:48
        global_load_dwordx2 v[160:161], v123, s[6:7] offset:64
        global_load_dwordx2 v[162:163], v123, s[6:7] offset:80
        global_load_dwordx2 v[164:165], v123, s[6:7] offset:96
        global_load_dwordx2 v[166:167], v123, s[6:7] offset:112
        v_add_u32 v122, s43, v122
        v_add_u32 v123, s43, v123
        // everything but the next step's loads has landed
        s_wait_loadcnt 0x9
.Lheld_0:
        v_cvt_f32_f16 v140, v168
        v_lshrrev_b32 v141, 16, v168
        v_cvt_f32_f16 v141, v141
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v141, 0x80000000, v141
        v_bfe_u32 v104, v169, 0, 6
        v_bfe_u32 v112, v170, 0, 6
        v_bfe_u32 v105, v169, 8, 6
        v_bfe_u32 v113, v170, 8, 6
        v_bfe_u32 v106, v169, 16, 6
        v_bfe_u32 v114, v170, 16, 6
        v_bfe_u32 v107, v169, 24, 6
        v_bfe_u32 v115, v170, 24, 6
        v_bfe_u32 v108, v171, 0, 4
        v_bfe_u32 v144, v169, 6, 2
        v_lshl_or_b32 v108, v144, 4, v108
        v_bfe_u32 v116, v171, 4, 4
        v_bfe_u32 v144, v170, 6, 2
        v_lshl_or_b32 v116, v144, 4, v116
        v_bfe_u32 v109, v171, 8, 4
        v_bfe_u32 v145, v169, 14, 2
        v_lshl_or_b32 v109, v145, 4, v109
        v_bfe_u32 v117, v171, 12, 4
        v_bfe_u32 v145, v170, 14, 2
        v_lshl_or_b32 v117, v145, 4, v117
        v_bfe_u32 v110, v171, 16, 4
        v_bfe_u32 v146, v169, 22, 2
        v_lshl_or_b32 v110, v146, 4, v110
        v_bfe_u32 v118, v171, 20, 4
        v_bfe_u32 v146, v170, 22, 2
        v_lshl_or_b32 v118, v146, 4, v118
        v_bfe_u32 v111, v171, 24, 4
        v_bfe_u32 v147, v169, 30, 2
        v_lshl_or_b32 v111, v147, 4, v111
        v_bfe_u32 v119, v171, 28, 4
        v_bfe_u32 v147, v170, 30, 2
        v_lshl_or_b32 v119, v147, 4, v119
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
        v_mul_f32 v104, v140, v104
        v_mul_f32 v112, v141, v112
        v_mul_f32 v105, v140, v105
        v_mul_f32 v113, v141, v113
        v_mul_f32 v106, v140, v106
        v_mul_f32 v114, v141, v114
        v_mul_f32 v107, v140, v107
        v_mul_f32 v115, v141, v115
        v_mul_f32 v108, v140, v108
        v_mul_f32 v116, v141, v116
        v_mul_f32 v109, v140, v109
        v_mul_f32 v117, v141, v117
        v_mul_f32 v110, v140, v110
        v_mul_f32 v118, v141, v118
        v_mul_f32 v111, v140, v111
        v_mul_f32 v119, v141, v119
        // four sub-block pairs
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v8, s41, v120
        v_and_or_b32 v26, v9, s41, v120
        v_and_or_b32 v28, v10, s41, v120
        v_and_or_b32 v30, v11, s41, v120
        v_lshrrev_b32 v140, 8, v8
        v_lshrrev_b32 v141, 8, v9
        v_lshrrev_b32 v142, 8, v10
        v_lshrrev_b32 v143, 8, v11
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v104
        v_cvt_f16_f32 v128, v112
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v8
        v_lshrrev_b32 v145, 4, v9
        v_lshrrev_b32 v146, 4, v10
        v_lshrrev_b32 v147, 4, v11
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v105
        v_cvt_f16_f32 v128, v113
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[44:47], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v12, s41, v120
        v_and_or_b32 v26, v13, s41, v120
        v_and_or_b32 v28, v14, s41, v120
        v_and_or_b32 v30, v15, s41, v120
        v_lshrrev_b32 v140, 8, v12
        v_lshrrev_b32 v141, 8, v13
        v_lshrrev_b32 v142, 8, v14
        v_lshrrev_b32 v143, 8, v15
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v106
        v_cvt_f16_f32 v128, v114
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v12
        v_lshrrev_b32 v145, 4, v13
        v_lshrrev_b32 v146, 4, v14
        v_lshrrev_b32 v147, 4, v15
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v107
        v_cvt_f16_f32 v128, v115
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[56:59], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[60:63], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v16, s41, v120
        v_and_or_b32 v26, v17, s41, v120
        v_and_or_b32 v28, v18, s41, v120
        v_and_or_b32 v30, v19, s41, v120
        v_lshrrev_b32 v140, 8, v16
        v_lshrrev_b32 v141, 8, v17
        v_lshrrev_b32 v142, 8, v18
        v_lshrrev_b32 v143, 8, v19
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v108
        v_cvt_f16_f32 v128, v116
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v16
        v_lshrrev_b32 v145, 4, v17
        v_lshrrev_b32 v146, 4, v18
        v_lshrrev_b32 v147, 4, v19
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v109
        v_cvt_f16_f32 v128, v117
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[72:75], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[76:79], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v20, s41, v120
        v_and_or_b32 v26, v21, s41, v120
        v_and_or_b32 v28, v22, s41, v120
        v_and_or_b32 v30, v23, s41, v120
        v_lshrrev_b32 v140, 8, v20
        v_lshrrev_b32 v141, 8, v21
        v_lshrrev_b32 v142, 8, v22
        v_lshrrev_b32 v143, 8, v23
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v110
        v_cvt_f16_f32 v128, v118
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[84:87], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v20
        v_lshrrev_b32 v145, 4, v21
        v_lshrrev_b32 v146, 4, v22
        v_lshrrev_b32 v147, 4, v23
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v111
        v_cvt_f16_f32 v128, v119
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[88:91], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[92:95], v[96:103]
        v_add_u32 v124, 512, v124
        v_add_u32 v125, 512, v125
        s_cmp_lt_u32 s75, s10
        s_cbranch_scc0 .Lwalked
        // a step over register set 1: its activations, then the next step's weights
        global_load_dwordx4 v[32:35], v124, s[8:9] offset:0
        global_load_dwordx4 v[36:39], v124, s[8:9] offset:32
        global_load_dwordx4 v[40:43], v124, s[8:9] offset:64
        global_load_dwordx4 v[44:47], v124, s[8:9] offset:96
        global_load_dwordx4 v[48:51], v124, s[8:9] offset:128
        global_load_dwordx4 v[52:55], v124, s[8:9] offset:160
        global_load_dwordx4 v[56:59], v124, s[8:9] offset:192
        global_load_dwordx4 v[60:63], v124, s[8:9] offset:224
        global_load_dwordx4 v[64:67], v125, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v125, s[8:9] offset:32
        global_load_dwordx4 v[72:75], v125, s[8:9] offset:64
        global_load_dwordx4 v[76:79], v125, s[8:9] offset:96
        global_load_dwordx4 v[80:83], v125, s[8:9] offset:128
        global_load_dwordx4 v[84:87], v125, s[8:9] offset:160
        global_load_dwordx4 v[88:91], v125, s[8:9] offset:192
        global_load_dwordx4 v[92:95], v125, s[8:9] offset:224
        s_add_u32 s75, s75, 1
        s_cmp_lt_u32 s75, s10
        s_cbranch_scc1 .Lahead_1
        s_wait_loadcnt 0x0
        s_branch .Lheld_1
.Lahead_1:
        global_load_dwordx4 v[168:171], v122, s[6:7]
        global_load_dwordx2 v[8:9], v123, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v123, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v123, s[6:7] offset:32
        global_load_dwordx2 v[14:15], v123, s[6:7] offset:48
        global_load_dwordx2 v[16:17], v123, s[6:7] offset:64
        global_load_dwordx2 v[18:19], v123, s[6:7] offset:80
        global_load_dwordx2 v[20:21], v123, s[6:7] offset:96
        global_load_dwordx2 v[22:23], v123, s[6:7] offset:112
        v_add_u32 v122, s43, v122
        v_add_u32 v123, s43, v123
        // everything but the next step's loads has landed
        s_wait_loadcnt 0x9
.Lheld_1:
        v_cvt_f32_f16 v140, v172
        v_lshrrev_b32 v141, 16, v172
        v_cvt_f32_f16 v141, v141
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v141, 0x80000000, v141
        v_bfe_u32 v104, v173, 0, 6
        v_bfe_u32 v112, v174, 0, 6
        v_bfe_u32 v105, v173, 8, 6
        v_bfe_u32 v113, v174, 8, 6
        v_bfe_u32 v106, v173, 16, 6
        v_bfe_u32 v114, v174, 16, 6
        v_bfe_u32 v107, v173, 24, 6
        v_bfe_u32 v115, v174, 24, 6
        v_bfe_u32 v108, v175, 0, 4
        v_bfe_u32 v144, v173, 6, 2
        v_lshl_or_b32 v108, v144, 4, v108
        v_bfe_u32 v116, v175, 4, 4
        v_bfe_u32 v144, v174, 6, 2
        v_lshl_or_b32 v116, v144, 4, v116
        v_bfe_u32 v109, v175, 8, 4
        v_bfe_u32 v145, v173, 14, 2
        v_lshl_or_b32 v109, v145, 4, v109
        v_bfe_u32 v117, v175, 12, 4
        v_bfe_u32 v145, v174, 14, 2
        v_lshl_or_b32 v117, v145, 4, v117
        v_bfe_u32 v110, v175, 16, 4
        v_bfe_u32 v146, v173, 22, 2
        v_lshl_or_b32 v110, v146, 4, v110
        v_bfe_u32 v118, v175, 20, 4
        v_bfe_u32 v146, v174, 22, 2
        v_lshl_or_b32 v118, v146, 4, v118
        v_bfe_u32 v111, v175, 24, 4
        v_bfe_u32 v147, v173, 30, 2
        v_lshl_or_b32 v111, v147, 4, v111
        v_bfe_u32 v119, v175, 28, 4
        v_bfe_u32 v147, v174, 30, 2
        v_lshl_or_b32 v119, v147, 4, v119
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
        v_mul_f32 v104, v140, v104
        v_mul_f32 v112, v141, v112
        v_mul_f32 v105, v140, v105
        v_mul_f32 v113, v141, v113
        v_mul_f32 v106, v140, v106
        v_mul_f32 v114, v141, v114
        v_mul_f32 v107, v140, v107
        v_mul_f32 v115, v141, v115
        v_mul_f32 v108, v140, v108
        v_mul_f32 v116, v141, v116
        v_mul_f32 v109, v140, v109
        v_mul_f32 v117, v141, v117
        v_mul_f32 v110, v140, v110
        v_mul_f32 v118, v141, v118
        v_mul_f32 v111, v140, v111
        v_mul_f32 v119, v141, v119
        // four sub-block pairs
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v152, s41, v120
        v_and_or_b32 v26, v153, s41, v120
        v_and_or_b32 v28, v154, s41, v120
        v_and_or_b32 v30, v155, s41, v120
        v_lshrrev_b32 v140, 8, v152
        v_lshrrev_b32 v141, 8, v153
        v_lshrrev_b32 v142, 8, v154
        v_lshrrev_b32 v143, 8, v155
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v104
        v_cvt_f16_f32 v128, v112
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[32:35], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[36:39], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v152
        v_lshrrev_b32 v145, 4, v153
        v_lshrrev_b32 v146, 4, v154
        v_lshrrev_b32 v147, 4, v155
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v105
        v_cvt_f16_f32 v128, v113
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[40:43], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[44:47], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v156, s41, v120
        v_and_or_b32 v26, v157, s41, v120
        v_and_or_b32 v28, v158, s41, v120
        v_and_or_b32 v30, v159, s41, v120
        v_lshrrev_b32 v140, 8, v156
        v_lshrrev_b32 v141, 8, v157
        v_lshrrev_b32 v142, 8, v158
        v_lshrrev_b32 v143, 8, v159
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v106
        v_cvt_f16_f32 v128, v114
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[48:51], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[52:55], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v156
        v_lshrrev_b32 v145, 4, v157
        v_lshrrev_b32 v146, 4, v158
        v_lshrrev_b32 v147, 4, v159
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v107
        v_cvt_f16_f32 v128, v115
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[56:59], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[60:63], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v160, s41, v120
        v_and_or_b32 v26, v161, s41, v120
        v_and_or_b32 v28, v162, s41, v120
        v_and_or_b32 v30, v163, s41, v120
        v_lshrrev_b32 v140, 8, v160
        v_lshrrev_b32 v141, 8, v161
        v_lshrrev_b32 v142, 8, v162
        v_lshrrev_b32 v143, 8, v163
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v108
        v_cvt_f16_f32 v128, v116
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[64:67], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[68:71], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v160
        v_lshrrev_b32 v145, 4, v161
        v_lshrrev_b32 v146, 4, v162
        v_lshrrev_b32 v147, 4, v163
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v109
        v_cvt_f16_f32 v128, v117
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[72:75], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[76:79], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v24, v164, s41, v120
        v_and_or_b32 v26, v165, s41, v120
        v_and_or_b32 v28, v166, s41, v120
        v_and_or_b32 v30, v167, s41, v120
        v_lshrrev_b32 v140, 8, v164
        v_lshrrev_b32 v141, 8, v165
        v_lshrrev_b32 v142, 8, v166
        v_lshrrev_b32 v143, 8, v167
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v110
        v_cvt_f16_f32 v128, v118
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[80:83], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[84:87], v[96:103]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v144, 4, v164
        v_lshrrev_b32 v145, 4, v165
        v_lshrrev_b32 v146, 4, v166
        v_lshrrev_b32 v147, 4, v167
        v_and_or_b32 v24, v144, s41, v120
        v_and_or_b32 v26, v145, s41, v120
        v_and_or_b32 v28, v146, s41, v120
        v_and_or_b32 v30, v147, s41, v120
        v_lshrrev_b32 v140, 8, v144
        v_lshrrev_b32 v141, 8, v145
        v_lshrrev_b32 v142, 8, v146
        v_lshrrev_b32 v143, 8, v147
        v_and_or_b32 v25, v140, s41, v120
        v_and_or_b32 v27, v141, s41, v120
        v_and_or_b32 v29, v142, s41, v120
        v_and_or_b32 v31, v143, s41, v120
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v129, v111
        v_cvt_f16_f32 v128, v119
        v_pk_add_f16 v24, v24, v121
        v_pk_add_f16 v25, v25, v121
        v_pk_add_f16 v26, v26, v121
        v_pk_add_f16 v27, v27, v121
        v_pk_add_f16 v28, v28, v121
        v_pk_add_f16 v29, v29, v121
        v_pk_add_f16 v30, v30, v121
        v_pk_add_f16 v31, v31, v121
        v_pk_fma_f16 v24, v24, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v25, v25, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v26, v26, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v27, v27, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v28, v28, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v29, v29, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v30, v30, v129, v128 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v31, v31, v129, v128 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[96:103], v[24:27], v[88:91], v[96:103]
        v_wmma_f32_16x16x16_f16 v[96:103], v[28:31], v[92:95], v[96:103]
        v_add_u32 v124, 512, v124
        v_add_u32 v125, 512, v125
        s_cmp_lt_u32 s75, s10
        s_cbranch_scc1 .Lsuperblock
.Lwalked:
        // the result, token major
        // Every column of the tile answered the same token, so only the first is written
        // and the buffer downstream holds one token rather than sixteen copies of it.
        v_cmp_eq_u32 vcc_lo, 0, v3
        s_and_b32 exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32 v130, 3, v4
        v_add_u32 v128, v127, v3
        v_mul_lo_u32 v128, s11, v128
        v_add_u32 v129, v126, v130
        v_add_u32 v128, v129, v128
        v_lshlrev_b32 v128, 2, v128
        s_cmp_eq_u32 s53, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[32:35], v128, s[4:5]
        global_load_dwordx4 v[36:39], v128, s[4:5] offset:16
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
        global_store_dwordx4 v128, v[96:99], s[4:5]
        global_store_dwordx4 v128, v[100:103], s[4:5] offset:16
        // the combine of the row's experts, by the last wave to store this row group
        s_load_dwordx8 s[76:83], s[0:1], 0x38
        s_load_dwordx4 s[84:87], s[0:1], 0x58
        s_load_dwordx2 s[88:89], s[0:1], 0x0
        // s[32:33] the mirror (zero none), s55 its rows and the BF16 exchange's bit
        s_load_dwordx2 s[32:33], s[0:1], 0x70
        s_load_dword s55, s[0:1], 0x6c
        s_wait_kmcnt 0x0
        s_cmp_eq_u64 s[76:77], 0
        s_cbranch_scc1 .Lcombined
        // the tile's row r = tile / tiles a row: its route (64 bytes a row), places (32), rows out and in (4 n)
        s_ff1_i32_b32 s74, s87
        s_lshr_b32 s54, s35, s74
        s_wait_alu 0xfffe
        s_mov_b32 s56, s54
        s_lshl_b32 s74, s54, 6
        s_add_u32 s80, s80, s74
        s_addc_u32 s81, s81, 0
        s_lshl_b32 s74, s54, 5
        s_add_u32 s82, s82, s74
        s_addc_u32 s83, s83, 0
        s_mul_i32 s74, s54, s86
        s_lshl_b32 s74, s74, 2
        s_add_u32 s76, s76, s74
        s_addc_u32 s77, s77, 0
        s_add_u32 s78, s78, s74
        s_addc_u32 s79, s79, 0
        // its counter: row r's row group, n / 32 groups a row
        s_lshr_b32 s74, s86, 5
        s_mul_i32 s74, s74, s54
        s_add_u32 s74, s74, s36
        // this wave's rows are in the level-two cache before it announces itself
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, 1
        s_lshl_b32 s54, s74, 2
        s_wait_alu 0xfffe
        v_mov_b32 v1, s54
        v_mov_b32 v3, 1
        global_atomic_add_u32 v2, v1, v3, s[84:85] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_readfirstlane_b32 s54, v2
        s_add_u32 s54, s54, 1
        s_mul_i32 s74, s87, 2
        s_wait_alu 0xfffe
        s_cmp_lg_u32 s54, s74
        s_cbranch_scc1 .Lcombined
        // the last: the counter back to zero for the next step, every other wave is past it
        v_mov_b32 v3, 0
        global_store_dword v1, v3, s[84:85] scope:SCOPE_DEV
        s_mov_b32 exec_lo, -1
        // the row's eight weights (past its eight ids) and the eight sorted rows its slots landed on
        s_load_dwordx8 s[12:19], s[80:81], 0x20
        s_load_dwordx8 s[20:27], s[82:83], 0x0
        v_and_b32 v5, 31, v0
        v_add_u32 v5, s37, v5
        s_wait_kmcnt 0x0
        s_mul_i32 s54, s20, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v10, v7, s[88:89] scope:SCOPE_DEV
        s_mul_i32 s54, s21, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v11, v7, s[88:89] scope:SCOPE_DEV
        s_mul_i32 s54, s22, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v12, v7, s[88:89] scope:SCOPE_DEV
        s_mul_i32 s54, s23, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v13, v7, s[88:89] scope:SCOPE_DEV
        s_mul_i32 s54, s24, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v14, v7, s[88:89] scope:SCOPE_DEV
        s_mul_i32 s54, s25, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v15, v7, s[88:89] scope:SCOPE_DEV
        s_mul_i32 s54, s26, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v16, v7, s[88:89] scope:SCOPE_DEV
        s_mul_i32 s54, s27, s86
        s_wait_alu 0xfffe
        v_add_u32 v7, s54, v5
        v_lshlrev_b32 v7, 2, v7
        global_load_dword v17, v7, s[88:89] scope:SCOPE_DEV
        v_lshlrev_b32 v6, 2, v5
        global_load_dword v4, v6, s[78:79] scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        // MoeCombine keeps single-precision denormals; this product flushes them
        s_denorm_mode 0xf
        // from +0, the slots in ascending expert order, each product rounded then added
        v_mov_b32 v2, 0
        v_mul_f32 v10, s12, v10
        v_add_f32 v2, v2, v10
        v_mul_f32 v11, s13, v11
        v_add_f32 v2, v2, v11
        v_mul_f32 v12, s14, v12
        v_add_f32 v2, v2, v12
        v_mul_f32 v13, s15, v13
        v_add_f32 v2, v2, v13
        v_mul_f32 v14, s16, v14
        v_add_f32 v2, v2, v14
        v_mul_f32 v15, s17, v15
        v_add_f32 v2, v2, v15
        v_mul_f32 v16, s18, v16
        v_add_f32 v2, v2, v16
        v_mul_f32 v17, s19, v17
        v_add_f32 v2, v2, v17
        v_add_f32 v4, v4, v2
        global_store_dword v6, v4, s[76:77]
        // **the same row into the mirror** (a pair's peer slot), a row below the mirror's rows (the pass's real
        // rows): its f32 values, or under the BF16 exchange each rounded as PackBf16 rounds it, two bytes a value
        s_cmp_eq_u64 s[32:33], 0
        s_cbranch_scc1 .Lcombined
        s_bitcmp1_b32 s55, 31
        s_cselect_b32 s57, 1, 2
        s_bitset0_b32 s55, 31
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s56, s55
        s_cbranch_scc1 .Lcombined
        // row r's first value at r * n values, s57 bytes a value
        s_mul_i32 s58, s56, s86
        s_wait_alu 0xfffe
        s_lshl_b32 s58, s58, s57
        s_wait_alu 0xfffe
        s_add_u32 s32, s32, s58
        s_addc_u32 s33, s33, 0
        s_cmp_eq_u32 s57, 1
        s_cbranch_scc1 .Lmirrorbf16
        global_store_dword v6, v4, s[32:33]
        s_branch .Lcombined
.Lmirrorbf16:
        v_bfe_u32 v8, v4, 16, 1
        v_add3_u32 v8, v4, v8, 0x7fff
        v_cmp_u_f32 vcc_lo, v4, v4
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v8, v8, 0x7fc00000, vcc_lo
        v_lshrrev_b32 v8, 16, v8
        v_lshrrev_b32 v7, 1, v6
        global_store_short v7, v8, s[32:33]
.Lcombined:
        s_wait_loadcnt 0x0
        s_wait_alu 0xfffc
        s_setpc_b64 s[102:103]
