// =============================================================================
// File: q4_gemm_f16_experts_glu_gfx1201_v1.s
// Description: gfx1201 Q4_K gate and up products of the routed experts at the sixteen-token tile, fused with their activation (a gathered routed block, a prompt's or a decode step's): the tile's walk over its expert's gate plane and then its up plane on the same gathered activations, and `half(silu(gate) * up)` in SiluHalf's operations and order stored in the down product's tile; every row's bits are the two products' and SiluHalf's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_gemm_f16_experts_glu_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s25, s[0:1], 0x78
        // s44: add the product to what the output already holds (the residual it feeds)
        s_load_dword s44, s[0:1], 0x30
        s_load_dwordx2 s[32:33], s[0:1], 0x80
        s_load_dword s34, s[0:1], 0x88
        // s[38:39]: the up plane (the fused gate and up); s40, s41: a tile's half row bytes in, out
        s_load_dwordx2 s[38:39], s[0:1], 0x90
        s_load_dword s40, s[0:1], 0x98
        s_load_dword s41, s[0:1], 0x9c
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_lshr_b32 s15, s14, s12
        s_and_b32 s16, s14, s13
        s_mul_i32 s17, s16, 64
        s_lshl_b32 s19, s15, 4
        // the tile's expert, read from the pass's tile table
        s_lshl_b32 s35, s15, 2
        s_add_u32 s32, s32, s35
        s_addc_u32 s33, s33, 0
        s_load_dword s35, s[32:33], 0x0
        s_wait_kmcnt 0x0
        // a tile no rows were sorted into answers nothing
        s_cmp_lg_u32 s35, -1
        s_cbranch_scc1 .Lexpert
        s_endpgm
.Lexpert:
        // the expert's plane: base + expert * plane bytes
        s_mul_i32 s36, s35, s34
        s_mul_hi_u32 s37, s35, s34
        s_add_u32 s6, s6, s36
        s_addc_u32 s7, s7, s37
        s_mul_i32 s42, s15, s41
        s_mul_hi_u32 s43, s15, s41
        s_add_u32 s4, s4, s42
        s_addc_u32 s5, s5, s43
        // the up plane of the tile's expert: base + expert * plane bytes (s[36:37])
        s_add_u32 s38, s38, s36
        s_addc_u32 s39, s39, s37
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
        v_and_b32 v178, 1, v2
        v_mul_u32_u24 v176, 32, v178
        v_add_u32 v176, s17, v176
        v_lshrrev_b32 v177, 1, v2
        v_mul_u32_u24 v177, 16, v177
        v_add_u32 v177, s19, v177
        v_mov_b32 v168, 0x64006400
        v_mov_b32 v169, 0xe400e400
        v_lshlrev_b32 v179, 3, v4
        v_add_u32 v178, 0, v3
        v_add_u32 v178, v176, v178
        v_lshrrev_b32 v190, s25, v178
        v_mul_lo_u32 v170, s18, v190
        v_and_b32 v190, s27, v178
        v_mul_u32_u24 v190, 144, v190
        v_add_u32 v170, v190, v170
        v_add_u32 v172, v179, v170
        v_add_u32 v172, 16, v172
        v_add_u32 v178, 16, v3
        v_add_u32 v178, v176, v178
        v_lshrrev_b32 v190, s25, v178
        v_mul_lo_u32 v171, s18, v190
        v_and_b32 v190, s27, v178
        v_mul_u32_u24 v190, 144, v190
        v_add_u32 v171, v190, v171
        v_add_u32 v173, v179, v171
        v_add_u32 v173, 16, v173
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v180, 4, v1
        v_lshrrev_b32 v181, 4, v177
        v_add_u32 v178, 0, v181
        v_mul_lo_u32 v174, s20, v178
        v_add_u32 v174, v180, v174
        v_add_u32 v175, 0x1000, v174
        // this lane's dwords in local memory: v0 * 4, 256 bytes a dword
        v_lshlrev_b32 v190, 2, v0
        ds_store_b32 v190, v170 offset:4096
        ds_store_b32 v190, v172 offset:4352
        ds_store_b32 v190, v171 offset:4608
        ds_store_b32 v190, v173 offset:4864
        ds_store_b32 v190, v174 offset:5120
        ds_store_b32 v190, v175 offset:5376
        s_mov_b32 s42, 0
.Lplane:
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        global_load_dwordx4 v[178:181], v170, s[6:7]
        global_load_dwordx4 v[182:185], v171, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v190, v178
        v_lshrrev_b32 v191, 16, v178
        v_cvt_f32_f16 v191, v191
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v191, 0x80000000, v191
        v_bfe_u32 v136, v179, 0, 6
        v_bfe_u32 v152, v180, 0, 6
        v_bfe_u32 v137, v179, 8, 6
        v_bfe_u32 v153, v180, 8, 6
        v_bfe_u32 v138, v179, 16, 6
        v_bfe_u32 v154, v180, 16, 6
        v_bfe_u32 v139, v179, 24, 6
        v_bfe_u32 v155, v180, 24, 6
        v_bfe_u32 v140, v181, 0, 4
        v_bfe_u32 v194, v179, 6, 2
        v_lshl_or_b32 v140, v194, 4, v140
        v_bfe_u32 v156, v181, 4, 4
        v_bfe_u32 v194, v180, 6, 2
        v_lshl_or_b32 v156, v194, 4, v156
        v_bfe_u32 v141, v181, 8, 4
        v_bfe_u32 v195, v179, 14, 2
        v_lshl_or_b32 v141, v195, 4, v141
        v_bfe_u32 v157, v181, 12, 4
        v_bfe_u32 v195, v180, 14, 2
        v_lshl_or_b32 v157, v195, 4, v157
        v_bfe_u32 v142, v181, 16, 4
        v_bfe_u32 v196, v179, 22, 2
        v_lshl_or_b32 v142, v196, 4, v142
        v_bfe_u32 v158, v181, 20, 4
        v_bfe_u32 v196, v180, 22, 2
        v_lshl_or_b32 v158, v196, 4, v158
        v_bfe_u32 v143, v181, 24, 4
        v_bfe_u32 v197, v179, 30, 2
        v_lshl_or_b32 v143, v197, 4, v143
        v_bfe_u32 v159, v181, 28, 4
        v_bfe_u32 v197, v180, 30, 2
        v_lshl_or_b32 v159, v197, 4, v159
        v_cvt_f32_u32 v136, v136
        v_cvt_f32_u32 v152, v152
        v_cvt_f32_u32 v137, v137
        v_cvt_f32_u32 v153, v153
        v_cvt_f32_u32 v138, v138
        v_cvt_f32_u32 v154, v154
        v_cvt_f32_u32 v139, v139
        v_cvt_f32_u32 v155, v155
        v_cvt_f32_u32 v140, v140
        v_cvt_f32_u32 v156, v156
        v_cvt_f32_u32 v141, v141
        v_cvt_f32_u32 v157, v157
        v_cvt_f32_u32 v142, v142
        v_cvt_f32_u32 v158, v158
        v_cvt_f32_u32 v143, v143
        v_cvt_f32_u32 v159, v159
        v_mul_f32 v136, v190, v136
        v_mul_f32 v152, v191, v152
        v_mul_f32 v137, v190, v137
        v_mul_f32 v153, v191, v153
        v_mul_f32 v138, v190, v138
        v_mul_f32 v154, v191, v154
        v_mul_f32 v139, v190, v139
        v_mul_f32 v155, v191, v155
        v_mul_f32 v140, v190, v140
        v_mul_f32 v156, v191, v156
        v_mul_f32 v141, v190, v141
        v_mul_f32 v157, v191, v157
        v_mul_f32 v142, v190, v142
        v_mul_f32 v158, v191, v158
        v_mul_f32 v143, v190, v143
        v_mul_f32 v159, v191, v159
        v_cvt_f32_f16 v190, v182
        v_lshrrev_b32 v191, 16, v182
        v_cvt_f32_f16 v191, v191
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v191, 0x80000000, v191
        v_bfe_u32 v144, v183, 0, 6
        v_bfe_u32 v160, v184, 0, 6
        v_bfe_u32 v145, v183, 8, 6
        v_bfe_u32 v161, v184, 8, 6
        v_bfe_u32 v146, v183, 16, 6
        v_bfe_u32 v162, v184, 16, 6
        v_bfe_u32 v147, v183, 24, 6
        v_bfe_u32 v163, v184, 24, 6
        v_bfe_u32 v148, v185, 0, 4
        v_bfe_u32 v194, v183, 6, 2
        v_lshl_or_b32 v148, v194, 4, v148
        v_bfe_u32 v164, v185, 4, 4
        v_bfe_u32 v194, v184, 6, 2
        v_lshl_or_b32 v164, v194, 4, v164
        v_bfe_u32 v149, v185, 8, 4
        v_bfe_u32 v195, v183, 14, 2
        v_lshl_or_b32 v149, v195, 4, v149
        v_bfe_u32 v165, v185, 12, 4
        v_bfe_u32 v195, v184, 14, 2
        v_lshl_or_b32 v165, v195, 4, v165
        v_bfe_u32 v150, v185, 16, 4
        v_bfe_u32 v196, v183, 22, 2
        v_lshl_or_b32 v150, v196, 4, v150
        v_bfe_u32 v166, v185, 20, 4
        v_bfe_u32 v196, v184, 22, 2
        v_lshl_or_b32 v166, v196, 4, v166
        v_bfe_u32 v151, v185, 24, 4
        v_bfe_u32 v197, v183, 30, 2
        v_lshl_or_b32 v151, v197, 4, v151
        v_bfe_u32 v167, v185, 28, 4
        v_bfe_u32 v197, v184, 30, 2
        v_lshl_or_b32 v167, v197, 4, v167
        v_cvt_f32_u32 v144, v144
        v_cvt_f32_u32 v160, v160
        v_cvt_f32_u32 v145, v145
        v_cvt_f32_u32 v161, v161
        v_cvt_f32_u32 v146, v146
        v_cvt_f32_u32 v162, v162
        v_cvt_f32_u32 v147, v147
        v_cvt_f32_u32 v163, v163
        v_cvt_f32_u32 v148, v148
        v_cvt_f32_u32 v164, v164
        v_cvt_f32_u32 v149, v149
        v_cvt_f32_u32 v165, v165
        v_cvt_f32_u32 v150, v150
        v_cvt_f32_u32 v166, v166
        v_cvt_f32_u32 v151, v151
        v_cvt_f32_u32 v167, v167
        v_mul_f32 v144, v190, v144
        v_mul_f32 v160, v191, v160
        v_mul_f32 v145, v190, v145
        v_mul_f32 v161, v191, v161
        v_mul_f32 v146, v190, v146
        v_mul_f32 v162, v191, v162
        v_mul_f32 v147, v190, v147
        v_mul_f32 v163, v191, v163
        v_mul_f32 v148, v190, v148
        v_mul_f32 v164, v191, v164
        v_mul_f32 v149, v190, v149
        v_mul_f32 v165, v191, v165
        v_mul_f32 v150, v190, v150
        v_mul_f32 v166, v191, v166
        v_mul_f32 v151, v190, v151
        v_mul_f32 v167, v191, v167
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v172, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v172, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v173, s[6:7] offset:0
        global_load_dwordx2 v[14:15], v173, s[6:7] offset:16
        global_load_dwordx2 v[16:17], v172, s[6:7] offset:32
        global_load_dwordx2 v[18:19], v172, s[6:7] offset:48
        global_load_dwordx2 v[20:21], v173, s[6:7] offset:32
        global_load_dwordx2 v[22:23], v173, s[6:7] offset:48
        global_load_dwordx2 v[24:25], v172, s[6:7] offset:64
        global_load_dwordx2 v[26:27], v172, s[6:7] offset:80
        global_load_dwordx2 v[28:29], v173, s[6:7] offset:64
        global_load_dwordx2 v[30:31], v173, s[6:7] offset:80
        global_load_dwordx2 v[32:33], v172, s[6:7] offset:96
        global_load_dwordx2 v[34:35], v172, s[6:7] offset:112
        global_load_dwordx2 v[36:37], v173, s[6:7] offset:96
        global_load_dwordx2 v[38:39], v173, s[6:7] offset:112
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v174, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v174, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v174, s[8:9] offset:1024
        global_load_dwordx4 v[68:71], v174, s[8:9] offset:1536
        global_load_dwordx4 v[72:75], v174, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v174, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v174, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v174, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v175, s[8:9] offset:0
        global_load_dwordx4 v[92:95], v175, s[8:9] offset:512
        global_load_dwordx4 v[96:99], v175, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v175, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v175, s[8:9] offset:2048
        global_load_dwordx4 v[108:111], v175, s[8:9] offset:2560
        global_load_dwordx4 v[112:115], v175, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v175, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v8, s22, v168
        v_and_or_b32 v42, v9, s22, v168
        v_and_or_b32 v44, v10, s22, v168
        v_and_or_b32 v46, v11, s22, v168
        v_lshrrev_b32 v190, 8, v8
        v_lshrrev_b32 v191, 8, v9
        v_lshrrev_b32 v192, 8, v10
        v_lshrrev_b32 v193, 8, v11
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v136
        v_cvt_f16_f32 v178, v152
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v12, s22, v168
        v_and_or_b32 v50, v13, s22, v168
        v_and_or_b32 v52, v14, s22, v168
        v_and_or_b32 v54, v15, s22, v168
        v_lshrrev_b32 v190, 8, v12
        v_lshrrev_b32 v191, 8, v13
        v_lshrrev_b32 v192, 8, v14
        v_lshrrev_b32 v193, 8, v15
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v144
        v_cvt_f16_f32 v178, v160
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[56:59], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[60:63], v[128:135]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v8
        v_lshrrev_b32 v195, 4, v9
        v_lshrrev_b32 v196, 4, v10
        v_lshrrev_b32 v197, 4, v11
        v_and_or_b32 v40, v194, s22, v168
        v_and_or_b32 v42, v195, s22, v168
        v_and_or_b32 v44, v196, s22, v168
        v_and_or_b32 v46, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v137
        v_cvt_f16_f32 v178, v153
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v12
        v_lshrrev_b32 v195, 4, v13
        v_lshrrev_b32 v196, 4, v14
        v_lshrrev_b32 v197, 4, v15
        v_and_or_b32 v48, v194, s22, v168
        v_and_or_b32 v50, v195, s22, v168
        v_and_or_b32 v52, v196, s22, v168
        v_and_or_b32 v54, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v145
        v_cvt_f16_f32 v178, v161
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[64:67], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[68:71], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[68:71], v[128:135]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v16, s22, v168
        v_and_or_b32 v42, v17, s22, v168
        v_and_or_b32 v44, v18, s22, v168
        v_and_or_b32 v46, v19, s22, v168
        v_lshrrev_b32 v190, 8, v16
        v_lshrrev_b32 v191, 8, v17
        v_lshrrev_b32 v192, 8, v18
        v_lshrrev_b32 v193, 8, v19
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v138
        v_cvt_f16_f32 v178, v154
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v20, s22, v168
        v_and_or_b32 v50, v21, s22, v168
        v_and_or_b32 v52, v22, s22, v168
        v_and_or_b32 v54, v23, s22, v168
        v_lshrrev_b32 v190, 8, v20
        v_lshrrev_b32 v191, 8, v21
        v_lshrrev_b32 v192, 8, v22
        v_lshrrev_b32 v193, 8, v23
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v146
        v_cvt_f16_f32 v178, v162
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[72:75], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[76:79], v[128:135]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v16
        v_lshrrev_b32 v195, 4, v17
        v_lshrrev_b32 v196, 4, v18
        v_lshrrev_b32 v197, 4, v19
        v_and_or_b32 v40, v194, s22, v168
        v_and_or_b32 v42, v195, s22, v168
        v_and_or_b32 v44, v196, s22, v168
        v_and_or_b32 v46, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v139
        v_cvt_f16_f32 v178, v155
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v20
        v_lshrrev_b32 v195, 4, v21
        v_lshrrev_b32 v196, 4, v22
        v_lshrrev_b32 v197, 4, v23
        v_and_or_b32 v48, v194, s22, v168
        v_and_or_b32 v50, v195, s22, v168
        v_and_or_b32 v52, v196, s22, v168
        v_and_or_b32 v54, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v147
        v_cvt_f16_f32 v178, v163
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[80:83], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[84:87], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v24, s22, v168
        v_and_or_b32 v42, v25, s22, v168
        v_and_or_b32 v44, v26, s22, v168
        v_and_or_b32 v46, v27, s22, v168
        v_lshrrev_b32 v190, 8, v24
        v_lshrrev_b32 v191, 8, v25
        v_lshrrev_b32 v192, 8, v26
        v_lshrrev_b32 v193, 8, v27
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v140
        v_cvt_f16_f32 v178, v156
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v28, s22, v168
        v_and_or_b32 v50, v29, s22, v168
        v_and_or_b32 v52, v30, s22, v168
        v_and_or_b32 v54, v31, s22, v168
        v_lshrrev_b32 v190, 8, v28
        v_lshrrev_b32 v191, 8, v29
        v_lshrrev_b32 v192, 8, v30
        v_lshrrev_b32 v193, 8, v31
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v148
        v_cvt_f16_f32 v178, v164
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[88:91], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[92:95], v[128:135]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v24
        v_lshrrev_b32 v195, 4, v25
        v_lshrrev_b32 v196, 4, v26
        v_lshrrev_b32 v197, 4, v27
        v_and_or_b32 v40, v194, s22, v168
        v_and_or_b32 v42, v195, s22, v168
        v_and_or_b32 v44, v196, s22, v168
        v_and_or_b32 v46, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v141
        v_cvt_f16_f32 v178, v157
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v28
        v_lshrrev_b32 v195, 4, v29
        v_lshrrev_b32 v196, 4, v30
        v_lshrrev_b32 v197, 4, v31
        v_and_or_b32 v48, v194, s22, v168
        v_and_or_b32 v50, v195, s22, v168
        v_and_or_b32 v52, v196, s22, v168
        v_and_or_b32 v54, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v149
        v_cvt_f16_f32 v178, v165
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[100:103], v[128:135]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v32, s22, v168
        v_and_or_b32 v42, v33, s22, v168
        v_and_or_b32 v44, v34, s22, v168
        v_and_or_b32 v46, v35, s22, v168
        v_lshrrev_b32 v190, 8, v32
        v_lshrrev_b32 v191, 8, v33
        v_lshrrev_b32 v192, 8, v34
        v_lshrrev_b32 v193, 8, v35
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v142
        v_cvt_f16_f32 v178, v158
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v36, s22, v168
        v_and_or_b32 v50, v37, s22, v168
        v_and_or_b32 v52, v38, s22, v168
        v_and_or_b32 v54, v39, s22, v168
        v_lshrrev_b32 v190, 8, v36
        v_lshrrev_b32 v191, 8, v37
        v_lshrrev_b32 v192, 8, v38
        v_lshrrev_b32 v193, 8, v39
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v150
        v_cvt_f16_f32 v178, v166
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[104:107], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[104:107], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[108:111], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[108:111], v[128:135]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v32
        v_lshrrev_b32 v195, 4, v33
        v_lshrrev_b32 v196, 4, v34
        v_lshrrev_b32 v197, 4, v35
        v_and_or_b32 v40, v194, s22, v168
        v_and_or_b32 v42, v195, s22, v168
        v_and_or_b32 v44, v196, s22, v168
        v_and_or_b32 v46, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v41, v190, s22, v168
        v_and_or_b32 v43, v191, s22, v168
        v_and_or_b32 v45, v192, s22, v168
        v_and_or_b32 v47, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v143
        v_cvt_f16_f32 v178, v159
        v_pk_add_f16 v40, v40, v169
        v_pk_add_f16 v41, v41, v169
        v_pk_add_f16 v42, v42, v169
        v_pk_add_f16 v43, v43, v169
        v_pk_add_f16 v44, v44, v169
        v_pk_add_f16 v45, v45, v169
        v_pk_add_f16 v46, v46, v169
        v_pk_add_f16 v47, v47, v169
        v_pk_fma_f16 v40, v40, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v179, v178 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v194, 4, v36
        v_lshrrev_b32 v195, 4, v37
        v_lshrrev_b32 v196, 4, v38
        v_lshrrev_b32 v197, 4, v39
        v_and_or_b32 v48, v194, s22, v168
        v_and_or_b32 v50, v195, s22, v168
        v_and_or_b32 v52, v196, s22, v168
        v_and_or_b32 v54, v197, s22, v168
        v_lshrrev_b32 v190, 8, v194
        v_lshrrev_b32 v191, 8, v195
        v_lshrrev_b32 v192, 8, v196
        v_lshrrev_b32 v193, 8, v197
        v_and_or_b32 v49, v190, s22, v168
        v_and_or_b32 v51, v191, s22, v168
        v_and_or_b32 v53, v192, s22, v168
        v_and_or_b32 v55, v193, s22, v168
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v179, v151
        v_cvt_f16_f32 v178, v167
        v_pk_add_f16 v48, v48, v169
        v_pk_add_f16 v49, v49, v169
        v_pk_add_f16 v50, v50, v169
        v_pk_add_f16 v51, v51, v169
        v_pk_add_f16 v52, v52, v169
        v_pk_add_f16 v53, v53, v169
        v_pk_add_f16 v54, v54, v169
        v_pk_add_f16 v55, v55, v169
        v_pk_fma_f16 v48, v48, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v179, v178 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v179, v178 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[112:115], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[112:115], v[128:135]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[116:119], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[116:119], v[128:135]
        v_add_u32 v170, s26, v170
        v_add_u32 v172, s26, v172
        v_add_u32 v171, s26, v171
        v_add_u32 v173, s26, v173
        v_add_u32 v174, 8192, v174
        v_add_u32 v175, 8192, v175
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // past the gate's walk: its sums into local memory, the pointers back, and the up plane walked
        s_cmp_eq_u32 s42, 0
        s_cbranch_scc0 .Lup_walked
        // the matrix steps' sums settled before another unit reads them
        s_nop 7
        v_lshlrev_b32 v190, 2, v0
        ds_store_b32 v190, v120 offset:0
        ds_store_b32 v190, v121 offset:256
        ds_store_b32 v190, v122 offset:512
        ds_store_b32 v190, v123 offset:768
        ds_store_b32 v190, v124 offset:1024
        ds_store_b32 v190, v125 offset:1280
        ds_store_b32 v190, v126 offset:1536
        ds_store_b32 v190, v127 offset:1792
        ds_store_b32 v190, v128 offset:2048
        ds_store_b32 v190, v129 offset:2304
        ds_store_b32 v190, v130 offset:2560
        ds_store_b32 v190, v131 offset:2816
        ds_store_b32 v190, v132 offset:3072
        ds_store_b32 v190, v133 offset:3328
        ds_store_b32 v190, v134 offset:3584
        ds_store_b32 v190, v135 offset:3840
        ds_load_b32 v170, v190 offset:4096
        ds_load_b32 v172, v190 offset:4352
        ds_load_b32 v171, v190 offset:4608
        ds_load_b32 v173, v190 offset:4864
        ds_load_b32 v174, v190 offset:5120
        ds_load_b32 v175, v190 offset:5376
        // no load of the gate's walk may land in a register the up's walk reads
        s_wait_loadcnt 0x0
        s_wait_dscnt 0x0
        s_mov_b32 s6, s38
        s_mov_b32 s7, s39
        s_mov_b32 s42, 1
        s_branch .Lplane
.Lup_walked:
        // the gate's sums back beside the up's
        v_lshlrev_b32 v190, 2, v0
        ds_load_b32 v56, v190 offset:0
        ds_load_b32 v57, v190 offset:256
        ds_load_b32 v58, v190 offset:512
        ds_load_b32 v59, v190 offset:768
        ds_load_b32 v60, v190 offset:1024
        ds_load_b32 v61, v190 offset:1280
        ds_load_b32 v62, v190 offset:1536
        ds_load_b32 v63, v190 offset:1792
        ds_load_b32 v64, v190 offset:2048
        ds_load_b32 v65, v190 offset:2304
        ds_load_b32 v66, v190 offset:2560
        ds_load_b32 v67, v190 offset:2816
        ds_load_b32 v68, v190 offset:3072
        ds_load_b32 v69, v190 offset:3328
        ds_load_b32 v70, v190 offset:3584
        ds_load_b32 v71, v190 offset:3840
        s_wait_dscnt 0x0
        // every column holds a row of the tile: lane = column + 16 * (which eight), sixteen bytes a lane
        v_lshl_add_u32 v180, v4, 4, v3
        v_lshlrev_b32 v180, 4, v180
        // row tile 0: SiluHalf's operations in its order: g * -log2(e), exp, + 1, rcp, g * u, * rcp
        v_mul_f32 v72, 0xbfb8aa3b, v56
        v_mul_f32 v73, 0xbfb8aa3b, v57
        v_mul_f32 v74, 0xbfb8aa3b, v58
        v_mul_f32 v75, 0xbfb8aa3b, v59
        v_mul_f32 v76, 0xbfb8aa3b, v60
        v_mul_f32 v77, 0xbfb8aa3b, v61
        v_mul_f32 v78, 0xbfb8aa3b, v62
        v_mul_f32 v79, 0xbfb8aa3b, v63
        v_exp_f32 v72, v72
        v_exp_f32 v73, v73
        v_exp_f32 v74, v74
        v_exp_f32 v75, v75
        v_exp_f32 v76, v76
        v_exp_f32 v77, v77
        v_exp_f32 v78, v78
        v_exp_f32 v79, v79
        v_add_f32 v72, 1.0, v72
        v_add_f32 v73, 1.0, v73
        v_add_f32 v74, 1.0, v74
        v_add_f32 v75, 1.0, v75
        v_add_f32 v76, 1.0, v76
        v_add_f32 v77, 1.0, v77
        v_add_f32 v78, 1.0, v78
        v_add_f32 v79, 1.0, v79
        v_rcp_f32 v72, v72
        v_rcp_f32 v73, v73
        v_rcp_f32 v74, v74
        v_rcp_f32 v75, v75
        v_rcp_f32 v76, v76
        v_rcp_f32 v77, v77
        v_rcp_f32 v78, v78
        v_rcp_f32 v79, v79
        v_mul_f32 v56, v56, v120
        v_mul_f32 v57, v57, v121
        v_mul_f32 v58, v58, v122
        v_mul_f32 v59, v59, v123
        v_mul_f32 v60, v60, v124
        v_mul_f32 v61, v61, v125
        v_mul_f32 v62, v62, v126
        v_mul_f32 v63, v63, v127
        v_mul_f32 v56, v56, v72
        v_mul_f32 v57, v57, v73
        v_mul_f32 v58, v58, v74
        v_mul_f32 v59, v59, v75
        v_mul_f32 v60, v60, v76
        v_mul_f32 v61, v61, v77
        v_mul_f32 v62, v62, v78
        v_mul_f32 v63, v63, v79
        // half precision in the single-token products' order: 0, 2, 1, 3, 4, 6, 5, 7
        v_cvt_f16_f32 v80, v56
        v_cvt_f16_f32 v81, v58
        v_cvt_f16_f32 v82, v57
        v_cvt_f16_f32 v83, v59
        v_cvt_f16_f32 v84, v60
        v_cvt_f16_f32 v85, v62
        v_cvt_f16_f32 v86, v61
        v_cvt_f16_f32 v87, v63
        v_pack_b32_f16 v88, v80, v81
        v_pack_b32_f16 v89, v82, v83
        v_pack_b32_f16 v90, v84, v85
        v_pack_b32_f16 v91, v86, v87
        // the tile's group: the row tile's 128-column step (4,096 bytes), its run of sixteen (512), the lane
        v_add_u32 v178, 0, v176
        v_lshrrev_b32 v179, 7, v178
        v_lshlrev_b32 v179, 12, v179
        v_bfe_u32 v178, v178, 4, 3
        v_lshl_add_u32 v178, v178, 9, v179
        v_add_u32 v178, v178, v180
        global_store_dwordx4 v178, v[88:91], s[4:5]
        // row tile 1: SiluHalf's operations in its order: g * -log2(e), exp, + 1, rcp, g * u, * rcp
        v_mul_f32 v72, 0xbfb8aa3b, v64
        v_mul_f32 v73, 0xbfb8aa3b, v65
        v_mul_f32 v74, 0xbfb8aa3b, v66
        v_mul_f32 v75, 0xbfb8aa3b, v67
        v_mul_f32 v76, 0xbfb8aa3b, v68
        v_mul_f32 v77, 0xbfb8aa3b, v69
        v_mul_f32 v78, 0xbfb8aa3b, v70
        v_mul_f32 v79, 0xbfb8aa3b, v71
        v_exp_f32 v72, v72
        v_exp_f32 v73, v73
        v_exp_f32 v74, v74
        v_exp_f32 v75, v75
        v_exp_f32 v76, v76
        v_exp_f32 v77, v77
        v_exp_f32 v78, v78
        v_exp_f32 v79, v79
        v_add_f32 v72, 1.0, v72
        v_add_f32 v73, 1.0, v73
        v_add_f32 v74, 1.0, v74
        v_add_f32 v75, 1.0, v75
        v_add_f32 v76, 1.0, v76
        v_add_f32 v77, 1.0, v77
        v_add_f32 v78, 1.0, v78
        v_add_f32 v79, 1.0, v79
        v_rcp_f32 v72, v72
        v_rcp_f32 v73, v73
        v_rcp_f32 v74, v74
        v_rcp_f32 v75, v75
        v_rcp_f32 v76, v76
        v_rcp_f32 v77, v77
        v_rcp_f32 v78, v78
        v_rcp_f32 v79, v79
        v_mul_f32 v64, v64, v128
        v_mul_f32 v65, v65, v129
        v_mul_f32 v66, v66, v130
        v_mul_f32 v67, v67, v131
        v_mul_f32 v68, v68, v132
        v_mul_f32 v69, v69, v133
        v_mul_f32 v70, v70, v134
        v_mul_f32 v71, v71, v135
        v_mul_f32 v64, v64, v72
        v_mul_f32 v65, v65, v73
        v_mul_f32 v66, v66, v74
        v_mul_f32 v67, v67, v75
        v_mul_f32 v68, v68, v76
        v_mul_f32 v69, v69, v77
        v_mul_f32 v70, v70, v78
        v_mul_f32 v71, v71, v79
        // half precision in the single-token products' order: 0, 2, 1, 3, 4, 6, 5, 7
        v_cvt_f16_f32 v80, v64
        v_cvt_f16_f32 v81, v66
        v_cvt_f16_f32 v82, v65
        v_cvt_f16_f32 v83, v67
        v_cvt_f16_f32 v84, v68
        v_cvt_f16_f32 v85, v70
        v_cvt_f16_f32 v86, v69
        v_cvt_f16_f32 v87, v71
        v_pack_b32_f16 v88, v80, v81
        v_pack_b32_f16 v89, v82, v83
        v_pack_b32_f16 v90, v84, v85
        v_pack_b32_f16 v91, v86, v87
        // the tile's group: the row tile's 128-column step (4,096 bytes), its run of sixteen (512), the lane
        v_add_u32 v178, 16, v176
        v_lshrrev_b32 v179, 7, v178
        v_lshlrev_b32 v179, 12, v179
        v_bfe_u32 v178, v178, 4, 3
        v_lshl_add_u32 v178, v178, 9, v179
        v_add_u32 v178, v178, v180
        global_store_dwordx4 v178, v[88:91], s[4:5]
        s_endpgm
