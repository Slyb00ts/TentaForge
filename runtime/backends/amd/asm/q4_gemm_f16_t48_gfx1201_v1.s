// =============================================================================
// File: q4_gemm_f16_t48_gfx1201_v1.s
// Description: gfx1201 Q4_K matrix product on half-precision WMMA. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand itself, so a single accumulator carries the whole contraction and no rescale epilogue runs inside the loop.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_gemm_f16_t48_gfx1201_v1.s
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
        s_mul_i32 s18, s10, 144
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 144, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        s_mov_b32 s22, 0x000f000f
        v_and_b32 v198, 3, v2
        v_mul_u32_u24 v196, 32, v198
        v_add_u32 v196, s17, v196
        v_lshrrev_b32 v197, 2, v2
        v_mul_u32_u24 v197, 48, v197
        v_add_u32 v197, s19, v197
        v_mov_b32 v184, 0x64006400
        v_mov_b32 v185, 0xe400e400
        v_lshlrev_b32 v199, 3, v4
        v_add_u32 v198, 0, v3
        v_add_u32 v198, v196, v198
        v_lshrrev_b32 v210, s25, v198
        v_mul_lo_u32 v186, s18, v210
        v_and_b32 v210, s27, v198
        v_mul_u32_u24 v210, 144, v210
        v_add_u32 v186, v210, v186
        v_add_u32 v188, v199, v186
        v_add_u32 v188, 16, v188
        v_add_u32 v198, 16, v3
        v_add_u32 v198, v196, v198
        v_lshrrev_b32 v210, s25, v198
        v_mul_lo_u32 v187, s18, v210
        v_and_b32 v210, s27, v198
        v_mul_u32_u24 v210, 144, v210
        v_add_u32 v187, v210, v187
        v_add_u32 v189, v199, v187
        v_add_u32 v189, 16, v189
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v200, 4, v1
        v_lshrrev_b32 v201, 4, v197
        v_add_u32 v198, 0, v201
        v_mul_lo_u32 v190, s20, v198
        v_add_u32 v190, v200, v190
        v_add_u32 v193, 0x1000, v190
        v_add_u32 v198, 1, v201
        v_mul_lo_u32 v191, s20, v198
        v_add_u32 v191, v200, v191
        v_add_u32 v194, 0x1000, v191
        v_add_u32 v198, 2, v201
        v_mul_lo_u32 v192, s20, v198
        v_add_u32 v192, v200, v192
        v_add_u32 v195, 0x1000, v192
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        global_load_dwordx4 v[198:201], v186, s[6:7]
        global_load_dwordx4 v[202:205], v187, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v210, v198
        v_lshrrev_b32 v211, 16, v198
        v_cvt_f32_f16 v211, v211
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v211, 0x80000000, v211
        v_bfe_u32 v152, v199, 0, 6
        v_bfe_u32 v168, v200, 0, 6
        v_bfe_u32 v153, v199, 8, 6
        v_bfe_u32 v169, v200, 8, 6
        v_bfe_u32 v154, v199, 16, 6
        v_bfe_u32 v170, v200, 16, 6
        v_bfe_u32 v155, v199, 24, 6
        v_bfe_u32 v171, v200, 24, 6
        v_bfe_u32 v156, v201, 0, 4
        v_bfe_u32 v214, v199, 6, 2
        v_lshl_or_b32 v156, v214, 4, v156
        v_bfe_u32 v172, v201, 4, 4
        v_bfe_u32 v214, v200, 6, 2
        v_lshl_or_b32 v172, v214, 4, v172
        v_bfe_u32 v157, v201, 8, 4
        v_bfe_u32 v215, v199, 14, 2
        v_lshl_or_b32 v157, v215, 4, v157
        v_bfe_u32 v173, v201, 12, 4
        v_bfe_u32 v215, v200, 14, 2
        v_lshl_or_b32 v173, v215, 4, v173
        v_bfe_u32 v158, v201, 16, 4
        v_bfe_u32 v216, v199, 22, 2
        v_lshl_or_b32 v158, v216, 4, v158
        v_bfe_u32 v174, v201, 20, 4
        v_bfe_u32 v216, v200, 22, 2
        v_lshl_or_b32 v174, v216, 4, v174
        v_bfe_u32 v159, v201, 24, 4
        v_bfe_u32 v217, v199, 30, 2
        v_lshl_or_b32 v159, v217, 4, v159
        v_bfe_u32 v175, v201, 28, 4
        v_bfe_u32 v217, v200, 30, 2
        v_lshl_or_b32 v175, v217, 4, v175
        v_cvt_f32_u32 v152, v152
        v_cvt_f32_u32 v168, v168
        v_cvt_f32_u32 v153, v153
        v_cvt_f32_u32 v169, v169
        v_cvt_f32_u32 v154, v154
        v_cvt_f32_u32 v170, v170
        v_cvt_f32_u32 v155, v155
        v_cvt_f32_u32 v171, v171
        v_cvt_f32_u32 v156, v156
        v_cvt_f32_u32 v172, v172
        v_cvt_f32_u32 v157, v157
        v_cvt_f32_u32 v173, v173
        v_cvt_f32_u32 v158, v158
        v_cvt_f32_u32 v174, v174
        v_cvt_f32_u32 v159, v159
        v_cvt_f32_u32 v175, v175
        v_mul_f32 v152, v210, v152
        v_mul_f32 v168, v211, v168
        v_mul_f32 v153, v210, v153
        v_mul_f32 v169, v211, v169
        v_mul_f32 v154, v210, v154
        v_mul_f32 v170, v211, v170
        v_mul_f32 v155, v210, v155
        v_mul_f32 v171, v211, v171
        v_mul_f32 v156, v210, v156
        v_mul_f32 v172, v211, v172
        v_mul_f32 v157, v210, v157
        v_mul_f32 v173, v211, v173
        v_mul_f32 v158, v210, v158
        v_mul_f32 v174, v211, v174
        v_mul_f32 v159, v210, v159
        v_mul_f32 v175, v211, v175
        v_cvt_f32_f16 v210, v202
        v_lshrrev_b32 v211, 16, v202
        v_cvt_f32_f16 v211, v211
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v211, 0x80000000, v211
        v_bfe_u32 v160, v203, 0, 6
        v_bfe_u32 v176, v204, 0, 6
        v_bfe_u32 v161, v203, 8, 6
        v_bfe_u32 v177, v204, 8, 6
        v_bfe_u32 v162, v203, 16, 6
        v_bfe_u32 v178, v204, 16, 6
        v_bfe_u32 v163, v203, 24, 6
        v_bfe_u32 v179, v204, 24, 6
        v_bfe_u32 v164, v205, 0, 4
        v_bfe_u32 v214, v203, 6, 2
        v_lshl_or_b32 v164, v214, 4, v164
        v_bfe_u32 v180, v205, 4, 4
        v_bfe_u32 v214, v204, 6, 2
        v_lshl_or_b32 v180, v214, 4, v180
        v_bfe_u32 v165, v205, 8, 4
        v_bfe_u32 v215, v203, 14, 2
        v_lshl_or_b32 v165, v215, 4, v165
        v_bfe_u32 v181, v205, 12, 4
        v_bfe_u32 v215, v204, 14, 2
        v_lshl_or_b32 v181, v215, 4, v181
        v_bfe_u32 v166, v205, 16, 4
        v_bfe_u32 v216, v203, 22, 2
        v_lshl_or_b32 v166, v216, 4, v166
        v_bfe_u32 v182, v205, 20, 4
        v_bfe_u32 v216, v204, 22, 2
        v_lshl_or_b32 v182, v216, 4, v182
        v_bfe_u32 v167, v205, 24, 4
        v_bfe_u32 v217, v203, 30, 2
        v_lshl_or_b32 v167, v217, 4, v167
        v_bfe_u32 v183, v205, 28, 4
        v_bfe_u32 v217, v204, 30, 2
        v_lshl_or_b32 v183, v217, 4, v183
        v_cvt_f32_u32 v160, v160
        v_cvt_f32_u32 v176, v176
        v_cvt_f32_u32 v161, v161
        v_cvt_f32_u32 v177, v177
        v_cvt_f32_u32 v162, v162
        v_cvt_f32_u32 v178, v178
        v_cvt_f32_u32 v163, v163
        v_cvt_f32_u32 v179, v179
        v_cvt_f32_u32 v164, v164
        v_cvt_f32_u32 v180, v180
        v_cvt_f32_u32 v165, v165
        v_cvt_f32_u32 v181, v181
        v_cvt_f32_u32 v166, v166
        v_cvt_f32_u32 v182, v182
        v_cvt_f32_u32 v167, v167
        v_cvt_f32_u32 v183, v183
        v_mul_f32 v160, v210, v160
        v_mul_f32 v176, v211, v176
        v_mul_f32 v161, v210, v161
        v_mul_f32 v177, v211, v177
        v_mul_f32 v162, v210, v162
        v_mul_f32 v178, v211, v178
        v_mul_f32 v163, v210, v163
        v_mul_f32 v179, v211, v179
        v_mul_f32 v164, v210, v164
        v_mul_f32 v180, v211, v180
        v_mul_f32 v165, v210, v165
        v_mul_f32 v181, v211, v181
        v_mul_f32 v166, v210, v166
        v_mul_f32 v182, v211, v182
        v_mul_f32 v167, v210, v167
        v_mul_f32 v183, v211, v183
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v188, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v188, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v189, s[6:7] offset:0
        global_load_dwordx2 v[14:15], v189, s[6:7] offset:16
        global_load_dwordx2 v[16:17], v188, s[6:7] offset:32
        global_load_dwordx2 v[18:19], v188, s[6:7] offset:48
        global_load_dwordx2 v[20:21], v189, s[6:7] offset:32
        global_load_dwordx2 v[22:23], v189, s[6:7] offset:48
        global_load_dwordx2 v[24:25], v188, s[6:7] offset:64
        global_load_dwordx2 v[26:27], v188, s[6:7] offset:80
        global_load_dwordx2 v[28:29], v189, s[6:7] offset:64
        global_load_dwordx2 v[30:31], v189, s[6:7] offset:80
        global_load_dwordx2 v[32:33], v188, s[6:7] offset:96
        global_load_dwordx2 v[34:35], v188, s[6:7] offset:112
        global_load_dwordx2 v[36:37], v189, s[6:7] offset:96
        global_load_dwordx2 v[38:39], v189, s[6:7] offset:112
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v190, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v190, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v191, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v191, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v192, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v192, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v190, s[8:9] offset:1024
        global_load_dwordx4 v[84:87], v190, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v191, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v191, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v192, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v192, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v8, s22, v184
        v_and_or_b32 v42, v9, s22, v184
        v_and_or_b32 v44, v10, s22, v184
        v_and_or_b32 v46, v11, s22, v184
        v_lshrrev_b32 v210, 8, v8
        v_lshrrev_b32 v211, 8, v9
        v_lshrrev_b32 v212, 8, v10
        v_lshrrev_b32 v213, 8, v11
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v152
        v_cvt_f16_f32 v198, v168
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v12, s22, v184
        v_and_or_b32 v50, v13, s22, v184
        v_and_or_b32 v52, v14, s22, v184
        v_and_or_b32 v54, v15, s22, v184
        v_lshrrev_b32 v210, 8, v12
        v_lshrrev_b32 v211, 8, v13
        v_lshrrev_b32 v212, 8, v14
        v_lshrrev_b32 v213, 8, v15
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v160
        v_cvt_f16_f32 v198, v176
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[56:59], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[60:63], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[60:63], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[76:79], v[144:151]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v8
        v_lshrrev_b32 v215, 4, v9
        v_lshrrev_b32 v216, 4, v10
        v_lshrrev_b32 v217, 4, v11
        v_and_or_b32 v40, v214, s22, v184
        v_and_or_b32 v42, v215, s22, v184
        v_and_or_b32 v44, v216, s22, v184
        v_and_or_b32 v46, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v153
        v_cvt_f16_f32 v198, v169
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v12
        v_lshrrev_b32 v215, 4, v13
        v_lshrrev_b32 v216, 4, v14
        v_lshrrev_b32 v217, 4, v15
        v_and_or_b32 v48, v214, s22, v184
        v_and_or_b32 v50, v215, s22, v184
        v_and_or_b32 v52, v216, s22, v184
        v_and_or_b32 v54, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v161
        v_cvt_f16_f32 v198, v177
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[100:103], v[144:151]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v190, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v190, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v191, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v191, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v192, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v192, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v190, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v190, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v191, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v191, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v192, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v192, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v16, s22, v184
        v_and_or_b32 v42, v17, s22, v184
        v_and_or_b32 v44, v18, s22, v184
        v_and_or_b32 v46, v19, s22, v184
        v_lshrrev_b32 v210, 8, v16
        v_lshrrev_b32 v211, 8, v17
        v_lshrrev_b32 v212, 8, v18
        v_lshrrev_b32 v213, 8, v19
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v154
        v_cvt_f16_f32 v198, v170
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v20, s22, v184
        v_and_or_b32 v50, v21, s22, v184
        v_and_or_b32 v52, v22, s22, v184
        v_and_or_b32 v54, v23, s22, v184
        v_lshrrev_b32 v210, 8, v20
        v_lshrrev_b32 v211, 8, v21
        v_lshrrev_b32 v212, 8, v22
        v_lshrrev_b32 v213, 8, v23
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v162
        v_cvt_f16_f32 v198, v178
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[56:59], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[60:63], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[60:63], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[76:79], v[144:151]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v16
        v_lshrrev_b32 v215, 4, v17
        v_lshrrev_b32 v216, 4, v18
        v_lshrrev_b32 v217, 4, v19
        v_and_or_b32 v40, v214, s22, v184
        v_and_or_b32 v42, v215, s22, v184
        v_and_or_b32 v44, v216, s22, v184
        v_and_or_b32 v46, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v155
        v_cvt_f16_f32 v198, v171
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v20
        v_lshrrev_b32 v215, 4, v21
        v_lshrrev_b32 v216, 4, v22
        v_lshrrev_b32 v217, 4, v23
        v_and_or_b32 v48, v214, s22, v184
        v_and_or_b32 v50, v215, s22, v184
        v_and_or_b32 v52, v216, s22, v184
        v_and_or_b32 v54, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v163
        v_cvt_f16_f32 v198, v179
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[100:103], v[144:151]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v193, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v193, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v194, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v194, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v195, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v195, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v193, s[8:9] offset:1024
        global_load_dwordx4 v[84:87], v193, s[8:9] offset:1536
        global_load_dwordx4 v[88:91], v194, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v194, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v195, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v195, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v24, s22, v184
        v_and_or_b32 v42, v25, s22, v184
        v_and_or_b32 v44, v26, s22, v184
        v_and_or_b32 v46, v27, s22, v184
        v_lshrrev_b32 v210, 8, v24
        v_lshrrev_b32 v211, 8, v25
        v_lshrrev_b32 v212, 8, v26
        v_lshrrev_b32 v213, 8, v27
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v156
        v_cvt_f16_f32 v198, v172
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v28, s22, v184
        v_and_or_b32 v50, v29, s22, v184
        v_and_or_b32 v52, v30, s22, v184
        v_and_or_b32 v54, v31, s22, v184
        v_lshrrev_b32 v210, 8, v28
        v_lshrrev_b32 v211, 8, v29
        v_lshrrev_b32 v212, 8, v30
        v_lshrrev_b32 v213, 8, v31
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v164
        v_cvt_f16_f32 v198, v180
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[56:59], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[60:63], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[60:63], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[76:79], v[144:151]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v24
        v_lshrrev_b32 v215, 4, v25
        v_lshrrev_b32 v216, 4, v26
        v_lshrrev_b32 v217, 4, v27
        v_and_or_b32 v40, v214, s22, v184
        v_and_or_b32 v42, v215, s22, v184
        v_and_or_b32 v44, v216, s22, v184
        v_and_or_b32 v46, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v157
        v_cvt_f16_f32 v198, v173
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v28
        v_lshrrev_b32 v215, 4, v29
        v_lshrrev_b32 v216, 4, v30
        v_lshrrev_b32 v217, 4, v31
        v_and_or_b32 v48, v214, s22, v184
        v_and_or_b32 v50, v215, s22, v184
        v_and_or_b32 v52, v216, s22, v184
        v_and_or_b32 v54, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v165
        v_cvt_f16_f32 v198, v181
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[100:103], v[144:151]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v193, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v193, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v194, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v194, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v195, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v195, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v193, s[8:9] offset:3072
        global_load_dwordx4 v[84:87], v193, s[8:9] offset:3584
        global_load_dwordx4 v[88:91], v194, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v194, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v195, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v195, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v32, s22, v184
        v_and_or_b32 v42, v33, s22, v184
        v_and_or_b32 v44, v34, s22, v184
        v_and_or_b32 v46, v35, s22, v184
        v_lshrrev_b32 v210, 8, v32
        v_lshrrev_b32 v211, 8, v33
        v_lshrrev_b32 v212, 8, v34
        v_lshrrev_b32 v213, 8, v35
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v158
        v_cvt_f16_f32 v198, v174
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v36, s22, v184
        v_and_or_b32 v50, v37, s22, v184
        v_and_or_b32 v52, v38, s22, v184
        v_and_or_b32 v54, v39, s22, v184
        v_lshrrev_b32 v210, 8, v36
        v_lshrrev_b32 v211, 8, v37
        v_lshrrev_b32 v212, 8, v38
        v_lshrrev_b32 v213, 8, v39
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v166
        v_cvt_f16_f32 v198, v182
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[56:59], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[64:67], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[72:75], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[56:59], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[64:67], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[72:75], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[60:63], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[68:71], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[76:79], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[60:63], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[68:71], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[76:79], v[144:151]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v32
        v_lshrrev_b32 v215, 4, v33
        v_lshrrev_b32 v216, 4, v34
        v_lshrrev_b32 v217, 4, v35
        v_and_or_b32 v40, v214, s22, v184
        v_and_or_b32 v42, v215, s22, v184
        v_and_or_b32 v44, v216, s22, v184
        v_and_or_b32 v46, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v41, v210, s22, v184
        v_and_or_b32 v43, v211, s22, v184
        v_and_or_b32 v45, v212, s22, v184
        v_and_or_b32 v47, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v159
        v_cvt_f16_f32 v198, v175
        v_pk_add_f16 v40, v40, v185
        v_pk_add_f16 v41, v41, v185
        v_pk_add_f16 v42, v42, v185
        v_pk_add_f16 v43, v43, v185
        v_pk_add_f16 v44, v44, v185
        v_pk_add_f16 v45, v45, v185
        v_pk_add_f16 v46, v46, v185
        v_pk_add_f16 v47, v47, v185
        v_pk_fma_f16 v40, v40, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v199, v198 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v214, 4, v36
        v_lshrrev_b32 v215, 4, v37
        v_lshrrev_b32 v216, 4, v38
        v_lshrrev_b32 v217, 4, v39
        v_and_or_b32 v48, v214, s22, v184
        v_and_or_b32 v50, v215, s22, v184
        v_and_or_b32 v52, v216, s22, v184
        v_and_or_b32 v54, v217, s22, v184
        v_lshrrev_b32 v210, 8, v214
        v_lshrrev_b32 v211, 8, v215
        v_lshrrev_b32 v212, 8, v216
        v_lshrrev_b32 v213, 8, v217
        v_and_or_b32 v49, v210, s22, v184
        v_and_or_b32 v51, v211, s22, v184
        v_and_or_b32 v53, v212, s22, v184
        v_and_or_b32 v55, v213, s22, v184
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v199, v167
        v_cvt_f16_f32 v198, v183
        v_pk_add_f16 v48, v48, v185
        v_pk_add_f16 v49, v49, v185
        v_pk_add_f16 v50, v50, v185
        v_pk_add_f16 v51, v51, v185
        v_pk_add_f16 v52, v52, v185
        v_pk_add_f16 v53, v53, v185
        v_pk_add_f16 v54, v54, v185
        v_pk_add_f16 v55, v55, v185
        v_pk_fma_f16 v48, v48, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v199, v198 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v199, v198 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[104:111], v[40:43], v[80:83], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[40:43], v[88:91], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[96:99], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[48:51], v[80:83], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[48:51], v[88:91], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[48:51], v[96:99], v[144:151]
        v_wmma_f32_16x16x16_f16 v[104:111], v[44:47], v[84:87], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[44:47], v[92:95], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[100:103], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[52:55], v[84:87], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[52:55], v[92:95], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[52:55], v[100:103], v[144:151]
        v_add_u32 v186, s26, v186
        v_add_u32 v188, s26, v188
        v_add_u32 v187, s26, v187
        v_add_u32 v189, s26, v189
        v_add_u32 v190, 8192, v190
        v_add_u32 v193, 8192, v193
        v_add_u32 v191, 8192, v191
        v_add_u32 v194, 8192, v194
        v_add_u32 v192, 8192, v192
        v_add_u32 v195, 8192, v195
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v200, 3, v4
        v_add_u32 v198, v197, v3
        v_mul_lo_u32 v198, s11, v198
        v_add_u32 v199, v196, v200
        v_add_u32 v198, v199, v198
        v_lshlrev_b32 v198, 2, v198
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v198, s[4:5]
        global_load_dwordx4 v[60:63], v198, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v104, v56, v104
        v_add_f32 v105, v57, v105
        v_add_f32 v106, v58, v106
        v_add_f32 v107, v59, v107
        v_add_f32 v108, v60, v108
        v_add_f32 v109, v61, v109
        v_add_f32 v110, v62, v110
        v_add_f32 v111, v63, v111
.Lstore_0_0:
        global_store_dwordx4 v198, v[104:107], s[4:5]
        global_store_dwordx4 v198, v[108:111], s[4:5] offset:16
        v_add_u32 v198, v197, v3
        v_add_u32 v198, 16, v198
        v_mul_lo_u32 v198, s11, v198
        v_add_u32 v199, v196, v200
        v_add_u32 v198, v199, v198
        v_lshlrev_b32 v198, 2, v198
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v198, s[4:5]
        global_load_dwordx4 v[60:63], v198, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v112, v56, v112
        v_add_f32 v113, v57, v113
        v_add_f32 v114, v58, v114
        v_add_f32 v115, v59, v115
        v_add_f32 v116, v60, v116
        v_add_f32 v117, v61, v117
        v_add_f32 v118, v62, v118
        v_add_f32 v119, v63, v119
.Lstore_0_1:
        global_store_dwordx4 v198, v[112:115], s[4:5]
        global_store_dwordx4 v198, v[116:119], s[4:5] offset:16
        v_add_u32 v198, v197, v3
        v_add_u32 v198, 32, v198
        v_mul_lo_u32 v198, s11, v198
        v_add_u32 v199, v196, v200
        v_add_u32 v198, v199, v198
        v_lshlrev_b32 v198, 2, v198
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v198, s[4:5]
        global_load_dwordx4 v[60:63], v198, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v120, v56, v120
        v_add_f32 v121, v57, v121
        v_add_f32 v122, v58, v122
        v_add_f32 v123, v59, v123
        v_add_f32 v124, v60, v124
        v_add_f32 v125, v61, v125
        v_add_f32 v126, v62, v126
        v_add_f32 v127, v63, v127
.Lstore_0_2:
        global_store_dwordx4 v198, v[120:123], s[4:5]
        global_store_dwordx4 v198, v[124:127], s[4:5] offset:16
        v_add_u32 v198, v197, v3
        v_mul_lo_u32 v198, s11, v198
        v_add_u32 v199, v196, v200
        v_add_u32 v199, 16, v199
        v_add_u32 v198, v199, v198
        v_lshlrev_b32 v198, 2, v198
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v198, s[4:5]
        global_load_dwordx4 v[60:63], v198, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v128, v56, v128
        v_add_f32 v129, v57, v129
        v_add_f32 v130, v58, v130
        v_add_f32 v131, v59, v131
        v_add_f32 v132, v60, v132
        v_add_f32 v133, v61, v133
        v_add_f32 v134, v62, v134
        v_add_f32 v135, v63, v135
.Lstore_1_0:
        global_store_dwordx4 v198, v[128:131], s[4:5]
        global_store_dwordx4 v198, v[132:135], s[4:5] offset:16
        v_add_u32 v198, v197, v3
        v_add_u32 v198, 16, v198
        v_mul_lo_u32 v198, s11, v198
        v_add_u32 v199, v196, v200
        v_add_u32 v199, 16, v199
        v_add_u32 v198, v199, v198
        v_lshlrev_b32 v198, 2, v198
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v198, s[4:5]
        global_load_dwordx4 v[60:63], v198, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v136, v56, v136
        v_add_f32 v137, v57, v137
        v_add_f32 v138, v58, v138
        v_add_f32 v139, v59, v139
        v_add_f32 v140, v60, v140
        v_add_f32 v141, v61, v141
        v_add_f32 v142, v62, v142
        v_add_f32 v143, v63, v143
.Lstore_1_1:
        global_store_dwordx4 v198, v[136:139], s[4:5]
        global_store_dwordx4 v198, v[140:143], s[4:5] offset:16
        v_add_u32 v198, v197, v3
        v_add_u32 v198, 32, v198
        v_mul_lo_u32 v198, s11, v198
        v_add_u32 v199, v196, v200
        v_add_u32 v199, 16, v199
        v_add_u32 v198, v199, v198
        v_lshlrev_b32 v198, 2, v198
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v198, s[4:5]
        global_load_dwordx4 v[60:63], v198, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v144, v56, v144
        v_add_f32 v145, v57, v145
        v_add_f32 v146, v58, v146
        v_add_f32 v147, v59, v147
        v_add_f32 v148, v60, v148
        v_add_f32 v149, v61, v149
        v_add_f32 v150, v62, v150
        v_add_f32 v151, v63, v151
.Lstore_1_2:
        global_store_dwordx4 v198, v[144:147], s[4:5]
        global_store_dwordx4 v198, v[148:151], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_endpgm
