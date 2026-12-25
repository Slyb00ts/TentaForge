// =============================================================================
// File: q4_gemm_f16_gfx1201_v1.s
// Description: gfx1201 Q4_K matrix product on half-precision WMMA. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand itself, so a single accumulator carries the whole contraction and no rescale epilogue runs inside the loop.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_gemm_f16_gfx1201_v1.s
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
        v_and_b32 v232, 3, v2
        v_mul_u32_u24 v230, 32, v232
        v_add_u32 v230, s17, v230
        v_lshrrev_b32 v231, 2, v2
        v_mul_u32_u24 v231, 64, v231
        v_add_u32 v231, s19, v231
        v_mov_b32 v216, 0x64006400
        v_mov_b32 v217, 0xe400e400
        v_lshlrev_b32 v233, 3, v4
        v_add_u32 v232, 0, v3
        v_add_u32 v232, v230, v232
        v_lshrrev_b32 v244, s25, v232
        v_mul_lo_u32 v218, s18, v244
        v_and_b32 v244, s27, v232
        v_mul_u32_u24 v244, 144, v244
        v_add_u32 v218, v244, v218
        v_add_u32 v220, v233, v218
        v_add_u32 v220, 16, v220
        v_add_u32 v232, 16, v3
        v_add_u32 v232, v230, v232
        v_lshrrev_b32 v244, s25, v232
        v_mul_lo_u32 v219, s18, v244
        v_and_b32 v244, s27, v232
        v_mul_u32_u24 v244, 144, v244
        v_add_u32 v219, v244, v219
        v_add_u32 v221, v233, v219
        v_add_u32 v221, 16, v221
        // The activation tile is stored lane-major: the sixteen bytes one lane reads for one
        // matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte
        // tile, so one instruction fetches that whole tile rather than sixteen rows.
        v_lshlrev_b32 v234, 4, v1
        v_lshrrev_b32 v235, 4, v231
        v_add_u32 v232, 0, v235
        v_mul_lo_u32 v222, s20, v232
        v_add_u32 v222, v234, v222
        v_add_u32 v226, 0x1000, v222
        v_add_u32 v232, 1, v235
        v_mul_lo_u32 v223, s20, v232
        v_add_u32 v223, v234, v223
        v_add_u32 v227, 0x1000, v223
        v_add_u32 v232, 2, v235
        v_mul_lo_u32 v224, s20, v232
        v_add_u32 v224, v234, v224
        v_add_u32 v228, 0x1000, v224
        v_add_u32 v232, 3, v235
        v_mul_lo_u32 v225, s20, v232
        v_add_u32 v225, v234, v225
        v_add_u32 v229, 0x1000, v225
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
        s_mov_b32 s21, 0
.Lsuperblock:
        // Both row headers are fetched before either is decoded, and every extracted field
        // lands in the register that will hold it, so the eight scales of a row are eight
        // independent chains rather than one chain through a shared temporary.
        global_load_dwordx4 v[232:235], v218, s[6:7]
        global_load_dwordx4 v[236:239], v219, s[6:7]
        s_wait_loadcnt 0x0
        v_cvt_f32_f16 v244, v232
        v_lshrrev_b32 v245, 16, v232
        v_cvt_f32_f16 v245, v245
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v245, 0x80000000, v245
        v_bfe_u32 v184, v233, 0, 6
        v_bfe_u32 v200, v234, 0, 6
        v_bfe_u32 v185, v233, 8, 6
        v_bfe_u32 v201, v234, 8, 6
        v_bfe_u32 v186, v233, 16, 6
        v_bfe_u32 v202, v234, 16, 6
        v_bfe_u32 v187, v233, 24, 6
        v_bfe_u32 v203, v234, 24, 6
        v_bfe_u32 v188, v235, 0, 4
        v_bfe_u32 v248, v233, 6, 2
        v_lshl_or_b32 v188, v248, 4, v188
        v_bfe_u32 v204, v235, 4, 4
        v_bfe_u32 v248, v234, 6, 2
        v_lshl_or_b32 v204, v248, 4, v204
        v_bfe_u32 v189, v235, 8, 4
        v_bfe_u32 v249, v233, 14, 2
        v_lshl_or_b32 v189, v249, 4, v189
        v_bfe_u32 v205, v235, 12, 4
        v_bfe_u32 v249, v234, 14, 2
        v_lshl_or_b32 v205, v249, 4, v205
        v_bfe_u32 v190, v235, 16, 4
        v_bfe_u32 v250, v233, 22, 2
        v_lshl_or_b32 v190, v250, 4, v190
        v_bfe_u32 v206, v235, 20, 4
        v_bfe_u32 v250, v234, 22, 2
        v_lshl_or_b32 v206, v250, 4, v206
        v_bfe_u32 v191, v235, 24, 4
        v_bfe_u32 v251, v233, 30, 2
        v_lshl_or_b32 v191, v251, 4, v191
        v_bfe_u32 v207, v235, 28, 4
        v_bfe_u32 v251, v234, 30, 2
        v_lshl_or_b32 v207, v251, 4, v207
        v_cvt_f32_u32 v184, v184
        v_cvt_f32_u32 v200, v200
        v_cvt_f32_u32 v185, v185
        v_cvt_f32_u32 v201, v201
        v_cvt_f32_u32 v186, v186
        v_cvt_f32_u32 v202, v202
        v_cvt_f32_u32 v187, v187
        v_cvt_f32_u32 v203, v203
        v_cvt_f32_u32 v188, v188
        v_cvt_f32_u32 v204, v204
        v_cvt_f32_u32 v189, v189
        v_cvt_f32_u32 v205, v205
        v_cvt_f32_u32 v190, v190
        v_cvt_f32_u32 v206, v206
        v_cvt_f32_u32 v191, v191
        v_cvt_f32_u32 v207, v207
        v_mul_f32 v184, v244, v184
        v_mul_f32 v200, v245, v200
        v_mul_f32 v185, v244, v185
        v_mul_f32 v201, v245, v201
        v_mul_f32 v186, v244, v186
        v_mul_f32 v202, v245, v202
        v_mul_f32 v187, v244, v187
        v_mul_f32 v203, v245, v203
        v_mul_f32 v188, v244, v188
        v_mul_f32 v204, v245, v204
        v_mul_f32 v189, v244, v189
        v_mul_f32 v205, v245, v205
        v_mul_f32 v190, v244, v190
        v_mul_f32 v206, v245, v206
        v_mul_f32 v191, v244, v191
        v_mul_f32 v207, v245, v207
        v_cvt_f32_f16 v244, v236
        v_lshrrev_b32 v245, 16, v236
        v_cvt_f32_f16 v245, v245
        // the operand carries the minimum as an additive term, so its sign moves here once
        v_xor_b32 v245, 0x80000000, v245
        v_bfe_u32 v192, v237, 0, 6
        v_bfe_u32 v208, v238, 0, 6
        v_bfe_u32 v193, v237, 8, 6
        v_bfe_u32 v209, v238, 8, 6
        v_bfe_u32 v194, v237, 16, 6
        v_bfe_u32 v210, v238, 16, 6
        v_bfe_u32 v195, v237, 24, 6
        v_bfe_u32 v211, v238, 24, 6
        v_bfe_u32 v196, v239, 0, 4
        v_bfe_u32 v248, v237, 6, 2
        v_lshl_or_b32 v196, v248, 4, v196
        v_bfe_u32 v212, v239, 4, 4
        v_bfe_u32 v248, v238, 6, 2
        v_lshl_or_b32 v212, v248, 4, v212
        v_bfe_u32 v197, v239, 8, 4
        v_bfe_u32 v249, v237, 14, 2
        v_lshl_or_b32 v197, v249, 4, v197
        v_bfe_u32 v213, v239, 12, 4
        v_bfe_u32 v249, v238, 14, 2
        v_lshl_or_b32 v213, v249, 4, v213
        v_bfe_u32 v198, v239, 16, 4
        v_bfe_u32 v250, v237, 22, 2
        v_lshl_or_b32 v198, v250, 4, v198
        v_bfe_u32 v214, v239, 20, 4
        v_bfe_u32 v250, v238, 22, 2
        v_lshl_or_b32 v214, v250, 4, v214
        v_bfe_u32 v199, v239, 24, 4
        v_bfe_u32 v251, v237, 30, 2
        v_lshl_or_b32 v199, v251, 4, v199
        v_bfe_u32 v215, v239, 28, 4
        v_bfe_u32 v251, v238, 30, 2
        v_lshl_or_b32 v215, v251, 4, v215
        v_cvt_f32_u32 v192, v192
        v_cvt_f32_u32 v208, v208
        v_cvt_f32_u32 v193, v193
        v_cvt_f32_u32 v209, v209
        v_cvt_f32_u32 v194, v194
        v_cvt_f32_u32 v210, v210
        v_cvt_f32_u32 v195, v195
        v_cvt_f32_u32 v211, v211
        v_cvt_f32_u32 v196, v196
        v_cvt_f32_u32 v212, v212
        v_cvt_f32_u32 v197, v197
        v_cvt_f32_u32 v213, v213
        v_cvt_f32_u32 v198, v198
        v_cvt_f32_u32 v214, v214
        v_cvt_f32_u32 v199, v199
        v_cvt_f32_u32 v215, v215
        v_mul_f32 v192, v244, v192
        v_mul_f32 v208, v245, v208
        v_mul_f32 v193, v244, v193
        v_mul_f32 v209, v245, v209
        v_mul_f32 v194, v244, v194
        v_mul_f32 v210, v245, v210
        v_mul_f32 v195, v244, v195
        v_mul_f32 v211, v245, v211
        v_mul_f32 v196, v244, v196
        v_mul_f32 v212, v245, v212
        v_mul_f32 v197, v244, v197
        v_mul_f32 v213, v245, v213
        v_mul_f32 v198, v244, v198
        v_mul_f32 v214, v245, v214
        v_mul_f32 v199, v244, v199
        v_mul_f32 v215, v245, v215
        // every sub-block pair's weights, issued before any of them is waited on
        global_load_dwordx2 v[8:9], v220, s[6:7] offset:0
        global_load_dwordx2 v[10:11], v220, s[6:7] offset:16
        global_load_dwordx2 v[12:13], v221, s[6:7] offset:0
        global_load_dwordx2 v[14:15], v221, s[6:7] offset:16
        global_load_dwordx2 v[16:17], v220, s[6:7] offset:32
        global_load_dwordx2 v[18:19], v220, s[6:7] offset:48
        global_load_dwordx2 v[20:21], v221, s[6:7] offset:32
        global_load_dwordx2 v[22:23], v221, s[6:7] offset:48
        global_load_dwordx2 v[24:25], v220, s[6:7] offset:64
        global_load_dwordx2 v[26:27], v220, s[6:7] offset:80
        global_load_dwordx2 v[28:29], v221, s[6:7] offset:64
        global_load_dwordx2 v[30:31], v221, s[6:7] offset:80
        global_load_dwordx2 v[32:33], v220, s[6:7] offset:96
        global_load_dwordx2 v[34:35], v220, s[6:7] offset:112
        global_load_dwordx2 v[36:37], v221, s[6:7] offset:96
        global_load_dwordx2 v[38:39], v221, s[6:7] offset:112
        // four sub-block pairs
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v222, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v222, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v223, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v223, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v224, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v224, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v225, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v225, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v222, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v222, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v223, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v223, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v224, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v224, s[8:9] offset:1536
        global_load_dwordx4 v[112:115], v225, s[8:9] offset:1024
        global_load_dwordx4 v[116:119], v225, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v8, s22, v216
        v_and_or_b32 v42, v9, s22, v216
        v_and_or_b32 v44, v10, s22, v216
        v_and_or_b32 v46, v11, s22, v216
        v_lshrrev_b32 v244, 8, v8
        v_lshrrev_b32 v245, 8, v9
        v_lshrrev_b32 v246, 8, v10
        v_lshrrev_b32 v247, 8, v11
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v184
        v_cvt_f16_f32 v232, v200
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v12, s22, v216
        v_and_or_b32 v50, v13, s22, v216
        v_and_or_b32 v52, v14, s22, v216
        v_and_or_b32 v54, v15, s22, v216
        v_lshrrev_b32 v244, 8, v12
        v_lshrrev_b32 v245, 8, v13
        v_lshrrev_b32 v246, 8, v14
        v_lshrrev_b32 v247, 8, v15
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v192
        v_cvt_f16_f32 v232, v208
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[56:59], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[60:63], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[84:87], v[176:183]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v8
        v_lshrrev_b32 v249, 4, v9
        v_lshrrev_b32 v250, 4, v10
        v_lshrrev_b32 v251, 4, v11
        v_and_or_b32 v40, v248, s22, v216
        v_and_or_b32 v42, v249, s22, v216
        v_and_or_b32 v44, v250, s22, v216
        v_and_or_b32 v46, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v185
        v_cvt_f16_f32 v232, v201
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v12
        v_lshrrev_b32 v249, 4, v13
        v_lshrrev_b32 v250, 4, v14
        v_lshrrev_b32 v251, 4, v15
        v_and_or_b32 v48, v248, s22, v216
        v_and_or_b32 v50, v249, s22, v216
        v_and_or_b32 v52, v250, s22, v216
        v_and_or_b32 v54, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v193
        v_cvt_f16_f32 v232, v209
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[116:119], v[176:183]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v222, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v222, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v223, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v223, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v224, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v224, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v225, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v225, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v222, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v222, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v223, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v223, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v224, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v224, s[8:9] offset:3584
        global_load_dwordx4 v[112:115], v225, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v225, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v16, s22, v216
        v_and_or_b32 v42, v17, s22, v216
        v_and_or_b32 v44, v18, s22, v216
        v_and_or_b32 v46, v19, s22, v216
        v_lshrrev_b32 v244, 8, v16
        v_lshrrev_b32 v245, 8, v17
        v_lshrrev_b32 v246, 8, v18
        v_lshrrev_b32 v247, 8, v19
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v186
        v_cvt_f16_f32 v232, v202
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v20, s22, v216
        v_and_or_b32 v50, v21, s22, v216
        v_and_or_b32 v52, v22, s22, v216
        v_and_or_b32 v54, v23, s22, v216
        v_lshrrev_b32 v244, 8, v20
        v_lshrrev_b32 v245, 8, v21
        v_lshrrev_b32 v246, 8, v22
        v_lshrrev_b32 v247, 8, v23
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v194
        v_cvt_f16_f32 v232, v210
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[56:59], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[60:63], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[84:87], v[176:183]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v16
        v_lshrrev_b32 v249, 4, v17
        v_lshrrev_b32 v250, 4, v18
        v_lshrrev_b32 v251, 4, v19
        v_and_or_b32 v40, v248, s22, v216
        v_and_or_b32 v42, v249, s22, v216
        v_and_or_b32 v44, v250, s22, v216
        v_and_or_b32 v46, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v187
        v_cvt_f16_f32 v232, v203
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v20
        v_lshrrev_b32 v249, 4, v21
        v_lshrrev_b32 v250, 4, v22
        v_lshrrev_b32 v251, 4, v23
        v_and_or_b32 v48, v248, s22, v216
        v_and_or_b32 v50, v249, s22, v216
        v_and_or_b32 v52, v250, s22, v216
        v_and_or_b32 v54, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v195
        v_cvt_f16_f32 v232, v211
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[116:119], v[176:183]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v226, s[8:9] offset:0
        global_load_dwordx4 v[60:63], v226, s[8:9] offset:512
        global_load_dwordx4 v[64:67], v227, s[8:9] offset:0
        global_load_dwordx4 v[68:71], v227, s[8:9] offset:512
        global_load_dwordx4 v[72:75], v228, s[8:9] offset:0
        global_load_dwordx4 v[76:79], v228, s[8:9] offset:512
        global_load_dwordx4 v[80:83], v229, s[8:9] offset:0
        global_load_dwordx4 v[84:87], v229, s[8:9] offset:512
        global_load_dwordx4 v[88:91], v226, s[8:9] offset:1024
        global_load_dwordx4 v[92:95], v226, s[8:9] offset:1536
        global_load_dwordx4 v[96:99], v227, s[8:9] offset:1024
        global_load_dwordx4 v[100:103], v227, s[8:9] offset:1536
        global_load_dwordx4 v[104:107], v228, s[8:9] offset:1024
        global_load_dwordx4 v[108:111], v228, s[8:9] offset:1536
        global_load_dwordx4 v[112:115], v229, s[8:9] offset:1024
        global_load_dwordx4 v[116:119], v229, s[8:9] offset:1536
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v24, s22, v216
        v_and_or_b32 v42, v25, s22, v216
        v_and_or_b32 v44, v26, s22, v216
        v_and_or_b32 v46, v27, s22, v216
        v_lshrrev_b32 v244, 8, v24
        v_lshrrev_b32 v245, 8, v25
        v_lshrrev_b32 v246, 8, v26
        v_lshrrev_b32 v247, 8, v27
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v188
        v_cvt_f16_f32 v232, v204
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v28, s22, v216
        v_and_or_b32 v50, v29, s22, v216
        v_and_or_b32 v52, v30, s22, v216
        v_and_or_b32 v54, v31, s22, v216
        v_lshrrev_b32 v244, 8, v28
        v_lshrrev_b32 v245, 8, v29
        v_lshrrev_b32 v246, 8, v30
        v_lshrrev_b32 v247, 8, v31
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v196
        v_cvt_f16_f32 v232, v212
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[56:59], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[60:63], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[84:87], v[176:183]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v24
        v_lshrrev_b32 v249, 4, v25
        v_lshrrev_b32 v250, 4, v26
        v_lshrrev_b32 v251, 4, v27
        v_and_or_b32 v40, v248, s22, v216
        v_and_or_b32 v42, v249, s22, v216
        v_and_or_b32 v44, v250, s22, v216
        v_and_or_b32 v46, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v189
        v_cvt_f16_f32 v232, v205
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v28
        v_lshrrev_b32 v249, 4, v29
        v_lshrrev_b32 v250, 4, v30
        v_lshrrev_b32 v251, 4, v31
        v_and_or_b32 v48, v248, s22, v216
        v_and_or_b32 v50, v249, s22, v216
        v_and_or_b32 v52, v250, s22, v216
        v_and_or_b32 v54, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v197
        v_cvt_f16_f32 v232, v213
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[116:119], v[176:183]
        // this bank's sub-blocks, and the only wait they will need
        global_load_dwordx4 v[56:59], v226, s[8:9] offset:2048
        global_load_dwordx4 v[60:63], v226, s[8:9] offset:2560
        global_load_dwordx4 v[64:67], v227, s[8:9] offset:2048
        global_load_dwordx4 v[68:71], v227, s[8:9] offset:2560
        global_load_dwordx4 v[72:75], v228, s[8:9] offset:2048
        global_load_dwordx4 v[76:79], v228, s[8:9] offset:2560
        global_load_dwordx4 v[80:83], v229, s[8:9] offset:2048
        global_load_dwordx4 v[84:87], v229, s[8:9] offset:2560
        global_load_dwordx4 v[88:91], v226, s[8:9] offset:3072
        global_load_dwordx4 v[92:95], v226, s[8:9] offset:3584
        global_load_dwordx4 v[96:99], v227, s[8:9] offset:3072
        global_load_dwordx4 v[100:103], v227, s[8:9] offset:3584
        global_load_dwordx4 v[104:107], v228, s[8:9] offset:3072
        global_load_dwordx4 v[108:111], v228, s[8:9] offset:3584
        global_load_dwordx4 v[112:115], v229, s[8:9] offset:3072
        global_load_dwordx4 v[116:119], v229, s[8:9] offset:3584
        s_wait_loadcnt 0x0
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v40, v32, s22, v216
        v_and_or_b32 v42, v33, s22, v216
        v_and_or_b32 v44, v34, s22, v216
        v_and_or_b32 v46, v35, s22, v216
        v_lshrrev_b32 v244, 8, v32
        v_lshrrev_b32 v245, 8, v33
        v_lshrrev_b32 v246, 8, v34
        v_lshrrev_b32 v247, 8, v35
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v190
        v_cvt_f16_f32 v232, v206
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_and_or_b32 v48, v36, s22, v216
        v_and_or_b32 v50, v37, s22, v216
        v_and_or_b32 v52, v38, s22, v216
        v_and_or_b32 v54, v39, s22, v216
        v_lshrrev_b32 v244, 8, v36
        v_lshrrev_b32 v245, 8, v37
        v_lshrrev_b32 v246, 8, v38
        v_lshrrev_b32 v247, 8, v39
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v198
        v_cvt_f16_f32 v232, v214
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[56:59], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[64:67], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[72:75], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[80:83], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[56:59], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[64:67], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[72:75], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[80:83], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[60:63], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[68:71], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[76:79], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[84:87], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[60:63], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[68:71], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[76:79], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[84:87], v[176:183]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v32
        v_lshrrev_b32 v249, 4, v33
        v_lshrrev_b32 v250, 4, v34
        v_lshrrev_b32 v251, 4, v35
        v_and_or_b32 v40, v248, s22, v216
        v_and_or_b32 v42, v249, s22, v216
        v_and_or_b32 v44, v250, s22, v216
        v_and_or_b32 v46, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v41, v244, s22, v216
        v_and_or_b32 v43, v245, s22, v216
        v_and_or_b32 v45, v246, s22, v216
        v_and_or_b32 v47, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v191
        v_cvt_f16_f32 v232, v207
        v_pk_add_f16 v40, v40, v217
        v_pk_add_f16 v41, v41, v217
        v_pk_add_f16 v42, v42, v217
        v_pk_add_f16 v43, v43, v217
        v_pk_add_f16 v44, v44, v217
        v_pk_add_f16 v45, v45, v217
        v_pk_add_f16 v46, v46, v217
        v_pk_add_f16 v47, v47, v217
        v_pk_fma_f16 v40, v40, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v41, v41, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v42, v42, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v43, v43, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v44, v44, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v45, v45, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v46, v46, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v47, v47, v233, v232 op_sel_hi:[1,0,0]
        // A nibble placed in the mantissa field of a half-precision number with
        // exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a
        // nibble can hold. A single mask reaches bytes zero and two of a word, so
        // one register of the operand holds contraction values zero and two rather
        // than zero and one; the activation tile is stored in that same order.
        v_lshrrev_b32 v248, 4, v36
        v_lshrrev_b32 v249, 4, v37
        v_lshrrev_b32 v250, 4, v38
        v_lshrrev_b32 v251, 4, v39
        v_and_or_b32 v48, v248, s22, v216
        v_and_or_b32 v50, v249, s22, v216
        v_and_or_b32 v52, v250, s22, v216
        v_and_or_b32 v54, v251, s22, v216
        v_lshrrev_b32 v244, 8, v248
        v_lshrrev_b32 v245, 8, v249
        v_lshrrev_b32 v246, 8, v250
        v_lshrrev_b32 v247, 8, v251
        v_and_or_b32 v49, v244, s22, v216
        v_and_or_b32 v51, v245, s22, v216
        v_and_or_b32 v53, v246, s22, v216
        v_and_or_b32 v55, v247, s22, v216
        // The seed's own value is removed before the scale is applied, not folded
        // into an additive term afterwards. Both `1024 + q` and `q` are exact in
        // half precision, so this subtraction is exact, whereas scaling first and
        // subtracting afterwards cancels away most of a small weight.
        v_cvt_f16_f32 v233, v199
        v_cvt_f16_f32 v232, v215
        v_pk_add_f16 v48, v48, v217
        v_pk_add_f16 v49, v49, v217
        v_pk_add_f16 v50, v50, v217
        v_pk_add_f16 v51, v51, v217
        v_pk_add_f16 v52, v52, v217
        v_pk_add_f16 v53, v53, v217
        v_pk_add_f16 v54, v54, v217
        v_pk_add_f16 v55, v55, v217
        v_pk_fma_f16 v48, v48, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v49, v49, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v50, v50, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v51, v51, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v52, v52, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v53, v53, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v54, v54, v233, v232 op_sel_hi:[1,0,0]
        v_pk_fma_f16 v55, v55, v233, v232 op_sel_hi:[1,0,0]
        v_wmma_f32_16x16x16_f16 v[120:127], v[40:43], v[88:91], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[40:43], v[96:99], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[40:43], v[104:107], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[40:43], v[112:115], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[48:51], v[88:91], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[48:51], v[96:99], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[48:51], v[104:107], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[48:51], v[112:115], v[176:183]
        v_wmma_f32_16x16x16_f16 v[120:127], v[44:47], v[92:95], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[44:47], v[100:103], v[128:135]
        v_wmma_f32_16x16x16_f16 v[136:143], v[44:47], v[108:111], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[44:47], v[116:119], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[52:55], v[92:95], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[52:55], v[100:103], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[52:55], v[108:111], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[52:55], v[116:119], v[176:183]
        v_add_u32 v218, s26, v218
        v_add_u32 v220, s26, v220
        v_add_u32 v219, s26, v219
        v_add_u32 v221, s26, v221
        v_add_u32 v222, 8192, v222
        v_add_u32 v226, 8192, v226
        v_add_u32 v223, 8192, v223
        v_add_u32 v227, 8192, v227
        v_add_u32 v224, 8192, v224
        v_add_u32 v228, 8192, v228
        v_add_u32 v225, 8192, v225
        v_add_u32 v229, 8192, v229
        s_wait_alu 0xfffe
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the result, token major
        v_lshlrev_b32 v234, 3, v4
        v_add_u32 v232, v231, v3
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v120, v56, v120
        v_add_f32 v121, v57, v121
        v_add_f32 v122, v58, v122
        v_add_f32 v123, v59, v123
        v_add_f32 v124, v60, v124
        v_add_f32 v125, v61, v125
        v_add_f32 v126, v62, v126
        v_add_f32 v127, v63, v127
.Lstore_0_0:
        global_store_dwordx4 v232, v[120:123], s[4:5]
        global_store_dwordx4 v232, v[124:127], s[4:5] offset:16
        v_add_u32 v232, v231, v3
        v_add_u32 v232, 16, v232
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v128, v56, v128
        v_add_f32 v129, v57, v129
        v_add_f32 v130, v58, v130
        v_add_f32 v131, v59, v131
        v_add_f32 v132, v60, v132
        v_add_f32 v133, v61, v133
        v_add_f32 v134, v62, v134
        v_add_f32 v135, v63, v135
.Lstore_0_1:
        global_store_dwordx4 v232, v[128:131], s[4:5]
        global_store_dwordx4 v232, v[132:135], s[4:5] offset:16
        v_add_u32 v232, v231, v3
        v_add_u32 v232, 32, v232
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v136, v56, v136
        v_add_f32 v137, v57, v137
        v_add_f32 v138, v58, v138
        v_add_f32 v139, v59, v139
        v_add_f32 v140, v60, v140
        v_add_f32 v141, v61, v141
        v_add_f32 v142, v62, v142
        v_add_f32 v143, v63, v143
.Lstore_0_2:
        global_store_dwordx4 v232, v[136:139], s[4:5]
        global_store_dwordx4 v232, v[140:143], s[4:5] offset:16
        v_add_u32 v232, v231, v3
        v_add_u32 v232, 48, v232
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_3
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v144, v56, v144
        v_add_f32 v145, v57, v145
        v_add_f32 v146, v58, v146
        v_add_f32 v147, v59, v147
        v_add_f32 v148, v60, v148
        v_add_f32 v149, v61, v149
        v_add_f32 v150, v62, v150
        v_add_f32 v151, v63, v151
.Lstore_0_3:
        global_store_dwordx4 v232, v[144:147], s[4:5]
        global_store_dwordx4 v232, v[148:151], s[4:5] offset:16
        v_add_u32 v232, v231, v3
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v233, 16, v233
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v152, v56, v152
        v_add_f32 v153, v57, v153
        v_add_f32 v154, v58, v154
        v_add_f32 v155, v59, v155
        v_add_f32 v156, v60, v156
        v_add_f32 v157, v61, v157
        v_add_f32 v158, v62, v158
        v_add_f32 v159, v63, v159
.Lstore_1_0:
        global_store_dwordx4 v232, v[152:155], s[4:5]
        global_store_dwordx4 v232, v[156:159], s[4:5] offset:16
        v_add_u32 v232, v231, v3
        v_add_u32 v232, 16, v232
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v233, 16, v233
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v160, v56, v160
        v_add_f32 v161, v57, v161
        v_add_f32 v162, v58, v162
        v_add_f32 v163, v59, v163
        v_add_f32 v164, v60, v164
        v_add_f32 v165, v61, v165
        v_add_f32 v166, v62, v166
        v_add_f32 v167, v63, v167
.Lstore_1_1:
        global_store_dwordx4 v232, v[160:163], s[4:5]
        global_store_dwordx4 v232, v[164:167], s[4:5] offset:16
        v_add_u32 v232, v231, v3
        v_add_u32 v232, 32, v232
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v233, 16, v233
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v168, v56, v168
        v_add_f32 v169, v57, v169
        v_add_f32 v170, v58, v170
        v_add_f32 v171, v59, v171
        v_add_f32 v172, v60, v172
        v_add_f32 v173, v61, v173
        v_add_f32 v174, v62, v174
        v_add_f32 v175, v63, v175
.Lstore_1_2:
        global_store_dwordx4 v232, v[168:171], s[4:5]
        global_store_dwordx4 v232, v[172:175], s[4:5] offset:16
        v_add_u32 v232, v231, v3
        v_add_u32 v232, 48, v232
        v_mul_lo_u32 v232, s11, v232
        v_add_u32 v233, v230, v234
        v_add_u32 v233, 16, v233
        v_add_u32 v232, v233, v232
        v_lshlrev_b32 v232, 2, v232
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_3
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[56:59], v232, s[4:5]
        global_load_dwordx4 v[60:63], v232, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v176, v56, v176
        v_add_f32 v177, v57, v177
        v_add_f32 v178, v58, v178
        v_add_f32 v179, v59, v179
        v_add_f32 v180, v60, v180
        v_add_f32 v181, v61, v181
        v_add_f32 v182, v62, v182
        v_add_f32 v183, v63, v183
.Lstore_1_3:
        global_store_dwordx4 v232, v[176:179], s[4:5]
        global_store_dwordx4 v232, v[180:183], s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_endpgm
