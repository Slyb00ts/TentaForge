// =============================================================================
// File: q4_0_gemm_f16_t128_gfx1201_v1.s
// Description: gfx1201 Q4_0 matrix product at a 128-token tile, its operands staged through local memory: 128 rows by 128 tokens a workgroup, each wave 32 rows by 64 tokens, every block unpacked and every column's WMMA chain the 64-token tile's.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_0_gemm_f16_t128_gfx1201_v1.s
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
        // s15 the token block, s16 the row block, s17 its first row, s19 its first token
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 128
        s_lshl_b32 s19, s15, 7
        // a row's place: a shift of zero is row-major, anything else a group stride with an offset inside it
        s_mul_i32 s18, s10, 144
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 144, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // s20 a 16-token tile's activation bytes; s28 the slices of 64 values
        s_mul_i32 s20, s10, 8192
        s_lshl_b32 s28, s10, 2
        s_mov_b32 s22, 0x000f000f
        v_mov_b32 v224, 0x64006400
        // the seed and the eight the codes are stored above, removed together: -1032
        v_mov_b32 v225, 0xe408e408
        // the five weight words this thread stages: word d = t + 256 k of the slice's 128 rows of nine (the fifth only below 128)
        v_add_u32 v226, 0, v0
        v_mul_u32_u24 v227, 7282, v226
        v_lshrrev_b32 v227, 16, v227
        v_mul_u32_u24 v228, 9, v227
        v_sub_nc_u32 v228, v226, v228
        v_lshlrev_b32 v228, 2, v228
        v_mul_u32_u24 v208, 36, v227
        v_add_u32 v208, v228, v208
        v_add_u32 v227, s17, v227
        v_lshrrev_b32 v229, s25, v227
        v_mul_lo_u32 v203, s18, v229
        v_and_b32 v227, s27, v227
        v_mul_u32_u24 v227, 144, v227
        v_add_u32 v203, v227, v203
        v_add_u32 v203, v228, v203
        v_add_u32 v226, 256, v0
        v_mul_u32_u24 v227, 7282, v226
        v_lshrrev_b32 v227, 16, v227
        v_mul_u32_u24 v228, 9, v227
        v_sub_nc_u32 v228, v226, v228
        v_lshlrev_b32 v228, 2, v228
        v_mul_u32_u24 v209, 36, v227
        v_add_u32 v209, v228, v209
        v_add_u32 v227, s17, v227
        v_lshrrev_b32 v229, s25, v227
        v_mul_lo_u32 v204, s18, v229
        v_and_b32 v227, s27, v227
        v_mul_u32_u24 v227, 144, v227
        v_add_u32 v204, v227, v204
        v_add_u32 v204, v228, v204
        v_add_u32 v226, 512, v0
        v_mul_u32_u24 v227, 7282, v226
        v_lshrrev_b32 v227, 16, v227
        v_mul_u32_u24 v228, 9, v227
        v_sub_nc_u32 v228, v226, v228
        v_lshlrev_b32 v228, 2, v228
        v_mul_u32_u24 v210, 36, v227
        v_add_u32 v210, v228, v210
        v_add_u32 v227, s17, v227
        v_lshrrev_b32 v229, s25, v227
        v_mul_lo_u32 v205, s18, v229
        v_and_b32 v227, s27, v227
        v_mul_u32_u24 v227, 144, v227
        v_add_u32 v205, v227, v205
        v_add_u32 v205, v228, v205
        v_add_u32 v226, 768, v0
        v_mul_u32_u24 v227, 7282, v226
        v_lshrrev_b32 v227, 16, v227
        v_mul_u32_u24 v228, 9, v227
        v_sub_nc_u32 v228, v226, v228
        v_lshlrev_b32 v228, 2, v228
        v_mul_u32_u24 v211, 36, v227
        v_add_u32 v211, v228, v211
        v_add_u32 v227, s17, v227
        v_lshrrev_b32 v229, s25, v227
        v_mul_lo_u32 v206, s18, v229
        v_and_b32 v227, s27, v227
        v_mul_u32_u24 v227, 144, v227
        v_add_u32 v206, v227, v206
        v_add_u32 v206, v228, v206
        v_add_u32 v226, 1024, v0
        v_mul_u32_u24 v227, 7282, v226
        v_lshrrev_b32 v227, 16, v227
        v_mul_u32_u24 v228, 9, v227
        v_sub_nc_u32 v228, v226, v228
        v_lshlrev_b32 v228, 2, v228
        v_mul_u32_u24 v212, 36, v227
        v_add_u32 v212, v228, v212
        v_add_u32 v227, s17, v227
        v_lshrrev_b32 v229, s25, v227
        v_mul_lo_u32 v207, s18, v229
        v_and_b32 v227, s27, v227
        v_mul_u32_u24 v227, 144, v227
        v_add_u32 v207, v227, v207
        v_add_u32 v207, v228, v207
        // a thread past the 1,152 words loads the first word again and stores it to the spare word
        v_cmp_gt_u32 vcc_lo, 128, v0
        v_cndmask_b32 v207, v203, v207, vcc_lo
        v_mov_b32 v226, 20992
        v_cndmask_b32 v212, v226, v212, vcc_lo
        // the four activation chunks: token tile t/128 + 2i of the block, sixteen bytes (t%128) of its run
        v_and_b32 v226, 127, v0
        v_lshlrev_b32 v226, 4, v226
        v_lshrrev_b32 v227, 7, v0
        s_lshl_b32 s29, s15, 3
        v_add_u32 v228, 0, v227
        v_lshlrev_b32 v217, 11, v228
        v_add_u32 v217, v226, v217
        v_add_u32 v217, 4608, v217
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v213, s20, v228
        v_add_u32 v213, v226, v213
        v_add_u32 v228, 2, v227
        v_lshlrev_b32 v218, 11, v228
        v_add_u32 v218, v226, v218
        v_add_u32 v218, 4608, v218
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v214, s20, v228
        v_add_u32 v214, v226, v214
        v_add_u32 v228, 4, v227
        v_lshlrev_b32 v219, 11, v228
        v_add_u32 v219, v226, v219
        v_add_u32 v219, 4608, v219
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v215, s20, v228
        v_add_u32 v215, v226, v215
        v_add_u32 v228, 6, v227
        v_lshlrev_b32 v220, 11, v228
        v_add_u32 v220, v226, v220
        v_add_u32 v220, 4608, v220
        v_add_u32 v228, s29, v228
        v_mul_lo_u32 v216, s20, v228
        v_add_u32 v216, v226, v216
        // a wave's fragments: row 32 (w % 4) + lane % 16 of the slice, its half's codes eight bytes on; tokens 64 (w / 4)
        v_and_b32 v226, 3, v2
        v_lshlrev_b32 v226, 5, v226
        v_add_u32 v226, v3, v226
        v_mul_u32_u24 v221, 36, v226
        v_lshlrev_b32 v227, 3, v4
        v_add_u32 v222, v227, v221
        v_lshrrev_b32 v226, 2, v2
        v_lshlrev_b32 v223, 13, v226
        v_lshlrev_b32 v227, 4, v1
        v_add_u32 v223, v227, v223
        v_add_u32 v223, 4608, v223
        v_mov_b32 v8, 0
        v_mov_b32 v9, 0
        v_mov_b32 v10, 0
        v_mov_b32 v11, 0
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        v_mov_b32 v20, 0
        v_mov_b32 v21, 0
        v_mov_b32 v22, 0
        v_mov_b32 v23, 0
        v_mov_b32 v24, 0
        v_mov_b32 v25, 0
        v_mov_b32 v26, 0
        v_mov_b32 v27, 0
        v_mov_b32 v28, 0
        v_mov_b32 v29, 0
        v_mov_b32 v30, 0
        v_mov_b32 v31, 0
        v_mov_b32 v32, 0
        v_mov_b32 v33, 0
        v_mov_b32 v34, 0
        v_mov_b32 v35, 0
        v_mov_b32 v36, 0
        v_mov_b32 v37, 0
        v_mov_b32 v38, 0
        v_mov_b32 v39, 0
        v_mov_b32 v40, 0
        v_mov_b32 v41, 0
        v_mov_b32 v42, 0
        v_mov_b32 v43, 0
        v_mov_b32 v44, 0
        v_mov_b32 v45, 0
        v_mov_b32 v46, 0
        v_mov_b32 v47, 0
        v_mov_b32 v48, 0
        v_mov_b32 v49, 0
        v_mov_b32 v50, 0
        v_mov_b32 v51, 0
        v_mov_b32 v52, 0
        v_mov_b32 v53, 0
        v_mov_b32 v54, 0
        v_mov_b32 v55, 0
        v_mov_b32 v56, 0
        v_mov_b32 v57, 0
        v_mov_b32 v58, 0
        v_mov_b32 v59, 0
        v_mov_b32 v60, 0
        v_mov_b32 v61, 0
        v_mov_b32 v62, 0
        v_mov_b32 v63, 0
        v_mov_b32 v64, 0
        v_mov_b32 v65, 0
        v_mov_b32 v66, 0
        v_mov_b32 v67, 0
        v_mov_b32 v68, 0
        v_mov_b32 v69, 0
        v_mov_b32 v70, 0
        v_mov_b32 v71, 0
        // the first slice's words and chunks into registers
        s_mov_b32 s21, 0
        s_wait_alu 0xfffe
        s_lshr_b32 s24, s21, 2
        s_wait_alu 0xfffe
        s_mul_i32 s24, s24, s26
        s_and_b32 s29, s21, 3
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, 36
        s_wait_alu 0xfffe
        s_add_u32 s24, s24, s29
        s_wait_alu 0xfffe
        s_add_u32 s40, s6, s24
        s_addc_u32 s41, s7, 0
        s_lshl_b32 s24, s21, 11
        s_wait_alu 0xfffe
        s_add_u32 s42, s8, s24
        s_addc_u32 s43, s9, 0
        global_load_dword v182, v203, s[40:41]
        global_load_dword v183, v204, s[40:41]
        global_load_dword v184, v205, s[40:41]
        global_load_dword v185, v206, s[40:41]
        global_load_dword v186, v207, s[40:41]
        global_load_dwordx4 v[187:190], v213, s[42:43]
        global_load_dwordx4 v[191:194], v214, s[42:43]
        global_load_dwordx4 v[195:198], v215, s[42:43]
        global_load_dwordx4 v[199:202], v216, s[42:43]
.Lslice:
        // every wave has read the slice before: its words and chunks go into local memory
        s_wait_loadcnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_store_b32 v208, v182
        ds_store_b32 v209, v183
        ds_store_b32 v210, v184
        ds_store_b32 v211, v185
        ds_store_b32 v212, v186
        ds_store_b128 v217, v[187:190]
        ds_store_b128 v218, v[191:194]
        ds_store_b128 v219, v[195:198]
        ds_store_b128 v220, v[199:202]
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the next slice's words and chunks load while this one computes
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s28
        s_cbranch_scc0 .Lstaged
        s_lshr_b32 s24, s21, 2
        s_wait_alu 0xfffe
        s_mul_i32 s24, s24, s26
        s_and_b32 s29, s21, 3
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, 36
        s_wait_alu 0xfffe
        s_add_u32 s24, s24, s29
        s_wait_alu 0xfffe
        s_add_u32 s40, s6, s24
        s_addc_u32 s41, s7, 0
        s_lshl_b32 s24, s21, 11
        s_wait_alu 0xfffe
        s_add_u32 s42, s8, s24
        s_addc_u32 s43, s9, 0
        global_load_dword v182, v203, s[40:41]
        global_load_dword v183, v204, s[40:41]
        global_load_dword v184, v205, s[40:41]
        global_load_dword v185, v206, s[40:41]
        global_load_dword v186, v207, s[40:41]
        global_load_dwordx4 v[187:190], v213, s[42:43]
        global_load_dwordx4 v[191:194], v214, s[42:43]
        global_load_dwordx4 v[195:198], v215, s[42:43]
        global_load_dwordx4 v[199:202], v216, s[42:43]
.Lstaged:
        // each row tile's words: the even block's codes (0, 1, 2 from the half's base, two bytes past a word), the odd block's (5, 6), and the two scales (0, 4 from the row's)
        ds_load_2addr_b32 v[168:169], v222 offset0:0 offset1:1
        ds_load_2addr_b32 v[170:171], v222 offset0:2 offset1:5
        ds_load_b32 v172, v222 offset:24
        ds_load_2addr_b32 v[178:179], v221 offset0:0 offset1:4
        ds_load_2addr_b32 v[173:174], v222 offset0:144 offset1:145
        ds_load_2addr_b32 v[175:176], v222 offset0:146 offset1:149
        ds_load_b32 v177, v222 offset:600
        ds_load_2addr_b32 v[180:181], v221 offset0:144 offset1:148
        ds_load_b128 v[72:75], v223 offset:0
        ds_load_b128 v[76:79], v223 offset:512
        ds_load_b128 v[80:83], v223 offset:1024
        ds_load_b128 v[84:87], v223 offset:1536
        ds_load_b128 v[88:91], v223 offset:2048
        ds_load_b128 v[92:95], v223 offset:2560
        ds_load_b128 v[96:99], v223 offset:3072
        ds_load_b128 v[100:103], v223 offset:3584
        ds_load_b128 v[104:107], v223 offset:4096
        ds_load_b128 v[108:111], v223 offset:4608
        ds_load_b128 v[112:115], v223 offset:5120
        ds_load_b128 v[116:119], v223 offset:5632
        ds_load_b128 v[120:123], v223 offset:6144
        ds_load_b128 v[124:127], v223 offset:6656
        ds_load_b128 v[128:131], v223 offset:7168
        ds_load_b128 v[132:135], v223 offset:7680
        s_wait_dscnt 0x0
        v_alignbyte_b32 v168, v169, v168, 2
        v_alignbyte_b32 v169, v170, v169, 2
        // A nibble placed in the mantissa field of a half-precision number with exponent seed 0x6400 reads back as 1024 + q, exactly; one register holds contraction values zero and two, as the activation tile is stored
        v_lshrrev_b32 v226, 4, v168
        v_lshrrev_b32 v227, 4, v169
        v_and_or_b32 v136, v168, s22, v224
        v_and_or_b32 v138, v169, s22, v224
        v_and_or_b32 v140, v226, s22, v224
        v_and_or_b32 v142, v227, s22, v224
        v_lshrrev_b32 v228, 8, v168
        v_lshrrev_b32 v229, 8, v169
        v_lshrrev_b32 v230, 8, v226
        v_lshrrev_b32 v231, 8, v227
        v_and_or_b32 v137, v228, s22, v224
        v_and_or_b32 v139, v229, s22, v224
        v_and_or_b32 v141, v230, s22, v224
        v_and_or_b32 v143, v231, s22, v224
        // the seed's own value removed before the scale is applied, both exact in half precision
        v_pk_add_f16 v136, v136, v225
        v_pk_add_f16 v137, v137, v225
        v_pk_add_f16 v138, v138, v225
        v_pk_add_f16 v139, v139, v225
        v_pk_add_f16 v140, v140, v225
        v_pk_add_f16 v141, v141, v225
        v_pk_add_f16 v142, v142, v225
        v_pk_add_f16 v143, v143, v225
        v_pk_mul_f16 v136, v136, v178 op_sel_hi:[1,0]
        v_pk_mul_f16 v137, v137, v178 op_sel_hi:[1,0]
        v_pk_mul_f16 v138, v138, v178 op_sel_hi:[1,0]
        v_pk_mul_f16 v139, v139, v178 op_sel_hi:[1,0]
        v_pk_mul_f16 v140, v140, v178 op_sel_hi:[1,0]
        v_pk_mul_f16 v141, v141, v178 op_sel_hi:[1,0]
        v_pk_mul_f16 v142, v142, v178 op_sel_hi:[1,0]
        v_pk_mul_f16 v143, v143, v178 op_sel_hi:[1,0]
        v_alignbyte_b32 v173, v174, v173, 2
        v_alignbyte_b32 v174, v175, v174, 2
        // A nibble placed in the mantissa field of a half-precision number with exponent seed 0x6400 reads back as 1024 + q, exactly; one register holds contraction values zero and two, as the activation tile is stored
        v_lshrrev_b32 v226, 4, v173
        v_lshrrev_b32 v227, 4, v174
        v_and_or_b32 v144, v173, s22, v224
        v_and_or_b32 v146, v174, s22, v224
        v_and_or_b32 v148, v226, s22, v224
        v_and_or_b32 v150, v227, s22, v224
        v_lshrrev_b32 v228, 8, v173
        v_lshrrev_b32 v229, 8, v174
        v_lshrrev_b32 v230, 8, v226
        v_lshrrev_b32 v231, 8, v227
        v_and_or_b32 v145, v228, s22, v224
        v_and_or_b32 v147, v229, s22, v224
        v_and_or_b32 v149, v230, s22, v224
        v_and_or_b32 v151, v231, s22, v224
        // the seed's own value removed before the scale is applied, both exact in half precision
        v_pk_add_f16 v144, v144, v225
        v_pk_add_f16 v145, v145, v225
        v_pk_add_f16 v146, v146, v225
        v_pk_add_f16 v147, v147, v225
        v_pk_add_f16 v148, v148, v225
        v_pk_add_f16 v149, v149, v225
        v_pk_add_f16 v150, v150, v225
        v_pk_add_f16 v151, v151, v225
        v_pk_mul_f16 v144, v144, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v145, v145, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v146, v146, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v147, v147, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v148, v148, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v149, v149, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v150, v150, v180 op_sel_hi:[1,0]
        v_pk_mul_f16 v151, v151, v180 op_sel_hi:[1,0]
        // the block's two 16-value chunks, each row tile over the four token tiles
        v_wmma_f32_16x16x16_f16 v[8:15], v[136:139], v[72:75], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[136:139], v[88:91], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[136:139], v[104:107], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[136:139], v[120:123], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[144:147], v[72:75], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[144:147], v[88:91], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[144:147], v[104:107], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[144:147], v[120:123], v[64:71]
        v_wmma_f32_16x16x16_f16 v[8:15], v[140:143], v[76:79], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[140:143], v[92:95], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[140:143], v[108:111], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[140:143], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[148:151], v[76:79], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[148:151], v[92:95], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[148:151], v[108:111], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[148:151], v[124:127], v[64:71]
        // A nibble placed in the mantissa field of a half-precision number with exponent seed 0x6400 reads back as 1024 + q, exactly; one register holds contraction values zero and two, as the activation tile is stored
        v_lshrrev_b32 v226, 4, v171
        v_lshrrev_b32 v227, 4, v172
        v_and_or_b32 v152, v171, s22, v224
        v_and_or_b32 v154, v172, s22, v224
        v_and_or_b32 v156, v226, s22, v224
        v_and_or_b32 v158, v227, s22, v224
        v_lshrrev_b32 v228, 8, v171
        v_lshrrev_b32 v229, 8, v172
        v_lshrrev_b32 v230, 8, v226
        v_lshrrev_b32 v231, 8, v227
        v_and_or_b32 v153, v228, s22, v224
        v_and_or_b32 v155, v229, s22, v224
        v_and_or_b32 v157, v230, s22, v224
        v_and_or_b32 v159, v231, s22, v224
        // the seed's own value removed before the scale is applied, both exact in half precision
        v_pk_add_f16 v152, v152, v225
        v_pk_add_f16 v153, v153, v225
        v_pk_add_f16 v154, v154, v225
        v_pk_add_f16 v155, v155, v225
        v_pk_add_f16 v156, v156, v225
        v_pk_add_f16 v157, v157, v225
        v_pk_add_f16 v158, v158, v225
        v_pk_add_f16 v159, v159, v225
        v_pk_mul_f16 v152, v152, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v153, v153, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v154, v154, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v155, v155, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v156, v156, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v157, v157, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v158, v158, v179 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v159, v159, v179 op_sel:[0,1] op_sel_hi:[1,1]
        // A nibble placed in the mantissa field of a half-precision number with exponent seed 0x6400 reads back as 1024 + q, exactly; one register holds contraction values zero and two, as the activation tile is stored
        v_lshrrev_b32 v226, 4, v176
        v_lshrrev_b32 v227, 4, v177
        v_and_or_b32 v160, v176, s22, v224
        v_and_or_b32 v162, v177, s22, v224
        v_and_or_b32 v164, v226, s22, v224
        v_and_or_b32 v166, v227, s22, v224
        v_lshrrev_b32 v228, 8, v176
        v_lshrrev_b32 v229, 8, v177
        v_lshrrev_b32 v230, 8, v226
        v_lshrrev_b32 v231, 8, v227
        v_and_or_b32 v161, v228, s22, v224
        v_and_or_b32 v163, v229, s22, v224
        v_and_or_b32 v165, v230, s22, v224
        v_and_or_b32 v167, v231, s22, v224
        // the seed's own value removed before the scale is applied, both exact in half precision
        v_pk_add_f16 v160, v160, v225
        v_pk_add_f16 v161, v161, v225
        v_pk_add_f16 v162, v162, v225
        v_pk_add_f16 v163, v163, v225
        v_pk_add_f16 v164, v164, v225
        v_pk_add_f16 v165, v165, v225
        v_pk_add_f16 v166, v166, v225
        v_pk_add_f16 v167, v167, v225
        v_pk_mul_f16 v160, v160, v181 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v161, v161, v181 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v162, v162, v181 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v163, v163, v181 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v164, v164, v181 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v165, v165, v181 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v166, v166, v181 op_sel:[0,1] op_sel_hi:[1,1]
        v_pk_mul_f16 v167, v167, v181 op_sel:[0,1] op_sel_hi:[1,1]
        // the block's two 16-value chunks, each row tile over the four token tiles
        v_wmma_f32_16x16x16_f16 v[8:15], v[152:155], v[80:83], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[152:155], v[96:99], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[152:155], v[112:115], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[152:155], v[128:131], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[160:163], v[80:83], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[160:163], v[96:99], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[160:163], v[112:115], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[160:163], v[128:131], v[64:71]
        v_wmma_f32_16x16x16_f16 v[8:15], v[156:159], v[84:87], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[156:159], v[100:103], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[156:159], v[116:119], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[156:159], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[164:167], v[84:87], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[164:167], v[100:103], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[164:167], v[116:119], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[164:167], v[132:135], v[64:71]
        s_cmp_lt_u32 s21, s28
        s_cbranch_scc1 .Lslice
        // the result, token major: tile (i, j)'s rows 32 (w % 4) + 16 i + 8 (lane / 16), token 64 (w / 4) + 16 j + lane % 16
        v_and_b32 v221, 3, v2
        v_lshlrev_b32 v221, 5, v221
        v_add_u32 v221, s17, v221
        v_lshrrev_b32 v222, 2, v2
        v_lshlrev_b32 v222, 6, v222
        v_add_u32 v222, s19, v222
        v_lshlrev_b32 v228, 3, v4
        v_add_u32 v226, v222, v3
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v8, v72, v8
        v_add_f32 v9, v73, v9
        v_add_f32 v10, v74, v10
        v_add_f32 v11, v75, v11
        v_add_f32 v12, v76, v12
        v_add_f32 v13, v77, v13
        v_add_f32 v14, v78, v14
        v_add_f32 v15, v79, v15
.Lstore_0_0:
        global_store_dwordx4 v226, v[8:11], s[4:5]
        global_store_dwordx4 v226, v[12:15], s[4:5] offset:16
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 16, v226
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v16, v72, v16
        v_add_f32 v17, v73, v17
        v_add_f32 v18, v74, v18
        v_add_f32 v19, v75, v19
        v_add_f32 v20, v76, v20
        v_add_f32 v21, v77, v21
        v_add_f32 v22, v78, v22
        v_add_f32 v23, v79, v23
.Lstore_0_1:
        global_store_dwordx4 v226, v[16:19], s[4:5]
        global_store_dwordx4 v226, v[20:23], s[4:5] offset:16
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 32, v226
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v24, v72, v24
        v_add_f32 v25, v73, v25
        v_add_f32 v26, v74, v26
        v_add_f32 v27, v75, v27
        v_add_f32 v28, v76, v28
        v_add_f32 v29, v77, v29
        v_add_f32 v30, v78, v30
        v_add_f32 v31, v79, v31
.Lstore_0_2:
        global_store_dwordx4 v226, v[24:27], s[4:5]
        global_store_dwordx4 v226, v[28:31], s[4:5] offset:16
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 48, v226
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_0_3
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v32, v72, v32
        v_add_f32 v33, v73, v33
        v_add_f32 v34, v74, v34
        v_add_f32 v35, v75, v35
        v_add_f32 v36, v76, v36
        v_add_f32 v37, v77, v37
        v_add_f32 v38, v78, v38
        v_add_f32 v39, v79, v39
.Lstore_0_3:
        global_store_dwordx4 v226, v[32:35], s[4:5]
        global_store_dwordx4 v226, v[36:39], s[4:5] offset:16
        v_add_u32 v226, v222, v3
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_0
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v40, v72, v40
        v_add_f32 v41, v73, v41
        v_add_f32 v42, v74, v42
        v_add_f32 v43, v75, v43
        v_add_f32 v44, v76, v44
        v_add_f32 v45, v77, v45
        v_add_f32 v46, v78, v46
        v_add_f32 v47, v79, v47
.Lstore_1_0:
        global_store_dwordx4 v226, v[40:43], s[4:5]
        global_store_dwordx4 v226, v[44:47], s[4:5] offset:16
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 16, v226
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_1
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v48, v72, v48
        v_add_f32 v49, v73, v49
        v_add_f32 v50, v74, v50
        v_add_f32 v51, v75, v51
        v_add_f32 v52, v76, v52
        v_add_f32 v53, v77, v53
        v_add_f32 v54, v78, v54
        v_add_f32 v55, v79, v55
.Lstore_1_1:
        global_store_dwordx4 v226, v[48:51], s[4:5]
        global_store_dwordx4 v226, v[52:55], s[4:5] offset:16
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 32, v226
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_2
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v56, v72, v56
        v_add_f32 v57, v73, v57
        v_add_f32 v58, v74, v58
        v_add_f32 v59, v75, v59
        v_add_f32 v60, v76, v60
        v_add_f32 v61, v77, v61
        v_add_f32 v62, v78, v62
        v_add_f32 v63, v79, v63
.Lstore_1_2:
        global_store_dwordx4 v226, v[56:59], s[4:5]
        global_store_dwordx4 v226, v[60:63], s[4:5] offset:16
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 48, v226
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        s_cmp_eq_u32 s44, 0
        s_cbranch_scc1 .Lstore_1_3
        // the residual: what the output holds plus the product, one addition each
        global_load_dwordx4 v[72:75], v226, s[4:5]
        global_load_dwordx4 v[76:79], v226, s[4:5] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v64, v72, v64
        v_add_f32 v65, v73, v65
        v_add_f32 v66, v74, v66
        v_add_f32 v67, v75, v67
        v_add_f32 v68, v76, v68
        v_add_f32 v69, v77, v69
        v_add_f32 v70, v78, v70
        v_add_f32 v71, v79, v71
.Lstore_1_3:
        global_store_dwordx4 v226, v[64:67], s[4:5]
        global_store_dwordx4 v226, v[68:71], s[4:5] offset:16
        // **the same rows into the mirror**, the tile's tokens below the mirror's (the pass's real rows), as
        // f32 rows or, under the BF16 exchange, two bytes a value at half the offset
        s_mov_b32 s48, exec_lo
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[8:11], s[34:35]
        global_store_dwordx4 v226, v[12:15], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 16, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[16:19], s[34:35]
        global_store_dwordx4 v226, v[20:23], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 32, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[24:27], s[34:35]
        global_store_dwordx4 v226, v[28:31], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 48, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[32:35], s[34:35]
        global_store_dwordx4 v226, v[36:39], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[40:43], s[34:35]
        global_store_dwordx4 v226, v[44:47], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 16, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[48:51], s[34:35]
        global_store_dwordx4 v226, v[52:55], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 32, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[56:59], s[34:35]
        global_store_dwordx4 v226, v[60:63], s[34:35] offset:16
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 48, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        global_store_dwordx4 v226, v[64:67], s[34:35]
        global_store_dwordx4 v226, v[68:71], s[34:35] offset:16
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v8, 16, 1
        v_add3_u32 v72, v8, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v9, 16, 1
        v_add3_u32 v73, v9, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v8, v73, v72, 0x7060302
        v_bfe_u32 v72, v10, 16, 1
        v_add3_u32 v72, v10, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v11, 16, 1
        v_add3_u32 v73, v11, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v9, v73, v72, 0x7060302
        v_bfe_u32 v72, v12, 16, 1
        v_add3_u32 v72, v12, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v13, 16, 1
        v_add3_u32 v73, v13, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v10, v73, v72, 0x7060302
        v_bfe_u32 v72, v14, 16, 1
        v_add3_u32 v72, v14, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v15, 16, 1
        v_add3_u32 v73, v15, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v11, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[8:11], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 16, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v16, 16, 1
        v_add3_u32 v72, v16, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v17, 16, 1
        v_add3_u32 v73, v17, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v16, v73, v72, 0x7060302
        v_bfe_u32 v72, v18, 16, 1
        v_add3_u32 v72, v18, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v19, 16, 1
        v_add3_u32 v73, v19, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v17, v73, v72, 0x7060302
        v_bfe_u32 v72, v20, 16, 1
        v_add3_u32 v72, v20, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v21, 16, 1
        v_add3_u32 v73, v21, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v18, v73, v72, 0x7060302
        v_bfe_u32 v72, v22, 16, 1
        v_add3_u32 v72, v22, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v23, 16, 1
        v_add3_u32 v73, v23, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v19, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[16:19], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 32, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v24, 16, 1
        v_add3_u32 v72, v24, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v24, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v25, 16, 1
        v_add3_u32 v73, v25, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v25, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v24, v73, v72, 0x7060302
        v_bfe_u32 v72, v26, 16, 1
        v_add3_u32 v72, v26, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v26, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v27, 16, 1
        v_add3_u32 v73, v27, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v27, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v25, v73, v72, 0x7060302
        v_bfe_u32 v72, v28, 16, 1
        v_add3_u32 v72, v28, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v28, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v29, 16, 1
        v_add3_u32 v73, v29, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v29, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v26, v73, v72, 0x7060302
        v_bfe_u32 v72, v30, 16, 1
        v_add3_u32 v72, v30, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v31, 16, 1
        v_add3_u32 v73, v31, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v31, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v27, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[24:27], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 48, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v32, 16, 1
        v_add3_u32 v72, v32, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v33, 16, 1
        v_add3_u32 v73, v33, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v32, v73, v72, 0x7060302
        v_bfe_u32 v72, v34, 16, 1
        v_add3_u32 v72, v34, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v35, 16, 1
        v_add3_u32 v73, v35, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v33, v73, v72, 0x7060302
        v_bfe_u32 v72, v36, 16, 1
        v_add3_u32 v72, v36, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v37, 16, 1
        v_add3_u32 v73, v37, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v34, v73, v72, 0x7060302
        v_bfe_u32 v72, v38, 16, 1
        v_add3_u32 v72, v38, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v39, 16, 1
        v_add3_u32 v73, v39, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v35, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[32:35], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v40, 16, 1
        v_add3_u32 v72, v40, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v41, 16, 1
        v_add3_u32 v73, v41, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v40, v73, v72, 0x7060302
        v_bfe_u32 v72, v42, 16, 1
        v_add3_u32 v72, v42, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v43, 16, 1
        v_add3_u32 v73, v43, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v41, v73, v72, 0x7060302
        v_bfe_u32 v72, v44, 16, 1
        v_add3_u32 v72, v44, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v45, 16, 1
        v_add3_u32 v73, v45, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v42, v73, v72, 0x7060302
        v_bfe_u32 v72, v46, 16, 1
        v_add3_u32 v72, v46, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v47, 16, 1
        v_add3_u32 v73, v47, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v43, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[40:43], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 16, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v48, 16, 1
        v_add3_u32 v72, v48, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v48, v48
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v49, 16, 1
        v_add3_u32 v73, v49, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v49, v49
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v48, v73, v72, 0x7060302
        v_bfe_u32 v72, v50, 16, 1
        v_add3_u32 v72, v50, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v50, v50
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v51, 16, 1
        v_add3_u32 v73, v51, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v51, v51
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v49, v73, v72, 0x7060302
        v_bfe_u32 v72, v52, 16, 1
        v_add3_u32 v72, v52, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v52, v52
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v53, 16, 1
        v_add3_u32 v73, v53, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v53, v53
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v50, v73, v72, 0x7060302
        v_bfe_u32 v72, v54, 16, 1
        v_add3_u32 v72, v54, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v54, v54
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v55, 16, 1
        v_add3_u32 v73, v55, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v55, v55
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v51, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[48:51], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 32, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v56, 16, 1
        v_add3_u32 v72, v56, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v56, v56
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v57, 16, 1
        v_add3_u32 v73, v57, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v57, v57
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v56, v73, v72, 0x7060302
        v_bfe_u32 v72, v58, 16, 1
        v_add3_u32 v72, v58, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v58, v58
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v59, 16, 1
        v_add3_u32 v73, v59, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v59, v59
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v57, v73, v72, 0x7060302
        v_bfe_u32 v72, v60, 16, 1
        v_add3_u32 v72, v60, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v60, v60
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v61, 16, 1
        v_add3_u32 v73, v61, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v61, v61
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v58, v73, v72, 0x7060302
        v_bfe_u32 v72, v62, 16, 1
        v_add3_u32 v72, v62, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v62, v62
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v63, 16, 1
        v_add3_u32 v73, v63, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v63, v63
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v59, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[56:59], s[34:35]
        s_mov_b32 exec_lo, s48
        v_add_u32 v226, v222, v3
        v_add_u32 v226, 48, v226
        v_cmp_gt_u32 vcc_lo, s33, v226
        s_and_b32 exec_lo, s48, vcc_lo
        v_mul_lo_u32 v226, s11, v226
        v_add_u32 v227, v221, v228
        v_add_u32 v227, 16, v227
        v_add_u32 v226, v227, v226
        v_lshlrev_b32 v226, 2, v226
        v_bfe_u32 v72, v64, 16, 1
        v_add3_u32 v72, v64, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v64, v64
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v65, 16, 1
        v_add3_u32 v73, v65, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v65, v65
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v64, v73, v72, 0x7060302
        v_bfe_u32 v72, v66, 16, 1
        v_add3_u32 v72, v66, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v66, v66
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v67, 16, 1
        v_add3_u32 v73, v67, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v67, v67
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v65, v73, v72, 0x7060302
        v_bfe_u32 v72, v68, 16, 1
        v_add3_u32 v72, v68, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v68, v68
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v69, 16, 1
        v_add3_u32 v73, v69, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v69, v69
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v66, v73, v72, 0x7060302
        v_bfe_u32 v72, v70, 16, 1
        v_add3_u32 v72, v70, v72, 0x7fff
        v_cmp_u_f32 vcc_lo, v70, v70
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v72, v72, 0x7fc00000, vcc_lo
        v_bfe_u32 v73, v71, 16, 1
        v_add3_u32 v73, v71, v73, 0x7fff
        v_cmp_u_f32 vcc_lo, v71, v71
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v73, v73, 0x7fc00000, vcc_lo
        v_perm_b32 v67, v73, v72, 0x7060302
        v_lshrrev_b32 v226, 1, v226
        global_store_dwordx4 v226, v[64:67], s[34:35]
.Lnomirror:
        s_mov_b32 exec_lo, s48
        s_wait_loadcnt 0x0
        s_endpgm
