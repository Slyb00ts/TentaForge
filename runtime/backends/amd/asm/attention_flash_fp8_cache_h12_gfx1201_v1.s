// =============================================================================
// File: attention_flash_fp8_cache_h12_gfx1201_v1.s
// Description: Project-owned gfx1201 prompt attention over the FP8 E4M3 cache (TF-P02-095 S23, the default FP8 mode): causal grouped-query attention over heads of 256, one card's twelve heads over two key heads on a tensor-parallel pair, the cache's codes staged as they lie for the twelve waves of a key head's two tiles of queries, both products on v_wmma_f32_16x16x16_fp8_fp8, each score times its key's scale and each weight times its value's scale relative to a lazily moved power of two before it narrows.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_fp8_cache_h12_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] query, s[8:9] key cache, s[10:11] value cache, s14 the
        // chunk's first position, s16 tokens in the chunk, s[40:41] the seat's row of the
        // block table; the layer's first element (0x34) is zero: a layer's FP8 cache is
        // its own allocation
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s16, s[0:1], 0x38
        s_load_dwordx2 s[40:41], s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        // a workgroup is a key head's query heads over two tiles of queries: wave w the
        // head key head * group + w mod 6 over the tile w / 6
        s_mov_b32 s19, ttmp9
        v_lshrrev_b32 v5, 5, v0
        v_readfirstlane_b32 s48, v5
        v_mov_b32 v4, s19
        v_cvt_f32_u32 v5, 2
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 2, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 2
        v_mov_b32 v4, 2
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s30, v5
        v_readfirstlane_b32 s31, v6
        s_mov_b32 s51, 0
        s_cmp_ge_u32 s48, 6
        s_addc_u32 s51, s51, 0
        s_mul_i32 s49, s51, 6
        s_sub_u32 s49, s48, s49
        s_mul_i32 s20, s31, 6
        s_add_u32 s20, s20, s49
        s_lshl_b32 s47, s30, 5
        s_lshl_b32 s21, s51, 4
        s_add_u32 s21, s21, s47
        // the key head's first byte of a position's codes
        s_mul_i32 s22, s31, 256
        s_mul_i32 s23, s20, 256
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v222, 3, v3
        v_add_u32 v223, s21, v2
        v_add_u32 v223, s14, v223
        v_mov_b32 v224, 0xf149f2ca
        // E4M3's largest finite magnitude: every narrowed query element is clamped to it
        s_mov_b32 s70, 0x43e00000
        s_mov_b32 s71, 0xc3e00000
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // rows past the chunk's last token read its last row and are not stored
        s_sub_u32 s17, s16, 1
        v_add_u32 v225, s21, v2
        v_min_u32 v226, s17, v225
        v_mul_u32_u24 v225, 3072, v226
        v_add_u32 v225, s23, v225
        // the lane's half h starts its sixteen of each pair of dimension tiles at 16h
        v_lshlrev_b32 v226, 4, v3
        v_add_u32 v225, v226, v225
        v_lshlrev_b32 v225, 2, v225
        // **The query, narrowed once, in the keys' depth order**: eight single-precision
        // elements a dimension tile, times the score scale and log2(e), into two registers
        // of E4M3 codes
        global_load_dwordx4 v[176:179], v225, s[6:7] offset:0
        global_load_dwordx4 v[180:183], v225, s[6:7] offset:16
        global_load_dwordx4 v[184:187], v225, s[6:7] offset:32
        global_load_dwordx4 v[188:191], v225, s[6:7] offset:48
        global_load_dwordx4 v[192:195], v225, s[6:7] offset:128
        global_load_dwordx4 v[196:199], v225, s[6:7] offset:144
        global_load_dwordx4 v[200:203], v225, s[6:7] offset:160
        global_load_dwordx4 v[204:207], v225, s[6:7] offset:176
        s_wait_loadcnt 0x0
        v_mul_f32 v176, 0x3db8aa3b, v176
        v_med3_num_f32 v176, v176, s71, s70
        v_mul_f32 v177, 0x3db8aa3b, v177
        v_med3_num_f32 v177, v177, s71, s70
        v_mul_f32 v178, 0x3db8aa3b, v178
        v_med3_num_f32 v178, v178, s71, s70
        v_mul_f32 v179, 0x3db8aa3b, v179
        v_med3_num_f32 v179, v179, s71, s70
        v_mul_f32 v180, 0x3db8aa3b, v180
        v_med3_num_f32 v180, v180, s71, s70
        v_mul_f32 v181, 0x3db8aa3b, v181
        v_med3_num_f32 v181, v181, s71, s70
        v_mul_f32 v182, 0x3db8aa3b, v182
        v_med3_num_f32 v182, v182, s71, s70
        v_mul_f32 v183, 0x3db8aa3b, v183
        v_med3_num_f32 v183, v183, s71, s70
        v_cvt_pk_fp8_f32 v8, v176, v177
        v_cvt_pk_fp8_f32 v8, v178, v179 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v9, v180, v181
        v_cvt_pk_fp8_f32 v9, v182, v183 op_sel:[0,0,1]
        v_mul_f32 v184, 0x3db8aa3b, v184
        v_med3_num_f32 v184, v184, s71, s70
        v_mul_f32 v185, 0x3db8aa3b, v185
        v_med3_num_f32 v185, v185, s71, s70
        v_mul_f32 v186, 0x3db8aa3b, v186
        v_med3_num_f32 v186, v186, s71, s70
        v_mul_f32 v187, 0x3db8aa3b, v187
        v_med3_num_f32 v187, v187, s71, s70
        v_mul_f32 v188, 0x3db8aa3b, v188
        v_med3_num_f32 v188, v188, s71, s70
        v_mul_f32 v189, 0x3db8aa3b, v189
        v_med3_num_f32 v189, v189, s71, s70
        v_mul_f32 v190, 0x3db8aa3b, v190
        v_med3_num_f32 v190, v190, s71, s70
        v_mul_f32 v191, 0x3db8aa3b, v191
        v_med3_num_f32 v191, v191, s71, s70
        v_cvt_pk_fp8_f32 v10, v184, v185
        v_cvt_pk_fp8_f32 v10, v186, v187 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v11, v188, v189
        v_cvt_pk_fp8_f32 v11, v190, v191 op_sel:[0,0,1]
        v_mul_f32 v192, 0x3db8aa3b, v192
        v_med3_num_f32 v192, v192, s71, s70
        v_mul_f32 v193, 0x3db8aa3b, v193
        v_med3_num_f32 v193, v193, s71, s70
        v_mul_f32 v194, 0x3db8aa3b, v194
        v_med3_num_f32 v194, v194, s71, s70
        v_mul_f32 v195, 0x3db8aa3b, v195
        v_med3_num_f32 v195, v195, s71, s70
        v_mul_f32 v196, 0x3db8aa3b, v196
        v_med3_num_f32 v196, v196, s71, s70
        v_mul_f32 v197, 0x3db8aa3b, v197
        v_med3_num_f32 v197, v197, s71, s70
        v_mul_f32 v198, 0x3db8aa3b, v198
        v_med3_num_f32 v198, v198, s71, s70
        v_mul_f32 v199, 0x3db8aa3b, v199
        v_med3_num_f32 v199, v199, s71, s70
        v_cvt_pk_fp8_f32 v12, v192, v193
        v_cvt_pk_fp8_f32 v12, v194, v195 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v13, v196, v197
        v_cvt_pk_fp8_f32 v13, v198, v199 op_sel:[0,0,1]
        v_mul_f32 v200, 0x3db8aa3b, v200
        v_med3_num_f32 v200, v200, s71, s70
        v_mul_f32 v201, 0x3db8aa3b, v201
        v_med3_num_f32 v201, v201, s71, s70
        v_mul_f32 v202, 0x3db8aa3b, v202
        v_med3_num_f32 v202, v202, s71, s70
        v_mul_f32 v203, 0x3db8aa3b, v203
        v_med3_num_f32 v203, v203, s71, s70
        v_mul_f32 v204, 0x3db8aa3b, v204
        v_med3_num_f32 v204, v204, s71, s70
        v_mul_f32 v205, 0x3db8aa3b, v205
        v_med3_num_f32 v205, v205, s71, s70
        v_mul_f32 v206, 0x3db8aa3b, v206
        v_med3_num_f32 v206, v206, s71, s70
        v_mul_f32 v207, 0x3db8aa3b, v207
        v_med3_num_f32 v207, v207, s71, s70
        v_cvt_pk_fp8_f32 v14, v200, v201
        v_cvt_pk_fp8_f32 v14, v202, v203 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v15, v204, v205
        v_cvt_pk_fp8_f32 v15, v206, v207 op_sel:[0,0,1]
        global_load_dwordx4 v[176:179], v225, s[6:7] offset:256
        global_load_dwordx4 v[180:183], v225, s[6:7] offset:272
        global_load_dwordx4 v[184:187], v225, s[6:7] offset:288
        global_load_dwordx4 v[188:191], v225, s[6:7] offset:304
        global_load_dwordx4 v[192:195], v225, s[6:7] offset:384
        global_load_dwordx4 v[196:199], v225, s[6:7] offset:400
        global_load_dwordx4 v[200:203], v225, s[6:7] offset:416
        global_load_dwordx4 v[204:207], v225, s[6:7] offset:432
        s_wait_loadcnt 0x0
        v_mul_f32 v176, 0x3db8aa3b, v176
        v_med3_num_f32 v176, v176, s71, s70
        v_mul_f32 v177, 0x3db8aa3b, v177
        v_med3_num_f32 v177, v177, s71, s70
        v_mul_f32 v178, 0x3db8aa3b, v178
        v_med3_num_f32 v178, v178, s71, s70
        v_mul_f32 v179, 0x3db8aa3b, v179
        v_med3_num_f32 v179, v179, s71, s70
        v_mul_f32 v180, 0x3db8aa3b, v180
        v_med3_num_f32 v180, v180, s71, s70
        v_mul_f32 v181, 0x3db8aa3b, v181
        v_med3_num_f32 v181, v181, s71, s70
        v_mul_f32 v182, 0x3db8aa3b, v182
        v_med3_num_f32 v182, v182, s71, s70
        v_mul_f32 v183, 0x3db8aa3b, v183
        v_med3_num_f32 v183, v183, s71, s70
        v_cvt_pk_fp8_f32 v16, v176, v177
        v_cvt_pk_fp8_f32 v16, v178, v179 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v17, v180, v181
        v_cvt_pk_fp8_f32 v17, v182, v183 op_sel:[0,0,1]
        v_mul_f32 v184, 0x3db8aa3b, v184
        v_med3_num_f32 v184, v184, s71, s70
        v_mul_f32 v185, 0x3db8aa3b, v185
        v_med3_num_f32 v185, v185, s71, s70
        v_mul_f32 v186, 0x3db8aa3b, v186
        v_med3_num_f32 v186, v186, s71, s70
        v_mul_f32 v187, 0x3db8aa3b, v187
        v_med3_num_f32 v187, v187, s71, s70
        v_mul_f32 v188, 0x3db8aa3b, v188
        v_med3_num_f32 v188, v188, s71, s70
        v_mul_f32 v189, 0x3db8aa3b, v189
        v_med3_num_f32 v189, v189, s71, s70
        v_mul_f32 v190, 0x3db8aa3b, v190
        v_med3_num_f32 v190, v190, s71, s70
        v_mul_f32 v191, 0x3db8aa3b, v191
        v_med3_num_f32 v191, v191, s71, s70
        v_cvt_pk_fp8_f32 v18, v184, v185
        v_cvt_pk_fp8_f32 v18, v186, v187 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v19, v188, v189
        v_cvt_pk_fp8_f32 v19, v190, v191 op_sel:[0,0,1]
        v_mul_f32 v192, 0x3db8aa3b, v192
        v_med3_num_f32 v192, v192, s71, s70
        v_mul_f32 v193, 0x3db8aa3b, v193
        v_med3_num_f32 v193, v193, s71, s70
        v_mul_f32 v194, 0x3db8aa3b, v194
        v_med3_num_f32 v194, v194, s71, s70
        v_mul_f32 v195, 0x3db8aa3b, v195
        v_med3_num_f32 v195, v195, s71, s70
        v_mul_f32 v196, 0x3db8aa3b, v196
        v_med3_num_f32 v196, v196, s71, s70
        v_mul_f32 v197, 0x3db8aa3b, v197
        v_med3_num_f32 v197, v197, s71, s70
        v_mul_f32 v198, 0x3db8aa3b, v198
        v_med3_num_f32 v198, v198, s71, s70
        v_mul_f32 v199, 0x3db8aa3b, v199
        v_med3_num_f32 v199, v199, s71, s70
        v_cvt_pk_fp8_f32 v20, v192, v193
        v_cvt_pk_fp8_f32 v20, v194, v195 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v21, v196, v197
        v_cvt_pk_fp8_f32 v21, v198, v199 op_sel:[0,0,1]
        v_mul_f32 v200, 0x3db8aa3b, v200
        v_med3_num_f32 v200, v200, s71, s70
        v_mul_f32 v201, 0x3db8aa3b, v201
        v_med3_num_f32 v201, v201, s71, s70
        v_mul_f32 v202, 0x3db8aa3b, v202
        v_med3_num_f32 v202, v202, s71, s70
        v_mul_f32 v203, 0x3db8aa3b, v203
        v_med3_num_f32 v203, v203, s71, s70
        v_mul_f32 v204, 0x3db8aa3b, v204
        v_med3_num_f32 v204, v204, s71, s70
        v_mul_f32 v205, 0x3db8aa3b, v205
        v_med3_num_f32 v205, v205, s71, s70
        v_mul_f32 v206, 0x3db8aa3b, v206
        v_med3_num_f32 v206, v206, s71, s70
        v_mul_f32 v207, 0x3db8aa3b, v207
        v_med3_num_f32 v207, v207, s71, s70
        v_cvt_pk_fp8_f32 v22, v200, v201
        v_cvt_pk_fp8_f32 v22, v202, v203 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v23, v204, v205
        v_cvt_pk_fp8_f32 v23, v206, v207 op_sel:[0,0,1]
        global_load_dwordx4 v[176:179], v225, s[6:7] offset:512
        global_load_dwordx4 v[180:183], v225, s[6:7] offset:528
        global_load_dwordx4 v[184:187], v225, s[6:7] offset:544
        global_load_dwordx4 v[188:191], v225, s[6:7] offset:560
        global_load_dwordx4 v[192:195], v225, s[6:7] offset:640
        global_load_dwordx4 v[196:199], v225, s[6:7] offset:656
        global_load_dwordx4 v[200:203], v225, s[6:7] offset:672
        global_load_dwordx4 v[204:207], v225, s[6:7] offset:688
        s_wait_loadcnt 0x0
        v_mul_f32 v176, 0x3db8aa3b, v176
        v_med3_num_f32 v176, v176, s71, s70
        v_mul_f32 v177, 0x3db8aa3b, v177
        v_med3_num_f32 v177, v177, s71, s70
        v_mul_f32 v178, 0x3db8aa3b, v178
        v_med3_num_f32 v178, v178, s71, s70
        v_mul_f32 v179, 0x3db8aa3b, v179
        v_med3_num_f32 v179, v179, s71, s70
        v_mul_f32 v180, 0x3db8aa3b, v180
        v_med3_num_f32 v180, v180, s71, s70
        v_mul_f32 v181, 0x3db8aa3b, v181
        v_med3_num_f32 v181, v181, s71, s70
        v_mul_f32 v182, 0x3db8aa3b, v182
        v_med3_num_f32 v182, v182, s71, s70
        v_mul_f32 v183, 0x3db8aa3b, v183
        v_med3_num_f32 v183, v183, s71, s70
        v_cvt_pk_fp8_f32 v24, v176, v177
        v_cvt_pk_fp8_f32 v24, v178, v179 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v25, v180, v181
        v_cvt_pk_fp8_f32 v25, v182, v183 op_sel:[0,0,1]
        v_mul_f32 v184, 0x3db8aa3b, v184
        v_med3_num_f32 v184, v184, s71, s70
        v_mul_f32 v185, 0x3db8aa3b, v185
        v_med3_num_f32 v185, v185, s71, s70
        v_mul_f32 v186, 0x3db8aa3b, v186
        v_med3_num_f32 v186, v186, s71, s70
        v_mul_f32 v187, 0x3db8aa3b, v187
        v_med3_num_f32 v187, v187, s71, s70
        v_mul_f32 v188, 0x3db8aa3b, v188
        v_med3_num_f32 v188, v188, s71, s70
        v_mul_f32 v189, 0x3db8aa3b, v189
        v_med3_num_f32 v189, v189, s71, s70
        v_mul_f32 v190, 0x3db8aa3b, v190
        v_med3_num_f32 v190, v190, s71, s70
        v_mul_f32 v191, 0x3db8aa3b, v191
        v_med3_num_f32 v191, v191, s71, s70
        v_cvt_pk_fp8_f32 v26, v184, v185
        v_cvt_pk_fp8_f32 v26, v186, v187 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v27, v188, v189
        v_cvt_pk_fp8_f32 v27, v190, v191 op_sel:[0,0,1]
        v_mul_f32 v192, 0x3db8aa3b, v192
        v_med3_num_f32 v192, v192, s71, s70
        v_mul_f32 v193, 0x3db8aa3b, v193
        v_med3_num_f32 v193, v193, s71, s70
        v_mul_f32 v194, 0x3db8aa3b, v194
        v_med3_num_f32 v194, v194, s71, s70
        v_mul_f32 v195, 0x3db8aa3b, v195
        v_med3_num_f32 v195, v195, s71, s70
        v_mul_f32 v196, 0x3db8aa3b, v196
        v_med3_num_f32 v196, v196, s71, s70
        v_mul_f32 v197, 0x3db8aa3b, v197
        v_med3_num_f32 v197, v197, s71, s70
        v_mul_f32 v198, 0x3db8aa3b, v198
        v_med3_num_f32 v198, v198, s71, s70
        v_mul_f32 v199, 0x3db8aa3b, v199
        v_med3_num_f32 v199, v199, s71, s70
        v_cvt_pk_fp8_f32 v28, v192, v193
        v_cvt_pk_fp8_f32 v28, v194, v195 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v29, v196, v197
        v_cvt_pk_fp8_f32 v29, v198, v199 op_sel:[0,0,1]
        v_mul_f32 v200, 0x3db8aa3b, v200
        v_med3_num_f32 v200, v200, s71, s70
        v_mul_f32 v201, 0x3db8aa3b, v201
        v_med3_num_f32 v201, v201, s71, s70
        v_mul_f32 v202, 0x3db8aa3b, v202
        v_med3_num_f32 v202, v202, s71, s70
        v_mul_f32 v203, 0x3db8aa3b, v203
        v_med3_num_f32 v203, v203, s71, s70
        v_mul_f32 v204, 0x3db8aa3b, v204
        v_med3_num_f32 v204, v204, s71, s70
        v_mul_f32 v205, 0x3db8aa3b, v205
        v_med3_num_f32 v205, v205, s71, s70
        v_mul_f32 v206, 0x3db8aa3b, v206
        v_med3_num_f32 v206, v206, s71, s70
        v_mul_f32 v207, 0x3db8aa3b, v207
        v_med3_num_f32 v207, v207, s71, s70
        v_cvt_pk_fp8_f32 v30, v200, v201
        v_cvt_pk_fp8_f32 v30, v202, v203 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v31, v204, v205
        v_cvt_pk_fp8_f32 v31, v206, v207 op_sel:[0,0,1]
        global_load_dwordx4 v[176:179], v225, s[6:7] offset:768
        global_load_dwordx4 v[180:183], v225, s[6:7] offset:784
        global_load_dwordx4 v[184:187], v225, s[6:7] offset:800
        global_load_dwordx4 v[188:191], v225, s[6:7] offset:816
        global_load_dwordx4 v[192:195], v225, s[6:7] offset:896
        global_load_dwordx4 v[196:199], v225, s[6:7] offset:912
        global_load_dwordx4 v[200:203], v225, s[6:7] offset:928
        global_load_dwordx4 v[204:207], v225, s[6:7] offset:944
        s_wait_loadcnt 0x0
        v_mul_f32 v176, 0x3db8aa3b, v176
        v_med3_num_f32 v176, v176, s71, s70
        v_mul_f32 v177, 0x3db8aa3b, v177
        v_med3_num_f32 v177, v177, s71, s70
        v_mul_f32 v178, 0x3db8aa3b, v178
        v_med3_num_f32 v178, v178, s71, s70
        v_mul_f32 v179, 0x3db8aa3b, v179
        v_med3_num_f32 v179, v179, s71, s70
        v_mul_f32 v180, 0x3db8aa3b, v180
        v_med3_num_f32 v180, v180, s71, s70
        v_mul_f32 v181, 0x3db8aa3b, v181
        v_med3_num_f32 v181, v181, s71, s70
        v_mul_f32 v182, 0x3db8aa3b, v182
        v_med3_num_f32 v182, v182, s71, s70
        v_mul_f32 v183, 0x3db8aa3b, v183
        v_med3_num_f32 v183, v183, s71, s70
        v_cvt_pk_fp8_f32 v32, v176, v177
        v_cvt_pk_fp8_f32 v32, v178, v179 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v33, v180, v181
        v_cvt_pk_fp8_f32 v33, v182, v183 op_sel:[0,0,1]
        v_mul_f32 v184, 0x3db8aa3b, v184
        v_med3_num_f32 v184, v184, s71, s70
        v_mul_f32 v185, 0x3db8aa3b, v185
        v_med3_num_f32 v185, v185, s71, s70
        v_mul_f32 v186, 0x3db8aa3b, v186
        v_med3_num_f32 v186, v186, s71, s70
        v_mul_f32 v187, 0x3db8aa3b, v187
        v_med3_num_f32 v187, v187, s71, s70
        v_mul_f32 v188, 0x3db8aa3b, v188
        v_med3_num_f32 v188, v188, s71, s70
        v_mul_f32 v189, 0x3db8aa3b, v189
        v_med3_num_f32 v189, v189, s71, s70
        v_mul_f32 v190, 0x3db8aa3b, v190
        v_med3_num_f32 v190, v190, s71, s70
        v_mul_f32 v191, 0x3db8aa3b, v191
        v_med3_num_f32 v191, v191, s71, s70
        v_cvt_pk_fp8_f32 v34, v184, v185
        v_cvt_pk_fp8_f32 v34, v186, v187 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v35, v188, v189
        v_cvt_pk_fp8_f32 v35, v190, v191 op_sel:[0,0,1]
        v_mul_f32 v192, 0x3db8aa3b, v192
        v_med3_num_f32 v192, v192, s71, s70
        v_mul_f32 v193, 0x3db8aa3b, v193
        v_med3_num_f32 v193, v193, s71, s70
        v_mul_f32 v194, 0x3db8aa3b, v194
        v_med3_num_f32 v194, v194, s71, s70
        v_mul_f32 v195, 0x3db8aa3b, v195
        v_med3_num_f32 v195, v195, s71, s70
        v_mul_f32 v196, 0x3db8aa3b, v196
        v_med3_num_f32 v196, v196, s71, s70
        v_mul_f32 v197, 0x3db8aa3b, v197
        v_med3_num_f32 v197, v197, s71, s70
        v_mul_f32 v198, 0x3db8aa3b, v198
        v_med3_num_f32 v198, v198, s71, s70
        v_mul_f32 v199, 0x3db8aa3b, v199
        v_med3_num_f32 v199, v199, s71, s70
        v_cvt_pk_fp8_f32 v36, v192, v193
        v_cvt_pk_fp8_f32 v36, v194, v195 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v37, v196, v197
        v_cvt_pk_fp8_f32 v37, v198, v199 op_sel:[0,0,1]
        v_mul_f32 v200, 0x3db8aa3b, v200
        v_med3_num_f32 v200, v200, s71, s70
        v_mul_f32 v201, 0x3db8aa3b, v201
        v_med3_num_f32 v201, v201, s71, s70
        v_mul_f32 v202, 0x3db8aa3b, v202
        v_med3_num_f32 v202, v202, s71, s70
        v_mul_f32 v203, 0x3db8aa3b, v203
        v_med3_num_f32 v203, v203, s71, s70
        v_mul_f32 v204, 0x3db8aa3b, v204
        v_med3_num_f32 v204, v204, s71, s70
        v_mul_f32 v205, 0x3db8aa3b, v205
        v_med3_num_f32 v205, v205, s71, s70
        v_mul_f32 v206, 0x3db8aa3b, v206
        v_med3_num_f32 v206, v206, s71, s70
        v_mul_f32 v207, 0x3db8aa3b, v207
        v_med3_num_f32 v207, v207, s71, s70
        v_cvt_pk_fp8_f32 v38, v200, v201
        v_cvt_pk_fp8_f32 v38, v202, v203 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v39, v204, v205
        v_cvt_pk_fp8_f32 v39, v206, v207 op_sel:[0,0,1]
        // key pair address, the lane's part: key c, bytes 16h.. of each 32 of its head
        v_mul_u32_u24 v231, 512, v2
        v_add_u32 v231, s22, v231
        v_lshlrev_b32 v225, 4, v3
        v_add_u32 v231, v225, v231
        // value operand address: the transposed block's dimension r, positions 8h..
        s_mul_i32 s55, s31, 4096
        v_lshlrev_b32 v232, 4, v2
        v_add_u32 v232, s55, v232
        v_lshlrev_b32 v225, 3, v3
        v_add_u32 v232, v225, v232
        // the scales' offset in a block: past the codes, the key head's sixteen
        s_mul_i32 s52, s31, 64
        s_add_u32 s52, s52, 8192
        // the first tile sets the running maximum whatever it starts at, and 2^G
        v_mov_b32 v216, 0
        v_mov_b32 v233, 0
        v_mov_b32 v217, 0
        s_mov_b32 s35, 1.0
        s_mov_b32 s36, 0
        s_mov_b32 s37, 1.0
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
        v_mov_b32 v72, 0
        v_mov_b32 v73, 0
        v_mov_b32 v74, 0
        v_mov_b32 v75, 0
        v_mov_b32 v76, 0
        v_mov_b32 v77, 0
        v_mov_b32 v78, 0
        v_mov_b32 v79, 0
        v_mov_b32 v80, 0
        v_mov_b32 v81, 0
        v_mov_b32 v82, 0
        v_mov_b32 v83, 0
        v_mov_b32 v84, 0
        v_mov_b32 v85, 0
        v_mov_b32 v86, 0
        v_mov_b32 v87, 0
        v_mov_b32 v88, 0
        v_mov_b32 v89, 0
        v_mov_b32 v90, 0
        v_mov_b32 v91, 0
        v_mov_b32 v92, 0
        v_mov_b32 v93, 0
        v_mov_b32 v94, 0
        v_mov_b32 v95, 0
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
        // key tiles to walk: every position up to the workgroup's last query, held to
        // the chunk's last position, so no tile past the chunk's last block is read (its
        // entry of the block table may be unmapped or another seat's); s24 the first,
        // which the diagonal test is held to for both tiles of queries
        s_add_u32 s24, s14, s47
        s_add_u32 s25, s24, 31
        s_add_u32 s55, s14, s17
        s_wait_alu 0xfffe
        s_mov_b32 s34, s55
        s_min_u32 s25, s25, s55
        s_lshr_b32 s25, s25, 4
        s_add_u32 s25, s25, 1
        s_mov_b32 s26, 0
        s_mov_b32 s27, 0
        // this lane's sixteen bytes of every staged pair of operands, and the buffer
        v_lshlrev_b32 v220, 4, v1
        s_mov_b32 s50, 0
        // this wave's share of a tile: pair w and, below four, pair w + 12 of the eight
        // key and eight value pairs; where each loads from and lands
        s_add_u32 s61, s48, 0
        s_and_b32 s55, s61, 7
        // a key pair's 32 bytes, a value pair's two transposed tiles of 256
        s_wait_alu 0xfffe
        s_lshl_b32 s66, s55, 5
        s_lshl_b32 s54, s55, 9
        s_cmp_ge_u32 s61, 8
        s_wait_alu 0xfffe
        s_cselect_b32 s66, s54, s66
        s_cselect_b32 s55, 4096, 0
        s_wait_alu 0xfffe
        s_add_u32 s56, s54, s55
        s_add_u32 s62, s48, 12
        s_and_b32 s55, s62, 7
        // a key pair's 32 bytes, a value pair's two transposed tiles of 256
        s_wait_alu 0xfffe
        s_lshl_b32 s67, s55, 5
        s_lshl_b32 s54, s55, 9
        s_cmp_ge_u32 s62, 8
        s_wait_alu 0xfffe
        s_cselect_b32 s67, s54, s67
        s_cselect_b32 s55, 4096, 0
        s_wait_alu 0xfffe
        s_add_u32 s57, s54, s55
        // the first tile's operands
        s_lshl_b32 s42, s27, 2
        s_load_dword s43, s[40:41], s42
        s_wait_kmcnt 0x0
        s_mul_i32 s43, s43, 8320
        s_mov_b32 s45, s43
        v_add_u32 v218, s43, v231
        v_add_u32 v219, s43, v232
        s_cmp_lt_u32 s61, 8
        s_cbranch_scc0 .Lvalue0first
        v_add_u32 v225, s66, v218
        global_load_dwordx4 v[208:211], v225, s[8:9]
        s_branch .Lissued0first
.Lvalue0first:
        v_add_u32 v225, s66, v219
        global_load_dwordx2 v[208:209], v225, s[10:11]
        global_load_dwordx2 v[210:211], v225, s[10:11] offset:256
.Lissued0first:
        s_cmp_lt_u32 s62, 16
        s_cbranch_scc0 .Lissued1first
        s_cmp_lt_u32 s62, 8
        s_cbranch_scc0 .Lvalue1first
        v_add_u32 v225, s67, v218
        global_load_dwordx4 v[212:215], v225, s[8:9]
        s_branch .Lissued1first
.Lvalue1first:
        v_add_u32 v225, s67, v219
        global_load_dwordx2 v[212:213], v225, s[10:11]
        global_load_dwordx2 v[214:215], v225, s[10:11] offset:256
.Lissued1first:
.Lkeytile:
        // this tile's scales through the scalar cache, arriving while the tile is staged
        s_add_u32 s46, s45, s52
        s_load_dwordx16 s[72:87], s[8:9], s46
        s_load_dwordx16 s[88:103], s[10:11], s46
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **Staged as they lie**: a pair's sixteen bytes a lane
        s_add_u32 s54, s56, s50
        s_wait_alu 0xfffe
        v_add_u32 v225, s54, v220
        ds_store_b128 v225, v[208:211]
.Lstaged0:
        s_cmp_lt_u32 s62, 16
        s_cbranch_scc0 .Lstaged1
        s_add_u32 s54, s57, s50
        s_wait_alu 0xfffe
        v_add_u32 v225, s54, v220
        ds_store_b128 v225, v[212:215]
.Lstaged1:
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the next tile, or this one again when it is the last
        s_add_u32 s59, s27, 1
        s_sub_u32 s55, s25, 1
        s_wait_alu 0xfffe
        s_min_u32 s59, s59, s55
        s_lshl_b32 s42, s59, 2
        s_load_dword s43, s[40:41], s42
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s43, s43, 8320
        s_wait_alu 0xfffe
        s_mov_b32 s45, s43
        v_add_u32 v218, s43, v231
        v_add_u32 v219, s43, v232
        s_cmp_lt_u32 s61, 8
        s_cbranch_scc0 .Lvalue0next
        v_add_u32 v225, s66, v218
        global_load_dwordx4 v[208:211], v225, s[8:9]
        s_branch .Lissued0next
.Lvalue0next:
        v_add_u32 v225, s66, v219
        global_load_dwordx2 v[208:209], v225, s[10:11]
        global_load_dwordx2 v[210:211], v225, s[10:11] offset:256
.Lissued0next:
        s_cmp_lt_u32 s62, 16
        s_cbranch_scc0 .Lissued1next
        s_cmp_lt_u32 s62, 8
        s_cbranch_scc0 .Lvalue1next
        v_add_u32 v225, s67, v218
        global_load_dwordx4 v[212:215], v225, s[8:9]
        s_branch .Lissued1next
.Lvalue1next:
        v_add_u32 v225, s67, v219
        global_load_dwordx2 v[212:213], v225, s[10:11]
        global_load_dwordx2 v[214:215], v225, s[10:11] offset:256
.Lissued1next:
        // the tile's buffer, which every operand read below addresses
        v_add_u32 v221, s50, v220
        ds_load_b128 v[176:179], v221 offset:0
        ds_load_b128 v[180:183], v221 offset:512
        ds_load_b128 v[184:187], v221 offset:1024
        ds_load_b128 v[188:191], v221 offset:1536
        ds_load_b128 v[192:195], v221 offset:2048
        ds_load_b128 v[196:199], v221 offset:2560
        ds_load_b128 v[200:203], v221 offset:3072
        ds_load_b128 v[204:207], v221 offset:3584
        // **2^G follows the tile's largest value scale** past 1.5 * 2^G, the accumulators
        // with it; a position past the chunk's last counts as zero (the scales arrived
        // with the table entry the next tile's issue waited for)
        s_add_u32 s55, s26, 15
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cbranch_scc1 .Lwhole
        s_add_u32 s55, s26, 0
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s88, s88, 0
        s_add_u32 s55, s26, 1
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s89, s89, 0
        s_add_u32 s55, s26, 2
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s90, s90, 0
        s_add_u32 s55, s26, 3
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s91, s91, 0
        s_add_u32 s55, s26, 4
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s92, s92, 0
        s_add_u32 s55, s26, 5
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s93, s93, 0
        s_add_u32 s55, s26, 6
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s94, s94, 0
        s_add_u32 s55, s26, 7
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s95, s95, 0
        s_add_u32 s55, s26, 8
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s96, s96, 0
        s_add_u32 s55, s26, 9
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s97, s97, 0
        s_add_u32 s55, s26, 10
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s98, s98, 0
        s_add_u32 s55, s26, 11
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s99, s99, 0
        s_add_u32 s55, s26, 12
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s100, s100, 0
        s_add_u32 s55, s26, 13
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s101, s101, 0
        s_add_u32 s55, s26, 14
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s102, s102, 0
        s_add_u32 s55, s26, 15
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s34
        s_cselect_b32 s103, s103, 0
.Lwhole:
        s_max_num_f32 s55, s88, s89
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s90
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s91
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s92
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s93
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s94
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s95
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s96
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s97
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s98
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s99
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s100
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s101
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s102
        s_wait_alu 0xfffe
        s_max_num_f32 s55, s55, s103
        s_wait_alu 0xfffe
        s_cmp_lt_f32 s36, s55
        s_cbranch_scc0 .Lscaled
        v_mov_b32 v225, s55
        v_frexp_exp_i32_f32 v226, v225
        v_sub_u32 v227, 0, v226
        v_ldexp_f32 v228, 1.0, v227
        v_ldexp_f32 v229, 0x3fc00000, v226
        v_ldexp_f32 v227, 1.0, v226
        s_wait_alu 0xf1ff
        v_mul_f32 v230, s37, v228
        v_mul_f32 v40, v40, v230
        v_mul_f32 v41, v41, v230
        v_mul_f32 v42, v42, v230
        v_mul_f32 v43, v43, v230
        v_mul_f32 v44, v44, v230
        v_mul_f32 v45, v45, v230
        v_mul_f32 v46, v46, v230
        v_mul_f32 v47, v47, v230
        v_mul_f32 v48, v48, v230
        v_mul_f32 v49, v49, v230
        v_mul_f32 v50, v50, v230
        v_mul_f32 v51, v51, v230
        v_mul_f32 v52, v52, v230
        v_mul_f32 v53, v53, v230
        v_mul_f32 v54, v54, v230
        v_mul_f32 v55, v55, v230
        v_mul_f32 v56, v56, v230
        v_mul_f32 v57, v57, v230
        v_mul_f32 v58, v58, v230
        v_mul_f32 v59, v59, v230
        v_mul_f32 v60, v60, v230
        v_mul_f32 v61, v61, v230
        v_mul_f32 v62, v62, v230
        v_mul_f32 v63, v63, v230
        v_mul_f32 v64, v64, v230
        v_mul_f32 v65, v65, v230
        v_mul_f32 v66, v66, v230
        v_mul_f32 v67, v67, v230
        v_mul_f32 v68, v68, v230
        v_mul_f32 v69, v69, v230
        v_mul_f32 v70, v70, v230
        v_mul_f32 v71, v71, v230
        v_mul_f32 v72, v72, v230
        v_mul_f32 v73, v73, v230
        v_mul_f32 v74, v74, v230
        v_mul_f32 v75, v75, v230
        v_mul_f32 v76, v76, v230
        v_mul_f32 v77, v77, v230
        v_mul_f32 v78, v78, v230
        v_mul_f32 v79, v79, v230
        v_mul_f32 v80, v80, v230
        v_mul_f32 v81, v81, v230
        v_mul_f32 v82, v82, v230
        v_mul_f32 v83, v83, v230
        v_mul_f32 v84, v84, v230
        v_mul_f32 v85, v85, v230
        v_mul_f32 v86, v86, v230
        v_mul_f32 v87, v87, v230
        v_mul_f32 v88, v88, v230
        v_mul_f32 v89, v89, v230
        v_mul_f32 v90, v90, v230
        v_mul_f32 v91, v91, v230
        v_mul_f32 v92, v92, v230
        v_mul_f32 v93, v93, v230
        v_mul_f32 v94, v94, v230
        v_mul_f32 v95, v95, v230
        v_mul_f32 v96, v96, v230
        v_mul_f32 v97, v97, v230
        v_mul_f32 v98, v98, v230
        v_mul_f32 v99, v99, v230
        v_mul_f32 v100, v100, v230
        v_mul_f32 v101, v101, v230
        v_mul_f32 v102, v102, v230
        v_mul_f32 v103, v103, v230
        v_mul_f32 v104, v104, v230
        v_mul_f32 v105, v105, v230
        v_mul_f32 v106, v106, v230
        v_mul_f32 v107, v107, v230
        v_mul_f32 v108, v108, v230
        v_mul_f32 v109, v109, v230
        v_mul_f32 v110, v110, v230
        v_mul_f32 v111, v111, v230
        v_mul_f32 v112, v112, v230
        v_mul_f32 v113, v113, v230
        v_mul_f32 v114, v114, v230
        v_mul_f32 v115, v115, v230
        v_mul_f32 v116, v116, v230
        v_mul_f32 v117, v117, v230
        v_mul_f32 v118, v118, v230
        v_mul_f32 v119, v119, v230
        v_mul_f32 v120, v120, v230
        v_mul_f32 v121, v121, v230
        v_mul_f32 v122, v122, v230
        v_mul_f32 v123, v123, v230
        v_mul_f32 v124, v124, v230
        v_mul_f32 v125, v125, v230
        v_mul_f32 v126, v126, v230
        v_mul_f32 v127, v127, v230
        v_mul_f32 v128, v128, v230
        v_mul_f32 v129, v129, v230
        v_mul_f32 v130, v130, v230
        v_mul_f32 v131, v131, v230
        v_mul_f32 v132, v132, v230
        v_mul_f32 v133, v133, v230
        v_mul_f32 v134, v134, v230
        v_mul_f32 v135, v135, v230
        v_mul_f32 v136, v136, v230
        v_mul_f32 v137, v137, v230
        v_mul_f32 v138, v138, v230
        v_mul_f32 v139, v139, v230
        v_mul_f32 v140, v140, v230
        v_mul_f32 v141, v141, v230
        v_mul_f32 v142, v142, v230
        v_mul_f32 v143, v143, v230
        v_mul_f32 v144, v144, v230
        v_mul_f32 v145, v145, v230
        v_mul_f32 v146, v146, v230
        v_mul_f32 v147, v147, v230
        v_mul_f32 v148, v148, v230
        v_mul_f32 v149, v149, v230
        v_mul_f32 v150, v150, v230
        v_mul_f32 v151, v151, v230
        v_mul_f32 v152, v152, v230
        v_mul_f32 v153, v153, v230
        v_mul_f32 v154, v154, v230
        v_mul_f32 v155, v155, v230
        v_mul_f32 v156, v156, v230
        v_mul_f32 v157, v157, v230
        v_mul_f32 v158, v158, v230
        v_mul_f32 v159, v159, v230
        v_mul_f32 v160, v160, v230
        v_mul_f32 v161, v161, v230
        v_mul_f32 v162, v162, v230
        v_mul_f32 v163, v163, v230
        v_mul_f32 v164, v164, v230
        v_mul_f32 v165, v165, v230
        v_mul_f32 v166, v166, v230
        v_mul_f32 v167, v167, v230
        v_readfirstlane_b32 s35, v228
        v_readfirstlane_b32 s36, v229
        v_readfirstlane_b32 s37, v227
        s_nop 4
.Lscaled:
        // the value scales over 2^G
        s_mul_f32 s88, s88, s35
        s_mul_f32 s89, s89, s35
        s_mul_f32 s90, s90, s35
        s_mul_f32 s91, s91, s35
        s_mul_f32 s92, s92, s35
        s_mul_f32 s93, s93, s35
        s_mul_f32 s94, s94, s35
        s_mul_f32 s95, s95, s35
        s_mul_f32 s96, s96, s35
        s_mul_f32 s97, s97, s35
        s_mul_f32 s98, s98, s35
        s_mul_f32 s99, s99, s35
        s_mul_f32 s100, s100, s35
        s_mul_f32 s101, s101, s35
        s_mul_f32 s102, s102, s35
        s_mul_f32 s103, s103, s35
        v_mov_b32 v168, 0
        v_mov_b32 v169, 0
        v_mov_b32 v170, 0
        v_mov_b32 v171, 0
        v_mov_b32 v172, 0
        v_mov_b32 v173, 0
        v_mov_b32 v174, 0
        v_mov_b32 v175, 0
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[176:177], v[8:9], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[178:179], v[10:11], v[168:175]
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[180:181], v[12:13], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[182:183], v[14:15], v[168:175]
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[184:185], v[16:17], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[186:187], v[18:19], v[168:175]
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[188:189], v[20:21], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[190:191], v[22:23], v[168:175]
        s_wait_dscnt 0x3
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[192:193], v[24:25], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[194:195], v[26:27], v[168:175]
        s_wait_dscnt 0x2
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[196:197], v[28:29], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[198:199], v[30:31], v[168:175]
        s_wait_dscnt 0x1
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[200:201], v[32:33], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[202:203], v[34:35], v[168:175]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[204:205], v[36:37], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[206:207], v[38:39], v[168:175]
        // **Each score times its key's scale**, less the running maximum: the exponent of
        // the weight; lanes 0-15 hold keys 0-7 of the tile, lanes 16-31 keys 8-15
        s_mov_b32 exec_lo, 0xffff
        v_fma_f32 v168, v168, s72, v233
        v_fma_f32 v169, v169, s73, v233
        v_fma_f32 v170, v170, s74, v233
        v_fma_f32 v171, v171, s75, v233
        v_fma_f32 v172, v172, s76, v233
        v_fma_f32 v173, v173, s77, v233
        v_fma_f32 v174, v174, s78, v233
        v_fma_f32 v175, v175, s79, v233
        s_mov_b32 exec_lo, 0xffff0000
        v_fma_f32 v168, v168, s80, v233
        v_fma_f32 v169, v169, s81, v233
        v_fma_f32 v170, v170, s82, v233
        v_fma_f32 v171, v171, s83, v233
        v_fma_f32 v172, v172, s84, v233
        v_fma_f32 v173, v173, s85, v233
        v_fma_f32 v174, v174, s86, v233
        v_fma_f32 v175, v175, s87, v233
        s_mov_b32 exec_lo, -1
        // **The causal mask on the diagonal tile only**: a tile whose last key is at or
        // before the workgroup's first query is seen whole by every row
        s_add_u32 s55, s26, 15
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s24
        s_cbranch_scc1 .Lseen
        v_add_u32 v225, s26, v222
        v_add_u32 v226, 0, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v168, v224, v168, vcc_lo
        v_add_u32 v226, 1, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v169, v224, v169, vcc_lo
        v_add_u32 v226, 2, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v170, v224, v170, vcc_lo
        v_add_u32 v226, 3, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v171, v224, v171, vcc_lo
        v_add_u32 v226, 4, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v172, v224, v172, vcc_lo
        v_add_u32 v226, 5, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v173, v224, v173, vcc_lo
        v_add_u32 v226, 6, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v174, v224, v174, vcc_lo
        v_add_u32 v226, 7, v225
        v_cmp_le_u32_e32 vcc_lo, v226, v223
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v175, v224, v175, vcc_lo
.Lseen:
        // this lane's half of the tile's row maximum, over the running one
        v_max3_f32 v225, v168, v169, v170
        v_max3_f32 v225, v225, v171, v172
        v_max3_f32 v225, v225, v173, v174
        v_max_f32 v225, v225, v175
        // the value operands load while the softmax runs: the key operands are read
        ds_load_b128 v[176:179], v221 offset:4096
        ds_load_b128 v[180:183], v221 offset:4608
        ds_load_b128 v[184:187], v221 offset:5120
        ds_load_b128 v[188:191], v221 offset:5632
        ds_load_b128 v[192:195], v221 offset:6144
        ds_load_b128 v[196:199], v221 offset:6656
        ds_load_b128 v[200:203], v221 offset:7168
        ds_load_b128 v[204:207], v221 offset:7680
        // **The maximum moves only past eight binades**, so a weight stays below 2^8; no
        // half of the wave past them is no row past them, and the first tile always moves it
        v_cmp_lt_f32_e32 vcc_lo, 0x41000000, v225
        s_cmp_eq_u32 s27, 0
        s_cselect_b32 vcc_lo, exec_lo, vcc_lo
        s_wait_alu 0xfffe
        s_cbranch_vccz .Lkept
        v_permlanex16_b32 v226, v225, s28, s29
        v_max_f32 v225, v225, v226
        v_cmp_lt_f32_e32 vcc_lo, 0x41000000, v225
        s_cselect_b32 vcc_lo, exec_lo, vcc_lo
        // how far each row's maximum moves: its tile maximum or nothing
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v227, 0, v225, vcc_lo
        v_add_f32 v216, v216, v227
        v_sub_f32 v233, 0, v216
        // the factor, held finite where the first tile scales nothing but zeros
        v_sub_f32 v228, 0, v227
        v_min_f32 v228, 0x42800000, v228
        v_exp_f32 v228, v228
        v_mul_f32 v217, v217, v228
        v_sub_f32 v168, v168, v227
        v_sub_f32 v169, v169, v227
        v_sub_f32 v170, v170, v227
        v_sub_f32 v171, v171, v227
        v_sub_f32 v172, v172, v227
        v_sub_f32 v173, v173, v227
        v_sub_f32 v174, v174, v227
        v_sub_f32 v175, v175, v227
        v_mul_f32 v40, v40, v228
        v_mul_f32 v41, v41, v228
        v_mul_f32 v42, v42, v228
        v_mul_f32 v43, v43, v228
        v_mul_f32 v44, v44, v228
        v_mul_f32 v45, v45, v228
        v_mul_f32 v46, v46, v228
        v_mul_f32 v47, v47, v228
        v_mul_f32 v48, v48, v228
        v_mul_f32 v49, v49, v228
        v_mul_f32 v50, v50, v228
        v_mul_f32 v51, v51, v228
        v_mul_f32 v52, v52, v228
        v_mul_f32 v53, v53, v228
        v_mul_f32 v54, v54, v228
        v_mul_f32 v55, v55, v228
        v_mul_f32 v56, v56, v228
        v_mul_f32 v57, v57, v228
        v_mul_f32 v58, v58, v228
        v_mul_f32 v59, v59, v228
        v_mul_f32 v60, v60, v228
        v_mul_f32 v61, v61, v228
        v_mul_f32 v62, v62, v228
        v_mul_f32 v63, v63, v228
        v_mul_f32 v64, v64, v228
        v_mul_f32 v65, v65, v228
        v_mul_f32 v66, v66, v228
        v_mul_f32 v67, v67, v228
        v_mul_f32 v68, v68, v228
        v_mul_f32 v69, v69, v228
        v_mul_f32 v70, v70, v228
        v_mul_f32 v71, v71, v228
        v_mul_f32 v72, v72, v228
        v_mul_f32 v73, v73, v228
        v_mul_f32 v74, v74, v228
        v_mul_f32 v75, v75, v228
        v_mul_f32 v76, v76, v228
        v_mul_f32 v77, v77, v228
        v_mul_f32 v78, v78, v228
        v_mul_f32 v79, v79, v228
        v_mul_f32 v80, v80, v228
        v_mul_f32 v81, v81, v228
        v_mul_f32 v82, v82, v228
        v_mul_f32 v83, v83, v228
        v_mul_f32 v84, v84, v228
        v_mul_f32 v85, v85, v228
        v_mul_f32 v86, v86, v228
        v_mul_f32 v87, v87, v228
        v_mul_f32 v88, v88, v228
        v_mul_f32 v89, v89, v228
        v_mul_f32 v90, v90, v228
        v_mul_f32 v91, v91, v228
        v_mul_f32 v92, v92, v228
        v_mul_f32 v93, v93, v228
        v_mul_f32 v94, v94, v228
        v_mul_f32 v95, v95, v228
        v_mul_f32 v96, v96, v228
        v_mul_f32 v97, v97, v228
        v_mul_f32 v98, v98, v228
        v_mul_f32 v99, v99, v228
        v_mul_f32 v100, v100, v228
        v_mul_f32 v101, v101, v228
        v_mul_f32 v102, v102, v228
        v_mul_f32 v103, v103, v228
        v_mul_f32 v104, v104, v228
        v_mul_f32 v105, v105, v228
        v_mul_f32 v106, v106, v228
        v_mul_f32 v107, v107, v228
        v_mul_f32 v108, v108, v228
        v_mul_f32 v109, v109, v228
        v_mul_f32 v110, v110, v228
        v_mul_f32 v111, v111, v228
        v_mul_f32 v112, v112, v228
        v_mul_f32 v113, v113, v228
        v_mul_f32 v114, v114, v228
        v_mul_f32 v115, v115, v228
        v_mul_f32 v116, v116, v228
        v_mul_f32 v117, v117, v228
        v_mul_f32 v118, v118, v228
        v_mul_f32 v119, v119, v228
        v_mul_f32 v120, v120, v228
        v_mul_f32 v121, v121, v228
        v_mul_f32 v122, v122, v228
        v_mul_f32 v123, v123, v228
        v_mul_f32 v124, v124, v228
        v_mul_f32 v125, v125, v228
        v_mul_f32 v126, v126, v228
        v_mul_f32 v127, v127, v228
        v_mul_f32 v128, v128, v228
        v_mul_f32 v129, v129, v228
        v_mul_f32 v130, v130, v228
        v_mul_f32 v131, v131, v228
        v_mul_f32 v132, v132, v228
        v_mul_f32 v133, v133, v228
        v_mul_f32 v134, v134, v228
        v_mul_f32 v135, v135, v228
        v_mul_f32 v136, v136, v228
        v_mul_f32 v137, v137, v228
        v_mul_f32 v138, v138, v228
        v_mul_f32 v139, v139, v228
        v_mul_f32 v140, v140, v228
        v_mul_f32 v141, v141, v228
        v_mul_f32 v142, v142, v228
        v_mul_f32 v143, v143, v228
        v_mul_f32 v144, v144, v228
        v_mul_f32 v145, v145, v228
        v_mul_f32 v146, v146, v228
        v_mul_f32 v147, v147, v228
        v_mul_f32 v148, v148, v228
        v_mul_f32 v149, v149, v228
        v_mul_f32 v150, v150, v228
        v_mul_f32 v151, v151, v228
        v_mul_f32 v152, v152, v228
        v_mul_f32 v153, v153, v228
        v_mul_f32 v154, v154, v228
        v_mul_f32 v155, v155, v228
        v_mul_f32 v156, v156, v228
        v_mul_f32 v157, v157, v228
        v_mul_f32 v158, v158, v228
        v_mul_f32 v159, v159, v228
        v_mul_f32 v160, v160, v228
        v_mul_f32 v161, v161, v228
        v_mul_f32 v162, v162, v228
        v_mul_f32 v163, v163, v228
        v_mul_f32 v164, v164, v228
        v_mul_f32 v165, v165, v228
        v_mul_f32 v166, v166, v228
        v_mul_f32 v167, v167, v228
.Lkept:
        v_exp_f32 v168, v168
        v_exp_f32 v169, v169
        v_exp_f32 v170, v170
        v_exp_f32 v171, v171
        v_exp_f32 v172, v172
        v_exp_f32 v173, v173
        v_exp_f32 v174, v174
        v_exp_f32 v175, v175
        // this lane's half of the denominator; the halves meet once, after the walk
        v_add_f32 v217, v217, v168
        v_add_f32 v217, v217, v169
        v_add_f32 v217, v217, v170
        v_add_f32 v217, v217, v171
        v_add_f32 v217, v217, v172
        v_add_f32 v217, v217, v173
        v_add_f32 v217, v217, v174
        v_add_f32 v217, v217, v175
        // each weight times its value's scale over 2^G, narrowed where it sits: keys 8h..
        // of the lane's query, in order
        s_mov_b32 exec_lo, 0xffff
        v_mul_f32_e64 v168, v168, s88
        v_mul_f32_e64 v169, v169, s89
        v_mul_f32_e64 v170, v170, s90
        v_mul_f32_e64 v171, v171, s91
        v_mul_f32_e64 v172, v172, s92
        v_mul_f32_e64 v173, v173, s93
        v_mul_f32_e64 v174, v174, s94
        v_mul_f32_e64 v175, v175, s95
        s_mov_b32 exec_lo, 0xffff0000
        v_mul_f32_e64 v168, v168, s96
        v_mul_f32_e64 v169, v169, s97
        v_mul_f32_e64 v170, v170, s98
        v_mul_f32_e64 v171, v171, s99
        v_mul_f32_e64 v172, v172, s100
        v_mul_f32_e64 v173, v173, s101
        v_mul_f32_e64 v174, v174, s102
        v_mul_f32_e64 v175, v175, s103
        s_mov_b32 exec_lo, -1
        v_cvt_pk_fp8_f32 v168, v168, v169
        v_cvt_pk_fp8_f32 v168, v170, v171 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v169, v172, v173
        v_cvt_pk_fp8_f32 v169, v174, v175 op_sel:[0,0,1]
        s_wait_dscnt 0x7
        v_wmma_f32_16x16x16_fp8_fp8 v[40:47], v[176:177], v[168:169], v[40:47]
        v_wmma_f32_16x16x16_fp8_fp8 v[48:55], v[178:179], v[168:169], v[48:55]
        s_wait_dscnt 0x6
        v_wmma_f32_16x16x16_fp8_fp8 v[56:63], v[180:181], v[168:169], v[56:63]
        v_wmma_f32_16x16x16_fp8_fp8 v[64:71], v[182:183], v[168:169], v[64:71]
        s_wait_dscnt 0x5
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[184:185], v[168:169], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[186:187], v[168:169], v[80:87]
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[188:189], v[168:169], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[190:191], v[168:169], v[96:103]
        s_wait_dscnt 0x3
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[192:193], v[168:169], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[194:195], v[168:169], v[112:119]
        s_wait_dscnt 0x2
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[196:197], v[168:169], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[198:199], v[168:169], v[128:135]
        s_wait_dscnt 0x1
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[200:201], v[168:169], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[202:203], v[168:169], v[144:151]
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[204:205], v[168:169], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[206:207], v[168:169], v[160:167]
        s_xor_b32 s50, s50, 8192
        s_add_u32 s26, s26, 16
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
        // the output transposed back by the address rather than by a shuffle, times 2^G
        v_permlanex16_b32 v225, v217, s28, s29
        v_add_f32 v217, v217, v225
        v_rcp_f32 v225, v217
        s_wait_alu 0xf1ff
        v_mul_f32 v225, s37, v225
        v_mul_f32 v40, v40, v225
        v_mul_f32 v41, v41, v225
        v_mul_f32 v42, v42, v225
        v_mul_f32 v43, v43, v225
        v_mul_f32 v44, v44, v225
        v_mul_f32 v45, v45, v225
        v_mul_f32 v46, v46, v225
        v_mul_f32 v47, v47, v225
        v_mul_f32 v48, v48, v225
        v_mul_f32 v49, v49, v225
        v_mul_f32 v50, v50, v225
        v_mul_f32 v51, v51, v225
        v_mul_f32 v52, v52, v225
        v_mul_f32 v53, v53, v225
        v_mul_f32 v54, v54, v225
        v_mul_f32 v55, v55, v225
        v_mul_f32 v56, v56, v225
        v_mul_f32 v57, v57, v225
        v_mul_f32 v58, v58, v225
        v_mul_f32 v59, v59, v225
        v_mul_f32 v60, v60, v225
        v_mul_f32 v61, v61, v225
        v_mul_f32 v62, v62, v225
        v_mul_f32 v63, v63, v225
        v_mul_f32 v64, v64, v225
        v_mul_f32 v65, v65, v225
        v_mul_f32 v66, v66, v225
        v_mul_f32 v67, v67, v225
        v_mul_f32 v68, v68, v225
        v_mul_f32 v69, v69, v225
        v_mul_f32 v70, v70, v225
        v_mul_f32 v71, v71, v225
        v_mul_f32 v72, v72, v225
        v_mul_f32 v73, v73, v225
        v_mul_f32 v74, v74, v225
        v_mul_f32 v75, v75, v225
        v_mul_f32 v76, v76, v225
        v_mul_f32 v77, v77, v225
        v_mul_f32 v78, v78, v225
        v_mul_f32 v79, v79, v225
        v_mul_f32 v80, v80, v225
        v_mul_f32 v81, v81, v225
        v_mul_f32 v82, v82, v225
        v_mul_f32 v83, v83, v225
        v_mul_f32 v84, v84, v225
        v_mul_f32 v85, v85, v225
        v_mul_f32 v86, v86, v225
        v_mul_f32 v87, v87, v225
        v_mul_f32 v88, v88, v225
        v_mul_f32 v89, v89, v225
        v_mul_f32 v90, v90, v225
        v_mul_f32 v91, v91, v225
        v_mul_f32 v92, v92, v225
        v_mul_f32 v93, v93, v225
        v_mul_f32 v94, v94, v225
        v_mul_f32 v95, v95, v225
        v_mul_f32 v96, v96, v225
        v_mul_f32 v97, v97, v225
        v_mul_f32 v98, v98, v225
        v_mul_f32 v99, v99, v225
        v_mul_f32 v100, v100, v225
        v_mul_f32 v101, v101, v225
        v_mul_f32 v102, v102, v225
        v_mul_f32 v103, v103, v225
        v_mul_f32 v104, v104, v225
        v_mul_f32 v105, v105, v225
        v_mul_f32 v106, v106, v225
        v_mul_f32 v107, v107, v225
        v_mul_f32 v108, v108, v225
        v_mul_f32 v109, v109, v225
        v_mul_f32 v110, v110, v225
        v_mul_f32 v111, v111, v225
        v_mul_f32 v112, v112, v225
        v_mul_f32 v113, v113, v225
        v_mul_f32 v114, v114, v225
        v_mul_f32 v115, v115, v225
        v_mul_f32 v116, v116, v225
        v_mul_f32 v117, v117, v225
        v_mul_f32 v118, v118, v225
        v_mul_f32 v119, v119, v225
        v_mul_f32 v120, v120, v225
        v_mul_f32 v121, v121, v225
        v_mul_f32 v122, v122, v225
        v_mul_f32 v123, v123, v225
        v_mul_f32 v124, v124, v225
        v_mul_f32 v125, v125, v225
        v_mul_f32 v126, v126, v225
        v_mul_f32 v127, v127, v225
        v_mul_f32 v128, v128, v225
        v_mul_f32 v129, v129, v225
        v_mul_f32 v130, v130, v225
        v_mul_f32 v131, v131, v225
        v_mul_f32 v132, v132, v225
        v_mul_f32 v133, v133, v225
        v_mul_f32 v134, v134, v225
        v_mul_f32 v135, v135, v225
        v_mul_f32 v136, v136, v225
        v_mul_f32 v137, v137, v225
        v_mul_f32 v138, v138, v225
        v_mul_f32 v139, v139, v225
        v_mul_f32 v140, v140, v225
        v_mul_f32 v141, v141, v225
        v_mul_f32 v142, v142, v225
        v_mul_f32 v143, v143, v225
        v_mul_f32 v144, v144, v225
        v_mul_f32 v145, v145, v225
        v_mul_f32 v146, v146, v225
        v_mul_f32 v147, v147, v225
        v_mul_f32 v148, v148, v225
        v_mul_f32 v149, v149, v225
        v_mul_f32 v150, v150, v225
        v_mul_f32 v151, v151, v225
        v_mul_f32 v152, v152, v225
        v_mul_f32 v153, v153, v225
        v_mul_f32 v154, v154, v225
        v_mul_f32 v155, v155, v225
        v_mul_f32 v156, v156, v225
        v_mul_f32 v157, v157, v225
        v_mul_f32 v158, v158, v225
        v_mul_f32 v159, v159, v225
        v_mul_f32 v160, v160, v225
        v_mul_f32 v161, v161, v225
        v_mul_f32 v162, v162, v225
        v_mul_f32 v163, v163, v225
        v_mul_f32 v164, v164, v225
        v_mul_f32 v165, v165, v225
        v_mul_f32 v166, v166, v225
        v_mul_f32 v167, v167, v225
        // a row past the last token of the chunk is computed and not stored
        v_add_u32 v225, s21, v2
        v_cmp_gt_u32_e32 vcc_lo, s16, v225
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        v_mul_u32_u24 v220, 3072, v225
        v_add_u32 v220, s23, v220
        v_lshlrev_b32 v225, 3, v3
        v_add_u32 v220, v225, v220
        v_lshlrev_b32 v220, 2, v220
        global_store_dwordx4 v220, v[40:43], s[4:5] offset:0
        global_store_dwordx4 v220, v[44:47], s[4:5] offset:16
        global_store_dwordx4 v220, v[48:51], s[4:5] offset:64
        global_store_dwordx4 v220, v[52:55], s[4:5] offset:80
        global_store_dwordx4 v220, v[56:59], s[4:5] offset:128
        global_store_dwordx4 v220, v[60:63], s[4:5] offset:144
        global_store_dwordx4 v220, v[64:67], s[4:5] offset:192
        global_store_dwordx4 v220, v[68:71], s[4:5] offset:208
        global_store_dwordx4 v220, v[72:75], s[4:5] offset:256
        global_store_dwordx4 v220, v[76:79], s[4:5] offset:272
        global_store_dwordx4 v220, v[80:83], s[4:5] offset:320
        global_store_dwordx4 v220, v[84:87], s[4:5] offset:336
        global_store_dwordx4 v220, v[88:91], s[4:5] offset:384
        global_store_dwordx4 v220, v[92:95], s[4:5] offset:400
        global_store_dwordx4 v220, v[96:99], s[4:5] offset:448
        global_store_dwordx4 v220, v[100:103], s[4:5] offset:464
        global_store_dwordx4 v220, v[104:107], s[4:5] offset:512
        global_store_dwordx4 v220, v[108:111], s[4:5] offset:528
        global_store_dwordx4 v220, v[112:115], s[4:5] offset:576
        global_store_dwordx4 v220, v[116:119], s[4:5] offset:592
        global_store_dwordx4 v220, v[120:123], s[4:5] offset:640
        global_store_dwordx4 v220, v[124:127], s[4:5] offset:656
        global_store_dwordx4 v220, v[128:131], s[4:5] offset:704
        global_store_dwordx4 v220, v[132:135], s[4:5] offset:720
        global_store_dwordx4 v220, v[136:139], s[4:5] offset:768
        global_store_dwordx4 v220, v[140:143], s[4:5] offset:784
        global_store_dwordx4 v220, v[144:147], s[4:5] offset:832
        global_store_dwordx4 v220, v[148:151], s[4:5] offset:848
        global_store_dwordx4 v220, v[152:155], s[4:5] offset:896
        global_store_dwordx4 v220, v[156:159], s[4:5] offset:912
        global_store_dwordx4 v220, v[160:163], s[4:5] offset:960
        global_store_dwordx4 v220, v[164:167], s[4:5] offset:976
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
