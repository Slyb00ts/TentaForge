// =============================================================================
// File: attention_flash_fp8_h12_gfx1201_v1.s
// Description: Project-owned gfx1201 lossy prompt attention (TF-P02-095 S18, W4A8 mode only): causal grouped-query attention over heads of 256, one card's twelve heads over two key heads on a tensor-parallel pair, a half-precision block-tabled cache, both products on v_wmma_f32_16x16x16_fp8_fp8. The query is narrowed to E4M3 once with the score scale and log2(e) folded in, each sixteen-key tile is narrowed to E4M3 once in the group segment for the twelve waves of a key head's two tiles of queries, the causal mask runs on the diagonal tile only and the running maximum moves only when a row grows by more than eight binades, so the softmax weights narrow to E4M3 below 2^8.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_fp8_h12_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] query, s[8:9] key cache, s[10:11] value cache, s14 the
        // chunk's first position, s18 the layer's first element, s16 tokens in the chunk,
        // s[40:41] the seat's row of the block table
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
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
        s_mul_i32 s22, s31, 256
        s_add_u32 s22, s18, s22
        s_mul_i32 s23, s20, 256
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v226, 3, v3
        v_add_u32 v227, s21, v2
        v_add_u32 v227, s14, v227
        v_mov_b32 v228, 0xf149f2ca
        // E4M3's largest finite magnitude: every narrowed operand is clamped to it first,
        // since the conversion answers NaN past it and a masked key's NaN value poisons
        // its row (0 times NaN)
        s_mov_b32 s70, 0x43e00000
        s_mov_b32 s71, 0xc3e00000
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // rows past the chunk's last token read its last row and are not stored
        s_sub_u32 s17, s16, 1
        v_add_u32 v229, s21, v2
        v_min_u32 v230, s17, v229
        v_mul_u32_u24 v229, 3072, v230
        v_add_u32 v229, s23, v229
        v_lshlrev_b32 v230, 3, v3
        v_add_u32 v229, v230, v229
        v_lshlrev_b32 v229, 2, v229
        // **The query, narrowed once**: eight single-precision elements a dimension tile,
        // times the score scale and log2(e), into two registers of E4M3 codes
        global_load_dwordx4 v[176:179], v229, s[6:7] offset:0
        global_load_dwordx4 v[180:183], v229, s[6:7] offset:16
        global_load_dwordx4 v[184:187], v229, s[6:7] offset:64
        global_load_dwordx4 v[188:191], v229, s[6:7] offset:80
        global_load_dwordx4 v[192:195], v229, s[6:7] offset:128
        global_load_dwordx4 v[196:199], v229, s[6:7] offset:144
        global_load_dwordx4 v[200:203], v229, s[6:7] offset:192
        global_load_dwordx4 v[204:207], v229, s[6:7] offset:208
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
        global_load_dwordx4 v[176:179], v229, s[6:7] offset:256
        global_load_dwordx4 v[180:183], v229, s[6:7] offset:272
        global_load_dwordx4 v[184:187], v229, s[6:7] offset:320
        global_load_dwordx4 v[188:191], v229, s[6:7] offset:336
        global_load_dwordx4 v[192:195], v229, s[6:7] offset:384
        global_load_dwordx4 v[196:199], v229, s[6:7] offset:400
        global_load_dwordx4 v[200:203], v229, s[6:7] offset:448
        global_load_dwordx4 v[204:207], v229, s[6:7] offset:464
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
        global_load_dwordx4 v[176:179], v229, s[6:7] offset:512
        global_load_dwordx4 v[180:183], v229, s[6:7] offset:528
        global_load_dwordx4 v[184:187], v229, s[6:7] offset:576
        global_load_dwordx4 v[188:191], v229, s[6:7] offset:592
        global_load_dwordx4 v[192:195], v229, s[6:7] offset:640
        global_load_dwordx4 v[196:199], v229, s[6:7] offset:656
        global_load_dwordx4 v[200:203], v229, s[6:7] offset:704
        global_load_dwordx4 v[204:207], v229, s[6:7] offset:720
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
        global_load_dwordx4 v[176:179], v229, s[6:7] offset:768
        global_load_dwordx4 v[180:183], v229, s[6:7] offset:784
        global_load_dwordx4 v[184:187], v229, s[6:7] offset:832
        global_load_dwordx4 v[188:191], v229, s[6:7] offset:848
        global_load_dwordx4 v[192:195], v229, s[6:7] offset:896
        global_load_dwordx4 v[196:199], v229, s[6:7] offset:912
        global_load_dwordx4 v[200:203], v229, s[6:7] offset:960
        global_load_dwordx4 v[204:207], v229, s[6:7] offset:976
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
        // key operand address, the lane's part: key c, dimensions 8h.. of a tile
        v_mul_u32_u24 v235, 512, v2
        v_add_u32 v235, s22, v235
        v_lshlrev_b32 v229, 3, v3
        v_add_u32 v235, v229, v235
        v_lshlrev_b32 v235, 1, v235
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and dimension 8*((D/8) mod 2)
        v_lshrrev_b32 v229, 4, v1
        v_lshlrev_b32 v229, 3, v229
        v_and_b32 v230, 7, v1
        v_add_u32 v229, v230, v229
        v_mul_u32_u24 v236, 512, v229
        v_add_u32 v236, s22, v236
        v_lshrrev_b32 v229, 3, v1
        v_and_b32 v229, 1, v229
        v_lshlrev_b32 v229, 3, v229
        v_add_u32 v236, v229, v236
        v_lshlrev_b32 v236, 1, v236
        // the first tile sets the running maximum whatever it starts at
        v_mov_b32 v220, 0
        v_mov_b32 v237, 0
        v_mov_b32 v221, 0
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
        s_min_u32 s25, s25, s55
        s_lshr_b32 s25, s25, 4
        s_add_u32 s25, s25, 1
        s_mov_b32 s26, 0
        s_mov_b32 s27, 0
        // this lane's sixteen bytes of every staged pair of operands, and the buffer
        v_lshlrev_b32 v224, 4, v1
        s_mov_b32 s50, 0
        // this wave's share of a tile: operands w, w + 12 and, below eight, w + 24 of the
        // sixteen key and sixteen value operands; where each loads from and lands
        s_add_u32 s61, s48, 0
        s_and_b32 s55, s61, 15
        s_lshl_b32 s66, s55, 5
        s_lshr_b32 s54, s55, 1
        s_lshl_b32 s54, s54, 9
        s_and_b32 s55, s55, 1
        s_lshl_b32 s55, s55, 3
        s_add_u32 s56, s54, s55
        s_cmp_ge_u32 s61, 16
        s_cselect_b32 s54, 4096, 0
        s_add_u32 s56, s56, s54
        s_add_u32 s62, s48, 12
        s_and_b32 s55, s62, 15
        s_lshl_b32 s67, s55, 5
        s_lshr_b32 s54, s55, 1
        s_lshl_b32 s54, s54, 9
        s_and_b32 s55, s55, 1
        s_lshl_b32 s55, s55, 3
        s_add_u32 s57, s54, s55
        s_cmp_ge_u32 s62, 16
        s_cselect_b32 s54, 4096, 0
        s_add_u32 s57, s57, s54
        s_add_u32 s63, s48, 24
        s_and_b32 s55, s63, 15
        s_lshl_b32 s68, s55, 5
        s_lshr_b32 s54, s55, 1
        s_lshl_b32 s54, s54, 9
        s_and_b32 s55, s55, 1
        s_lshl_b32 s55, s55, 3
        s_add_u32 s58, s54, s55
        s_cmp_ge_u32 s63, 16
        s_cselect_b32 s54, 4096, 0
        s_add_u32 s58, s58, s54
        // the first tile's operands
        s_lshl_b32 s42, s27, 2
        s_load_dword s43, s[40:41], s42
        s_wait_kmcnt 0x0
        s_lshl_b32 s43, s43, 14
        v_add_u32 v222, s43, v235
        v_add_u32 v223, s43, v236
        s_cmp_lt_u32 s61, 16
        s_cbranch_scc0 .Lvalue0first
        v_add_u32 v229, s66, v222
        global_load_dwordx4 v[208:211], v229, s[8:9]
        s_branch .Lissued0first
.Lvalue0first:
        v_add_u32 v229, s66, v223
        global_load_tr_b128 v[208:211], v229, s[10:11]
.Lissued0first:
        s_cmp_lt_u32 s62, 16
        s_cbranch_scc0 .Lvalue1first
        v_add_u32 v229, s67, v222
        global_load_dwordx4 v[212:215], v229, s[8:9]
        s_branch .Lissued1first
.Lvalue1first:
        v_add_u32 v229, s67, v223
        global_load_tr_b128 v[212:215], v229, s[10:11]
.Lissued1first:
        s_cmp_lt_u32 s63, 32
        s_cbranch_scc0 .Lissued2first
        s_cmp_lt_u32 s63, 16
        s_cbranch_scc0 .Lvalue2first
        v_add_u32 v229, s68, v222
        global_load_dwordx4 v[216:219], v229, s[8:9]
        s_branch .Lissued2first
.Lvalue2first:
        v_add_u32 v229, s68, v223
        global_load_tr_b128 v[216:219], v229, s[10:11]
.Lissued2first:
.Lkeytile:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **Narrowed once for the group**: eight halves an operand into two registers of
        // E4M3 codes, element order kept, so the operand's layout is the wide one's
        v_cvt_f32_f16_e64 v176, v208
        v_fma_mix_f32 v177, v208, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v178, v209
        v_fma_mix_f32 v179, v209, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v180, v210
        v_fma_mix_f32 v181, v210, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v182, v211
        v_fma_mix_f32 v183, v211, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_med3_num_f32 v176, v176, s71, s70
        v_med3_num_f32 v177, v177, s71, s70
        v_med3_num_f32 v178, v178, s71, s70
        v_med3_num_f32 v179, v179, s71, s70
        v_med3_num_f32 v180, v180, s71, s70
        v_med3_num_f32 v181, v181, s71, s70
        v_med3_num_f32 v182, v182, s71, s70
        v_med3_num_f32 v183, v183, s71, s70
        v_cvt_pk_fp8_f32 v184, v176, v177
        v_cvt_pk_fp8_f32 v184, v178, v179 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v185, v180, v181
        v_cvt_pk_fp8_f32 v185, v182, v183 op_sel:[0,0,1]
        s_add_u32 s54, s56, s50
        s_wait_alu 0xfffe
        v_add_u32 v229, s54, v224
        ds_store_b64 v229, v[184:185]
        v_cvt_f32_f16_e64 v176, v212
        v_fma_mix_f32 v177, v212, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v178, v213
        v_fma_mix_f32 v179, v213, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v180, v214
        v_fma_mix_f32 v181, v214, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v182, v215
        v_fma_mix_f32 v183, v215, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_med3_num_f32 v176, v176, s71, s70
        v_med3_num_f32 v177, v177, s71, s70
        v_med3_num_f32 v178, v178, s71, s70
        v_med3_num_f32 v179, v179, s71, s70
        v_med3_num_f32 v180, v180, s71, s70
        v_med3_num_f32 v181, v181, s71, s70
        v_med3_num_f32 v182, v182, s71, s70
        v_med3_num_f32 v183, v183, s71, s70
        v_cvt_pk_fp8_f32 v186, v176, v177
        v_cvt_pk_fp8_f32 v186, v178, v179 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v187, v180, v181
        v_cvt_pk_fp8_f32 v187, v182, v183 op_sel:[0,0,1]
        s_add_u32 s54, s57, s50
        s_wait_alu 0xfffe
        v_add_u32 v229, s54, v224
        ds_store_b64 v229, v[186:187]
        s_cmp_lt_u32 s63, 32
        s_cbranch_scc0 .Lnarrowed
        v_cvt_f32_f16_e64 v176, v216
        v_fma_mix_f32 v177, v216, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v178, v217
        v_fma_mix_f32 v179, v217, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v180, v218
        v_fma_mix_f32 v181, v218, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_cvt_f32_f16_e64 v182, v219
        v_fma_mix_f32 v183, v219, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]
        v_med3_num_f32 v176, v176, s71, s70
        v_med3_num_f32 v177, v177, s71, s70
        v_med3_num_f32 v178, v178, s71, s70
        v_med3_num_f32 v179, v179, s71, s70
        v_med3_num_f32 v180, v180, s71, s70
        v_med3_num_f32 v181, v181, s71, s70
        v_med3_num_f32 v182, v182, s71, s70
        v_med3_num_f32 v183, v183, s71, s70
        v_cvt_pk_fp8_f32 v188, v176, v177
        v_cvt_pk_fp8_f32 v188, v178, v179 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v189, v180, v181
        v_cvt_pk_fp8_f32 v189, v182, v183 op_sel:[0,0,1]
        s_add_u32 s54, s58, s50
        s_wait_alu 0xfffe
        v_add_u32 v229, s54, v224
        ds_store_b64 v229, v[188:189]
.Lnarrowed:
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
        s_lshl_b32 s43, s43, 14
        s_wait_alu 0xfffe
        v_add_u32 v222, s43, v235
        v_add_u32 v223, s43, v236
        s_cmp_lt_u32 s61, 16
        s_cbranch_scc0 .Lvalue0next
        v_add_u32 v229, s66, v222
        global_load_dwordx4 v[208:211], v229, s[8:9]
        s_branch .Lissued0next
.Lvalue0next:
        v_add_u32 v229, s66, v223
        global_load_tr_b128 v[208:211], v229, s[10:11]
.Lissued0next:
        s_cmp_lt_u32 s62, 16
        s_cbranch_scc0 .Lvalue1next
        v_add_u32 v229, s67, v222
        global_load_dwordx4 v[212:215], v229, s[8:9]
        s_branch .Lissued1next
.Lvalue1next:
        v_add_u32 v229, s67, v223
        global_load_tr_b128 v[212:215], v229, s[10:11]
.Lissued1next:
        s_cmp_lt_u32 s63, 32
        s_cbranch_scc0 .Lissued2next
        s_cmp_lt_u32 s63, 16
        s_cbranch_scc0 .Lvalue2next
        v_add_u32 v229, s68, v222
        global_load_dwordx4 v[216:219], v229, s[8:9]
        s_branch .Lissued2next
.Lvalue2next:
        v_add_u32 v229, s68, v223
        global_load_tr_b128 v[216:219], v229, s[10:11]
.Lissued2next:
        // the tile's buffer, which every operand read below addresses
        v_add_u32 v225, s50, v224
        ds_load_b128 v[176:179], v225 offset:0
        ds_load_b128 v[180:183], v225 offset:512
        ds_load_b128 v[184:187], v225 offset:1024
        ds_load_b128 v[188:191], v225 offset:1536
        ds_load_b128 v[192:195], v225 offset:2048
        ds_load_b128 v[196:199], v225 offset:2560
        ds_load_b128 v[200:203], v225 offset:3072
        ds_load_b128 v[204:207], v225 offset:3584
        // **The product starts from minus the running maximum**, so the score it answers is
        // already the exponent of the weight
        v_mov_b32 v168, v237
        v_mov_b32 v169, v237
        v_mov_b32 v170, v237
        v_mov_b32 v171, v237
        v_mov_b32 v172, v237
        v_mov_b32 v173, v237
        v_mov_b32 v174, v237
        v_mov_b32 v175, v237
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
        // **The causal mask on the diagonal tile only**: a tile whose last key is at or
        // before the workgroup's first query is seen whole by every row
        s_add_u32 s55, s26, 15
        s_wait_alu 0xfffe
        s_cmp_le_u32 s55, s24
        s_cbranch_scc1 .Lseen
        v_add_u32 v229, s26, v226
        v_add_u32 v230, 0, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v168, v228, v168, vcc_lo
        v_add_u32 v230, 1, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v169, v228, v169, vcc_lo
        v_add_u32 v230, 2, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v170, v228, v170, vcc_lo
        v_add_u32 v230, 3, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v171, v228, v171, vcc_lo
        v_add_u32 v230, 4, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v172, v228, v172, vcc_lo
        v_add_u32 v230, 5, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v173, v228, v173, vcc_lo
        v_add_u32 v230, 6, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v174, v228, v174, vcc_lo
        v_add_u32 v230, 7, v229
        v_cmp_le_u32_e32 vcc_lo, v230, v227
        s_wait_alu 0xfffd
        v_cndmask_b32_e32 v175, v228, v175, vcc_lo
.Lseen:
        // this lane's half of the tile's row maximum, over the running one
        v_max3_f32 v229, v168, v169, v170
        v_max3_f32 v229, v229, v171, v172
        v_max3_f32 v229, v229, v173, v174
        v_max_f32 v229, v229, v175
        // the value operands load while the softmax runs: the key operands are read
        ds_load_b128 v[176:179], v225 offset:4096
        ds_load_b128 v[180:183], v225 offset:4608
        ds_load_b128 v[184:187], v225 offset:5120
        ds_load_b128 v[188:191], v225 offset:5632
        ds_load_b128 v[192:195], v225 offset:6144
        ds_load_b128 v[196:199], v225 offset:6656
        ds_load_b128 v[200:203], v225 offset:7168
        ds_load_b128 v[204:207], v225 offset:7680
        // **The maximum moves only past eight binades**, so a weight stays below 2^8; no
        // half of the wave past them is no row past them, and the first tile always moves it
        v_cmp_lt_f32_e32 vcc_lo, 0x41000000, v229
        s_cmp_eq_u32 s27, 0
        s_cselect_b32 vcc_lo, exec_lo, vcc_lo
        s_wait_alu 0xfffe
        s_cbranch_vccz .Lkept
        v_permlanex16_b32 v230, v229, s28, s29
        v_max_f32 v229, v229, v230
        v_cmp_lt_f32_e32 vcc_lo, 0x41000000, v229
        s_cselect_b32 vcc_lo, exec_lo, vcc_lo
        // how far each row's maximum moves: its tile maximum or nothing
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v231, 0, v229, vcc_lo
        v_add_f32 v220, v220, v231
        v_sub_f32 v237, 0, v220
        // the factor, held finite where the first tile scales nothing but zeros
        v_sub_f32 v232, 0, v231
        v_min_f32 v232, 0x42800000, v232
        v_exp_f32 v232, v232
        v_mul_f32 v221, v221, v232
        v_sub_f32 v168, v168, v231
        v_sub_f32 v169, v169, v231
        v_sub_f32 v170, v170, v231
        v_sub_f32 v171, v171, v231
        v_sub_f32 v172, v172, v231
        v_sub_f32 v173, v173, v231
        v_sub_f32 v174, v174, v231
        v_sub_f32 v175, v175, v231
        v_mul_f32 v40, v40, v232
        v_mul_f32 v41, v41, v232
        v_mul_f32 v42, v42, v232
        v_mul_f32 v43, v43, v232
        v_mul_f32 v44, v44, v232
        v_mul_f32 v45, v45, v232
        v_mul_f32 v46, v46, v232
        v_mul_f32 v47, v47, v232
        v_mul_f32 v48, v48, v232
        v_mul_f32 v49, v49, v232
        v_mul_f32 v50, v50, v232
        v_mul_f32 v51, v51, v232
        v_mul_f32 v52, v52, v232
        v_mul_f32 v53, v53, v232
        v_mul_f32 v54, v54, v232
        v_mul_f32 v55, v55, v232
        v_mul_f32 v56, v56, v232
        v_mul_f32 v57, v57, v232
        v_mul_f32 v58, v58, v232
        v_mul_f32 v59, v59, v232
        v_mul_f32 v60, v60, v232
        v_mul_f32 v61, v61, v232
        v_mul_f32 v62, v62, v232
        v_mul_f32 v63, v63, v232
        v_mul_f32 v64, v64, v232
        v_mul_f32 v65, v65, v232
        v_mul_f32 v66, v66, v232
        v_mul_f32 v67, v67, v232
        v_mul_f32 v68, v68, v232
        v_mul_f32 v69, v69, v232
        v_mul_f32 v70, v70, v232
        v_mul_f32 v71, v71, v232
        v_mul_f32 v72, v72, v232
        v_mul_f32 v73, v73, v232
        v_mul_f32 v74, v74, v232
        v_mul_f32 v75, v75, v232
        v_mul_f32 v76, v76, v232
        v_mul_f32 v77, v77, v232
        v_mul_f32 v78, v78, v232
        v_mul_f32 v79, v79, v232
        v_mul_f32 v80, v80, v232
        v_mul_f32 v81, v81, v232
        v_mul_f32 v82, v82, v232
        v_mul_f32 v83, v83, v232
        v_mul_f32 v84, v84, v232
        v_mul_f32 v85, v85, v232
        v_mul_f32 v86, v86, v232
        v_mul_f32 v87, v87, v232
        v_mul_f32 v88, v88, v232
        v_mul_f32 v89, v89, v232
        v_mul_f32 v90, v90, v232
        v_mul_f32 v91, v91, v232
        v_mul_f32 v92, v92, v232
        v_mul_f32 v93, v93, v232
        v_mul_f32 v94, v94, v232
        v_mul_f32 v95, v95, v232
        v_mul_f32 v96, v96, v232
        v_mul_f32 v97, v97, v232
        v_mul_f32 v98, v98, v232
        v_mul_f32 v99, v99, v232
        v_mul_f32 v100, v100, v232
        v_mul_f32 v101, v101, v232
        v_mul_f32 v102, v102, v232
        v_mul_f32 v103, v103, v232
        v_mul_f32 v104, v104, v232
        v_mul_f32 v105, v105, v232
        v_mul_f32 v106, v106, v232
        v_mul_f32 v107, v107, v232
        v_mul_f32 v108, v108, v232
        v_mul_f32 v109, v109, v232
        v_mul_f32 v110, v110, v232
        v_mul_f32 v111, v111, v232
        v_mul_f32 v112, v112, v232
        v_mul_f32 v113, v113, v232
        v_mul_f32 v114, v114, v232
        v_mul_f32 v115, v115, v232
        v_mul_f32 v116, v116, v232
        v_mul_f32 v117, v117, v232
        v_mul_f32 v118, v118, v232
        v_mul_f32 v119, v119, v232
        v_mul_f32 v120, v120, v232
        v_mul_f32 v121, v121, v232
        v_mul_f32 v122, v122, v232
        v_mul_f32 v123, v123, v232
        v_mul_f32 v124, v124, v232
        v_mul_f32 v125, v125, v232
        v_mul_f32 v126, v126, v232
        v_mul_f32 v127, v127, v232
        v_mul_f32 v128, v128, v232
        v_mul_f32 v129, v129, v232
        v_mul_f32 v130, v130, v232
        v_mul_f32 v131, v131, v232
        v_mul_f32 v132, v132, v232
        v_mul_f32 v133, v133, v232
        v_mul_f32 v134, v134, v232
        v_mul_f32 v135, v135, v232
        v_mul_f32 v136, v136, v232
        v_mul_f32 v137, v137, v232
        v_mul_f32 v138, v138, v232
        v_mul_f32 v139, v139, v232
        v_mul_f32 v140, v140, v232
        v_mul_f32 v141, v141, v232
        v_mul_f32 v142, v142, v232
        v_mul_f32 v143, v143, v232
        v_mul_f32 v144, v144, v232
        v_mul_f32 v145, v145, v232
        v_mul_f32 v146, v146, v232
        v_mul_f32 v147, v147, v232
        v_mul_f32 v148, v148, v232
        v_mul_f32 v149, v149, v232
        v_mul_f32 v150, v150, v232
        v_mul_f32 v151, v151, v232
        v_mul_f32 v152, v152, v232
        v_mul_f32 v153, v153, v232
        v_mul_f32 v154, v154, v232
        v_mul_f32 v155, v155, v232
        v_mul_f32 v156, v156, v232
        v_mul_f32 v157, v157, v232
        v_mul_f32 v158, v158, v232
        v_mul_f32 v159, v159, v232
        v_mul_f32 v160, v160, v232
        v_mul_f32 v161, v161, v232
        v_mul_f32 v162, v162, v232
        v_mul_f32 v163, v163, v232
        v_mul_f32 v164, v164, v232
        v_mul_f32 v165, v165, v232
        v_mul_f32 v166, v166, v232
        v_mul_f32 v167, v167, v232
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
        v_add_f32 v221, v221, v168
        v_add_f32 v221, v221, v169
        v_add_f32 v221, v221, v170
        v_add_f32 v221, v221, v171
        v_add_f32 v221, v221, v172
        v_add_f32 v221, v221, v173
        v_add_f32 v221, v221, v174
        v_add_f32 v221, v221, v175
        // the weights narrow where they sit: keys 8h.. of the lane's query, in order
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
        // the output transposed back by the address rather than by a shuffle
        v_permlanex16_b32 v229, v221, s28, s29
        v_add_f32 v221, v221, v229
        v_rcp_f32 v229, v221
        v_mul_f32 v40, v40, v229
        v_mul_f32 v41, v41, v229
        v_mul_f32 v42, v42, v229
        v_mul_f32 v43, v43, v229
        v_mul_f32 v44, v44, v229
        v_mul_f32 v45, v45, v229
        v_mul_f32 v46, v46, v229
        v_mul_f32 v47, v47, v229
        v_mul_f32 v48, v48, v229
        v_mul_f32 v49, v49, v229
        v_mul_f32 v50, v50, v229
        v_mul_f32 v51, v51, v229
        v_mul_f32 v52, v52, v229
        v_mul_f32 v53, v53, v229
        v_mul_f32 v54, v54, v229
        v_mul_f32 v55, v55, v229
        v_mul_f32 v56, v56, v229
        v_mul_f32 v57, v57, v229
        v_mul_f32 v58, v58, v229
        v_mul_f32 v59, v59, v229
        v_mul_f32 v60, v60, v229
        v_mul_f32 v61, v61, v229
        v_mul_f32 v62, v62, v229
        v_mul_f32 v63, v63, v229
        v_mul_f32 v64, v64, v229
        v_mul_f32 v65, v65, v229
        v_mul_f32 v66, v66, v229
        v_mul_f32 v67, v67, v229
        v_mul_f32 v68, v68, v229
        v_mul_f32 v69, v69, v229
        v_mul_f32 v70, v70, v229
        v_mul_f32 v71, v71, v229
        v_mul_f32 v72, v72, v229
        v_mul_f32 v73, v73, v229
        v_mul_f32 v74, v74, v229
        v_mul_f32 v75, v75, v229
        v_mul_f32 v76, v76, v229
        v_mul_f32 v77, v77, v229
        v_mul_f32 v78, v78, v229
        v_mul_f32 v79, v79, v229
        v_mul_f32 v80, v80, v229
        v_mul_f32 v81, v81, v229
        v_mul_f32 v82, v82, v229
        v_mul_f32 v83, v83, v229
        v_mul_f32 v84, v84, v229
        v_mul_f32 v85, v85, v229
        v_mul_f32 v86, v86, v229
        v_mul_f32 v87, v87, v229
        v_mul_f32 v88, v88, v229
        v_mul_f32 v89, v89, v229
        v_mul_f32 v90, v90, v229
        v_mul_f32 v91, v91, v229
        v_mul_f32 v92, v92, v229
        v_mul_f32 v93, v93, v229
        v_mul_f32 v94, v94, v229
        v_mul_f32 v95, v95, v229
        v_mul_f32 v96, v96, v229
        v_mul_f32 v97, v97, v229
        v_mul_f32 v98, v98, v229
        v_mul_f32 v99, v99, v229
        v_mul_f32 v100, v100, v229
        v_mul_f32 v101, v101, v229
        v_mul_f32 v102, v102, v229
        v_mul_f32 v103, v103, v229
        v_mul_f32 v104, v104, v229
        v_mul_f32 v105, v105, v229
        v_mul_f32 v106, v106, v229
        v_mul_f32 v107, v107, v229
        v_mul_f32 v108, v108, v229
        v_mul_f32 v109, v109, v229
        v_mul_f32 v110, v110, v229
        v_mul_f32 v111, v111, v229
        v_mul_f32 v112, v112, v229
        v_mul_f32 v113, v113, v229
        v_mul_f32 v114, v114, v229
        v_mul_f32 v115, v115, v229
        v_mul_f32 v116, v116, v229
        v_mul_f32 v117, v117, v229
        v_mul_f32 v118, v118, v229
        v_mul_f32 v119, v119, v229
        v_mul_f32 v120, v120, v229
        v_mul_f32 v121, v121, v229
        v_mul_f32 v122, v122, v229
        v_mul_f32 v123, v123, v229
        v_mul_f32 v124, v124, v229
        v_mul_f32 v125, v125, v229
        v_mul_f32 v126, v126, v229
        v_mul_f32 v127, v127, v229
        v_mul_f32 v128, v128, v229
        v_mul_f32 v129, v129, v229
        v_mul_f32 v130, v130, v229
        v_mul_f32 v131, v131, v229
        v_mul_f32 v132, v132, v229
        v_mul_f32 v133, v133, v229
        v_mul_f32 v134, v134, v229
        v_mul_f32 v135, v135, v229
        v_mul_f32 v136, v136, v229
        v_mul_f32 v137, v137, v229
        v_mul_f32 v138, v138, v229
        v_mul_f32 v139, v139, v229
        v_mul_f32 v140, v140, v229
        v_mul_f32 v141, v141, v229
        v_mul_f32 v142, v142, v229
        v_mul_f32 v143, v143, v229
        v_mul_f32 v144, v144, v229
        v_mul_f32 v145, v145, v229
        v_mul_f32 v146, v146, v229
        v_mul_f32 v147, v147, v229
        v_mul_f32 v148, v148, v229
        v_mul_f32 v149, v149, v229
        v_mul_f32 v150, v150, v229
        v_mul_f32 v151, v151, v229
        v_mul_f32 v152, v152, v229
        v_mul_f32 v153, v153, v229
        v_mul_f32 v154, v154, v229
        v_mul_f32 v155, v155, v229
        v_mul_f32 v156, v156, v229
        v_mul_f32 v157, v157, v229
        v_mul_f32 v158, v158, v229
        v_mul_f32 v159, v159, v229
        v_mul_f32 v160, v160, v229
        v_mul_f32 v161, v161, v229
        v_mul_f32 v162, v162, v229
        v_mul_f32 v163, v163, v229
        v_mul_f32 v164, v164, v229
        v_mul_f32 v165, v165, v229
        v_mul_f32 v166, v166, v229
        v_mul_f32 v167, v167, v229
        // a row past the last token of the chunk is computed and not stored
        v_add_u32 v229, s21, v2
        v_cmp_gt_u32_e32 vcc_lo, s16, v229
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        v_mul_u32_u24 v224, 3072, v229
        v_add_u32 v224, s23, v224
        v_lshlrev_b32 v229, 3, v3
        v_add_u32 v224, v229, v224
        v_lshlrev_b32 v224, 2, v224
        global_store_dwordx4 v224, v[40:43], s[4:5] offset:0
        global_store_dwordx4 v224, v[44:47], s[4:5] offset:16
        global_store_dwordx4 v224, v[48:51], s[4:5] offset:64
        global_store_dwordx4 v224, v[52:55], s[4:5] offset:80
        global_store_dwordx4 v224, v[56:59], s[4:5] offset:128
        global_store_dwordx4 v224, v[60:63], s[4:5] offset:144
        global_store_dwordx4 v224, v[64:67], s[4:5] offset:192
        global_store_dwordx4 v224, v[68:71], s[4:5] offset:208
        global_store_dwordx4 v224, v[72:75], s[4:5] offset:256
        global_store_dwordx4 v224, v[76:79], s[4:5] offset:272
        global_store_dwordx4 v224, v[80:83], s[4:5] offset:320
        global_store_dwordx4 v224, v[84:87], s[4:5] offset:336
        global_store_dwordx4 v224, v[88:91], s[4:5] offset:384
        global_store_dwordx4 v224, v[92:95], s[4:5] offset:400
        global_store_dwordx4 v224, v[96:99], s[4:5] offset:448
        global_store_dwordx4 v224, v[100:103], s[4:5] offset:464
        global_store_dwordx4 v224, v[104:107], s[4:5] offset:512
        global_store_dwordx4 v224, v[108:111], s[4:5] offset:528
        global_store_dwordx4 v224, v[112:115], s[4:5] offset:576
        global_store_dwordx4 v224, v[116:119], s[4:5] offset:592
        global_store_dwordx4 v224, v[120:123], s[4:5] offset:640
        global_store_dwordx4 v224, v[124:127], s[4:5] offset:656
        global_store_dwordx4 v224, v[128:131], s[4:5] offset:704
        global_store_dwordx4 v224, v[132:135], s[4:5] offset:720
        global_store_dwordx4 v224, v[136:139], s[4:5] offset:768
        global_store_dwordx4 v224, v[140:143], s[4:5] offset:784
        global_store_dwordx4 v224, v[144:147], s[4:5] offset:832
        global_store_dwordx4 v224, v[148:151], s[4:5] offset:848
        global_store_dwordx4 v224, v[152:155], s[4:5] offset:896
        global_store_dwordx4 v224, v[156:159], s[4:5] offset:912
        global_store_dwordx4 v224, v[160:163], s[4:5] offset:960
        global_store_dwordx4 v224, v[164:167], s[4:5] offset:976
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
