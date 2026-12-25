// =============================================================================
// File: q4k_int8_c64_gfx1201_v1.s
// Description: gfx1201 Q4_K product of one-run superblocks by per-token INT8 activations on v_wmma_i32_16x16x16_iu8 (Muse Glimmer 1.5's INT4w / INT8a, ADR-0050 amendment of 2026-12-19): eight waves multiply 128 rows by 64 tokens, 1 token tiles by 4 row tiles a wave; a superblock's sixteen matrix steps one exact integer from the bits of 1.5 * 2^23, then acc = fma(wm, A_b, fma(ws, S_b, acc)) dual-issued over the row's superblocks in order and the token's scale applied once at the end (tenta_quant::token_int8).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_int8_c64_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s14, s[0:1], 0x28
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_load_dwordx2 s[64:65], s[0:1], 0x48
        s_load_dwordx2 s[68:69], s[0:1], 0x70
        s_load_dword s70, s[0:1], 0x6c
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_readfirstlane_b32 s28, v2
        s_mov_b32 s15, ttmp9
        // the row's superblocks: s55 the first, s56 past the last (one chain, no split)
        s_mov_b32 s55, 0
        s_mov_b32 s56, s10
        // the workgroup: row group s18 (first row s19) and token tile s20 (first token s21)
        v_mov_b32 v7, s15
        v_cvt_f32_u32 v5, s12
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v7
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, s12, v5
        v_sub_u32 v6, v7, v6
        v_cmp_ge_u32 vcc_lo, v6, s12
        v_mov_b32 v7, s12
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_sub_u32 v6, v6, v7
        v_mov_b32 v7, 1
        v_cndmask_b32 v7, 0, v7, vcc_lo
        v_add_u32 v5, v5, v7
        v_readfirstlane_b32 s18, v5
        v_readfirstlane_b32 s20, v6
        s_mul_i32 s19, s18, 128
        s_mul_i32 s21, s20, 64
        // Compact staged product: code and factor offsets share one grouped block index
        s_mul_i32 s22, s10, s11
        s_lshl_b32 s22, s22, 7
        s_lshl_b32 s23, 8, s14
        s_lshl_b32 s24, 1, s14
        s_add_i32 s24, s24, -1
        s_lshr_b32 s29, s28, 2
        v_and_b32 v5, 127, v0
        v_add_u32 v6, s19, v5
        v_lshrrev_b32 v7, s14, v6
        v_mul_lo_u32 v7, s10, v7
        v_and_b32 v6, s24, v6
        v_lshlrev_b32 v7, s14, v7
        v_add_u32 v7, v6, v7
        v_lshl_add_u32 v195, v7, 3, s22
        s_lshl_b32 s25, s29, 6
        s_wait_alu 0xfffe
        v_lshl_add_u32 v196, v7, 7, s25
        // its fragment stores: row tile r / 16 at lane r % 16, matrix steps 0 and 1 at lane half h (2 and 3 for high nibbles)
        v_lshrrev_b32 v7, 4, v5
        v_lshlrev_b32 v7, 8, v7
        v_and_b32 v8, 15, v5
        v_lshl_add_u32 v197, v8, 3, v7
        s_lshl_b32 s25, s29, 7
        s_wait_alu 0xfffe
        v_add_u32 v197, s25, v197
        // and its row's pair: PAIRS_AT + row * 8
        v_lshl_add_u32 v198, v5, 3, 16384
        // wave w: s30 = w % 2 its rows' tiles, s31 = w / 2 its tokens' tiles
        s_and_b32 s30, s28, 1
        s_lshr_b32 s31, s28, 1
        // the fragment reads: row tile tn * s30 + j at the lane, and its pairs at row 16 (tn * s30) + lane % 16
        s_mul_i32 s25, s30, 1024
        s_wait_alu 0xfffe
        v_lshl_add_u32 v193, v1, 3, s25
        s_mul_i32 s25, s30, 64
        s_wait_alu 0xfffe
        v_add_u32 v8, s25, v3
        v_lshl_add_u32 v194, v8, 3, 16384
        // the wave's sixteen-token groups: g_i = s21 / 16 + s31 * tm + i; their tiles' bases, superblocks * 16 tiles a group
        s_lshl_b32 s25, s10, 12
        s_lshr_b32 s26, s21, 4
        s_mul_i32 s27, s31, 1
        s_add_u32 s26, s26, s27
        s_wait_alu 0xfffe
        s_mul_i32 s27, s26, s25
        s_add_u32 s40, s8, s27
        s_addc_u32 s41, s9, 0
        v_lshlrev_b32 v192, 3, v1
        s_lshl_b32 s25, s55, 12
        s_wait_alu 0xfffe
        v_add_u32 v192, s25, v192
        // the sums: ((g_i * superblocks + b) * 16 + 8 (lane / 16)) * 4, from the part's first superblock
        s_mul_i32 s27, s26, s10
        s_add_u32 s27, s27, s55
        s_lshl_b32 s27, s27, 6
        v_lshl_add_u32 v199, v4, 5, s27
        // the walk over the part's superblocks
        s_mov_b32 s10, s56
        s_wait_alu 0xfffe
        s_add_i32 s39, s10, -1
        s_mov_b32 s37, 0x0f0f0f0f
        s_mov_b32 s38, 0x4b400000
        v_mov_b32 v152, s38
        v_mov_b32 v153, s38
        v_mov_b32 v154, s38
        v_mov_b32 v155, s38
        v_mov_b32 v156, s38
        v_mov_b32 v157, s38
        v_mov_b32 v158, s38
        v_mov_b32 v159, s38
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
        s_mov_b32 s27, s55
        // the part's first superblock's four bundles
        global_load_dwordx2 v[178:179], v195, s[6:7]
        global_load_dwordx4 v[162:165], v196, s[6:7] offset:0
        global_load_dwordx2 v[72:73], v192, s[40:41] offset:0
        global_load_dwordx2 v[74:75], v192, s[40:41] offset:256
        global_load_dwordx2 v[76:77], v192, s[40:41] offset:512
        global_load_dwordx2 v[78:79], v192, s[40:41] offset:768
        global_load_dwordx4 v[166:169], v196, s[6:7] offset:16
        global_load_dwordx2 v[80:81], v192, s[40:41] offset:1024
        global_load_dwordx2 v[82:83], v192, s[40:41] offset:1280
        global_load_dwordx2 v[84:85], v192, s[40:41] offset:1536
        global_load_dwordx2 v[86:87], v192, s[40:41] offset:1792
        global_load_dwordx4 v[170:173], v196, s[6:7] offset:32
        global_load_dwordx2 v[88:89], v192, s[40:41] offset:2048
        global_load_dwordx2 v[90:91], v192, s[40:41] offset:2304
        global_load_dwordx2 v[92:93], v192, s[40:41] offset:2560
        global_load_dwordx2 v[94:95], v192, s[40:41] offset:2816
        global_load_dwordx4 v[174:177], v196, s[6:7] offset:48
        global_load_dwordx2 v[96:97], v192, s[40:41] offset:3072
        global_load_dwordx2 v[98:99], v192, s[40:41] offset:3328
        global_load_dwordx2 v[100:101], v192, s[40:41] offset:3584
        global_load_dwordx2 v[102:103], v192, s[40:41] offset:3840
        global_load_dwordx4 v[144:147], v199, s[64:65]
        global_load_dwordx4 v[148:151], v199, s[64:65] offset:16
.Lstep:
        // s57 the superblock's pair buffer: (s27 & 1) * PAIRS_BYTES
        s_wait_alu 0xfffe
        s_and_b32 s57, s27, 1
        s_wait_alu 0xfffe
        s_mul_i32 s57, s57, 1024
        // slab 0: its bundle, issued a superblock ago
        s_wait_loadcnt 0x11
        v_mov_b32 v160, v178
        v_mov_b32 v161, v179
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Lpaired0
        s_wait_alu 0xfffe
        v_add_u32 v191, s57, v198
        ds_store_b64 v191, v[160:161]
.Lpaired0:
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v181, s37, v162
        v_lshrrev_b32 v185, 4, v162
        v_and_b32 v185, s37, v185
        v_and_b32 v182, s37, v163
        v_lshrrev_b32 v186, 4, v163
        v_and_b32 v186, s37, v186
        v_and_b32 v183, s37, v164
        v_lshrrev_b32 v187, 4, v164
        v_and_b32 v187, s37, v187
        v_and_b32 v184, s37, v165
        v_lshrrev_b32 v188, 4, v165
        v_and_b32 v188, s37, v188
        ds_store_b64 v197, v[181:182] offset:0
        ds_store_b64 v197, v[183:184] offset:2048
        ds_store_b64 v197, v[185:186] offset:4096
        ds_store_b64 v197, v[187:188] offset:6144
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[104:105], v193 offset:0
        ds_load_b64 v[106:107], v193 offset:256
        ds_load_b64 v[108:109], v193 offset:512
        ds_load_b64 v[110:111], v193 offset:768
        ds_load_b64 v[112:113], v193 offset:2048
        ds_load_b64 v[114:115], v193 offset:2304
        ds_load_b64 v[116:117], v193 offset:2560
        ds_load_b64 v[118:119], v193 offset:2816
        ds_load_b64 v[120:121], v193 offset:4096
        ds_load_b64 v[122:123], v193 offset:4352
        ds_load_b64 v[124:125], v193 offset:4608
        ds_load_b64 v[126:127], v193 offset:4864
        ds_load_b64 v[128:129], v193 offset:6144
        ds_load_b64 v[130:131], v193 offset:6400
        ds_load_b64 v[132:133], v193 offset:6656
        ds_load_b64 v[134:135], v193 offset:6912
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[40:47], v[72:73], v[104:105], v[152:159] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[72:73], v[106:107], v[152:159] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[72:73], v[108:109], v[152:159] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[72:73], v[110:111], v[152:159] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[74:75], v[112:113], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[74:75], v[114:115], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[74:75], v[116:117], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[74:75], v[118:119], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[76:77], v[120:121], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[76:77], v[122:123], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[76:77], v[124:125], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[76:77], v[126:127], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[78:79], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[78:79], v[130:131], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[78:79], v[132:133], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[78:79], v[134:135], v[64:71] neg_lo:[1,1,0]
        // the pointers on to the next superblock (the last's again)
        s_cmp_lt_u32 s27, s39
        s_cselect_b32 s25, s23, 0
        s_cselect_b32 s32, 4096, 0
        s_cselect_b32 s33, 64, 0
        s_wait_alu 0xfffe
        v_add_u32 v195, s25, v195
        s_lshl_b32 s25, s25, 4
        s_wait_alu 0xfffe
        v_add_u32 v196, s25, v196
        v_add_u32 v192, s32, v192
        v_add_u32 v199, s33, v199
        // the next superblock's bundle 0
        global_load_dwordx2 v[178:179], v195, s[6:7]
        global_load_dwordx4 v[162:165], v196, s[6:7] offset:0
        global_load_dwordx2 v[72:73], v192, s[40:41] offset:0
        global_load_dwordx2 v[74:75], v192, s[40:41] offset:256
        global_load_dwordx2 v[76:77], v192, s[40:41] offset:512
        global_load_dwordx2 v[78:79], v192, s[40:41] offset:768
        s_wait_dscnt 0x0
        // slab 1: its bundle, issued a superblock ago
        s_wait_loadcnt 0x12
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v181, s37, v166
        v_lshrrev_b32 v185, 4, v166
        v_and_b32 v185, s37, v185
        v_and_b32 v182, s37, v167
        v_lshrrev_b32 v186, 4, v167
        v_and_b32 v186, s37, v186
        v_and_b32 v183, s37, v168
        v_lshrrev_b32 v187, 4, v168
        v_and_b32 v187, s37, v187
        v_and_b32 v184, s37, v169
        v_lshrrev_b32 v188, 4, v169
        v_and_b32 v188, s37, v188
        ds_store_b64 v197, v[181:182] offset:8192
        ds_store_b64 v197, v[183:184] offset:10240
        ds_store_b64 v197, v[185:186] offset:12288
        ds_store_b64 v197, v[187:188] offset:14336
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[104:105], v193 offset:8192
        ds_load_b64 v[106:107], v193 offset:8448
        ds_load_b64 v[108:109], v193 offset:8704
        ds_load_b64 v[110:111], v193 offset:8960
        ds_load_b64 v[112:113], v193 offset:10240
        ds_load_b64 v[114:115], v193 offset:10496
        ds_load_b64 v[116:117], v193 offset:10752
        ds_load_b64 v[118:119], v193 offset:11008
        ds_load_b64 v[120:121], v193 offset:12288
        ds_load_b64 v[122:123], v193 offset:12544
        ds_load_b64 v[124:125], v193 offset:12800
        ds_load_b64 v[126:127], v193 offset:13056
        ds_load_b64 v[128:129], v193 offset:14336
        ds_load_b64 v[130:131], v193 offset:14592
        ds_load_b64 v[132:133], v193 offset:14848
        ds_load_b64 v[134:135], v193 offset:15104
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[40:47], v[80:81], v[104:105], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[80:81], v[106:107], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[80:81], v[108:109], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[80:81], v[110:111], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[82:83], v[112:113], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[82:83], v[114:115], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[82:83], v[116:117], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[82:83], v[118:119], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[84:85], v[120:121], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[84:85], v[122:123], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[84:85], v[124:125], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[84:85], v[126:127], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[86:87], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[86:87], v[130:131], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[86:87], v[132:133], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[86:87], v[134:135], v[64:71] neg_lo:[1,1,0]
        // the next superblock's bundle 1
        global_load_dwordx4 v[166:169], v196, s[6:7] offset:16
        global_load_dwordx2 v[80:81], v192, s[40:41] offset:1024
        global_load_dwordx2 v[82:83], v192, s[40:41] offset:1280
        global_load_dwordx2 v[84:85], v192, s[40:41] offset:1536
        global_load_dwordx2 v[86:87], v192, s[40:41] offset:1792
        s_wait_dscnt 0x0
        // slab 2: its bundle, issued a superblock ago
        s_wait_loadcnt 0x12
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v181, s37, v170
        v_lshrrev_b32 v185, 4, v170
        v_and_b32 v185, s37, v185
        v_and_b32 v182, s37, v171
        v_lshrrev_b32 v186, 4, v171
        v_and_b32 v186, s37, v186
        v_and_b32 v183, s37, v172
        v_lshrrev_b32 v187, 4, v172
        v_and_b32 v187, s37, v187
        v_and_b32 v184, s37, v173
        v_lshrrev_b32 v188, 4, v173
        v_and_b32 v188, s37, v188
        ds_store_b64 v197, v[181:182] offset:0
        ds_store_b64 v197, v[183:184] offset:2048
        ds_store_b64 v197, v[185:186] offset:4096
        ds_store_b64 v197, v[187:188] offset:6144
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[104:105], v193 offset:0
        ds_load_b64 v[106:107], v193 offset:256
        ds_load_b64 v[108:109], v193 offset:512
        ds_load_b64 v[110:111], v193 offset:768
        ds_load_b64 v[112:113], v193 offset:2048
        ds_load_b64 v[114:115], v193 offset:2304
        ds_load_b64 v[116:117], v193 offset:2560
        ds_load_b64 v[118:119], v193 offset:2816
        ds_load_b64 v[120:121], v193 offset:4096
        ds_load_b64 v[122:123], v193 offset:4352
        ds_load_b64 v[124:125], v193 offset:4608
        ds_load_b64 v[126:127], v193 offset:4864
        ds_load_b64 v[128:129], v193 offset:6144
        ds_load_b64 v[130:131], v193 offset:6400
        ds_load_b64 v[132:133], v193 offset:6656
        ds_load_b64 v[134:135], v193 offset:6912
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[40:47], v[88:89], v[104:105], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[88:89], v[106:107], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[88:89], v[108:109], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[88:89], v[110:111], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[90:91], v[112:113], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[90:91], v[114:115], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[90:91], v[116:117], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[90:91], v[118:119], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[92:93], v[120:121], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[92:93], v[122:123], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[92:93], v[124:125], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[92:93], v[126:127], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[94:95], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[94:95], v[130:131], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[94:95], v[132:133], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[94:95], v[134:135], v[64:71] neg_lo:[1,1,0]
        // the next superblock's bundle 2
        global_load_dwordx4 v[170:173], v196, s[6:7] offset:32
        global_load_dwordx2 v[88:89], v192, s[40:41] offset:2048
        global_load_dwordx2 v[90:91], v192, s[40:41] offset:2304
        global_load_dwordx2 v[92:93], v192, s[40:41] offset:2560
        global_load_dwordx2 v[94:95], v192, s[40:41] offset:2816
        s_wait_dscnt 0x0
        // slab 3: its bundle, issued a superblock ago
        s_wait_loadcnt 0x10
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v181, s37, v174
        v_lshrrev_b32 v185, 4, v174
        v_and_b32 v185, s37, v185
        v_and_b32 v182, s37, v175
        v_lshrrev_b32 v186, 4, v175
        v_and_b32 v186, s37, v186
        v_and_b32 v183, s37, v176
        v_lshrrev_b32 v187, 4, v176
        v_and_b32 v187, s37, v187
        v_and_b32 v184, s37, v177
        v_lshrrev_b32 v188, 4, v177
        v_and_b32 v188, s37, v188
        ds_store_b64 v197, v[181:182] offset:8192
        ds_store_b64 v197, v[183:184] offset:10240
        ds_store_b64 v197, v[185:186] offset:12288
        ds_store_b64 v197, v[187:188] offset:14336
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[104:105], v193 offset:8192
        ds_load_b64 v[106:107], v193 offset:8448
        ds_load_b64 v[108:109], v193 offset:8704
        ds_load_b64 v[110:111], v193 offset:8960
        ds_load_b64 v[112:113], v193 offset:10240
        ds_load_b64 v[114:115], v193 offset:10496
        ds_load_b64 v[116:117], v193 offset:10752
        ds_load_b64 v[118:119], v193 offset:11008
        ds_load_b64 v[120:121], v193 offset:12288
        ds_load_b64 v[122:123], v193 offset:12544
        ds_load_b64 v[124:125], v193 offset:12800
        ds_load_b64 v[126:127], v193 offset:13056
        ds_load_b64 v[128:129], v193 offset:14336
        ds_load_b64 v[130:131], v193 offset:14592
        ds_load_b64 v[132:133], v193 offset:14848
        ds_load_b64 v[134:135], v193 offset:15104
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[40:47], v[96:97], v[104:105], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[96:97], v[106:107], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[96:97], v[108:109], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[96:97], v[110:111], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[98:99], v[112:113], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[98:99], v[114:115], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[98:99], v[116:117], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[98:99], v[118:119], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[100:101], v[120:121], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[100:101], v[122:123], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[100:101], v[124:125], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[100:101], v[126:127], v[64:71] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[40:47], v[102:103], v[128:129], v[40:47] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[48:55], v[102:103], v[130:131], v[48:55] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[56:63], v[102:103], v[132:133], v[56:63] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[64:71], v[102:103], v[134:135], v[64:71] neg_lo:[1,1,0]
        // the superblock's end: its rows' pairs, its tokens' sums, two fused multiply-adds a value
        v_add_u32 v191, s57, v194
        ds_load_b64 v[136:137], v191 offset:0
        ds_load_b64 v[138:139], v191 offset:128
        ds_load_b64 v[140:141], v191 offset:256
        ds_load_b64 v[142:143], v191 offset:384
        s_wait_dscnt 0x0
        v_dual_sub_f32 v40, v40, v152 :: v_dual_sub_f32 v41, v41, v152
        v_dual_sub_f32 v42, v42, v152 :: v_dual_sub_f32 v43, v43, v152
        v_dual_sub_f32 v44, v44, v152 :: v_dual_sub_f32 v45, v45, v152
        v_dual_sub_f32 v46, v46, v152 :: v_dual_sub_f32 v47, v47, v152
        v_dual_fmac_f32 v8, v40, v136 :: v_dual_fmac_f32 v9, v41, v136
        v_dual_fmac_f32 v10, v42, v136 :: v_dual_fmac_f32 v11, v43, v136
        v_dual_fmac_f32 v12, v44, v136 :: v_dual_fmac_f32 v13, v45, v136
        v_dual_fmac_f32 v14, v46, v136 :: v_dual_fmac_f32 v15, v47, v136
        v_dual_fmac_f32 v8, v144, v137 :: v_dual_fmac_f32 v9, v145, v137
        v_dual_fmac_f32 v10, v146, v137 :: v_dual_fmac_f32 v11, v147, v137
        v_dual_fmac_f32 v12, v148, v137 :: v_dual_fmac_f32 v13, v149, v137
        v_dual_fmac_f32 v14, v150, v137 :: v_dual_fmac_f32 v15, v151, v137
        v_dual_sub_f32 v48, v48, v152 :: v_dual_sub_f32 v49, v49, v152
        v_dual_sub_f32 v50, v50, v152 :: v_dual_sub_f32 v51, v51, v152
        v_dual_sub_f32 v52, v52, v152 :: v_dual_sub_f32 v53, v53, v152
        v_dual_sub_f32 v54, v54, v152 :: v_dual_sub_f32 v55, v55, v152
        v_dual_fmac_f32 v16, v48, v138 :: v_dual_fmac_f32 v17, v49, v138
        v_dual_fmac_f32 v18, v50, v138 :: v_dual_fmac_f32 v19, v51, v138
        v_dual_fmac_f32 v20, v52, v138 :: v_dual_fmac_f32 v21, v53, v138
        v_dual_fmac_f32 v22, v54, v138 :: v_dual_fmac_f32 v23, v55, v138
        v_dual_fmac_f32 v16, v144, v139 :: v_dual_fmac_f32 v17, v145, v139
        v_dual_fmac_f32 v18, v146, v139 :: v_dual_fmac_f32 v19, v147, v139
        v_dual_fmac_f32 v20, v148, v139 :: v_dual_fmac_f32 v21, v149, v139
        v_dual_fmac_f32 v22, v150, v139 :: v_dual_fmac_f32 v23, v151, v139
        v_dual_sub_f32 v56, v56, v152 :: v_dual_sub_f32 v57, v57, v152
        v_dual_sub_f32 v58, v58, v152 :: v_dual_sub_f32 v59, v59, v152
        v_dual_sub_f32 v60, v60, v152 :: v_dual_sub_f32 v61, v61, v152
        v_dual_sub_f32 v62, v62, v152 :: v_dual_sub_f32 v63, v63, v152
        v_dual_fmac_f32 v24, v56, v140 :: v_dual_fmac_f32 v25, v57, v140
        v_dual_fmac_f32 v26, v58, v140 :: v_dual_fmac_f32 v27, v59, v140
        v_dual_fmac_f32 v28, v60, v140 :: v_dual_fmac_f32 v29, v61, v140
        v_dual_fmac_f32 v30, v62, v140 :: v_dual_fmac_f32 v31, v63, v140
        v_dual_fmac_f32 v24, v144, v141 :: v_dual_fmac_f32 v25, v145, v141
        v_dual_fmac_f32 v26, v146, v141 :: v_dual_fmac_f32 v27, v147, v141
        v_dual_fmac_f32 v28, v148, v141 :: v_dual_fmac_f32 v29, v149, v141
        v_dual_fmac_f32 v30, v150, v141 :: v_dual_fmac_f32 v31, v151, v141
        v_dual_sub_f32 v64, v64, v152 :: v_dual_sub_f32 v65, v65, v152
        v_dual_sub_f32 v66, v66, v152 :: v_dual_sub_f32 v67, v67, v152
        v_dual_sub_f32 v68, v68, v152 :: v_dual_sub_f32 v69, v69, v152
        v_dual_sub_f32 v70, v70, v152 :: v_dual_sub_f32 v71, v71, v152
        v_dual_fmac_f32 v32, v64, v142 :: v_dual_fmac_f32 v33, v65, v142
        v_dual_fmac_f32 v34, v66, v142 :: v_dual_fmac_f32 v35, v67, v142
        v_dual_fmac_f32 v36, v68, v142 :: v_dual_fmac_f32 v37, v69, v142
        v_dual_fmac_f32 v38, v70, v142 :: v_dual_fmac_f32 v39, v71, v142
        v_dual_fmac_f32 v32, v144, v143 :: v_dual_fmac_f32 v33, v145, v143
        v_dual_fmac_f32 v34, v146, v143 :: v_dual_fmac_f32 v35, v147, v143
        v_dual_fmac_f32 v36, v148, v143 :: v_dual_fmac_f32 v37, v149, v143
        v_dual_fmac_f32 v38, v150, v143 :: v_dual_fmac_f32 v39, v151, v143
        // the next superblock's bundle 3
        global_load_dwordx4 v[174:177], v196, s[6:7] offset:48
        global_load_dwordx2 v[96:97], v192, s[40:41] offset:3072
        global_load_dwordx2 v[98:99], v192, s[40:41] offset:3328
        global_load_dwordx2 v[100:101], v192, s[40:41] offset:3584
        global_load_dwordx2 v[102:103], v192, s[40:41] offset:3840
        global_load_dwordx4 v[144:147], v199, s[64:65]
        global_load_dwordx4 v[148:151], v199, s[64:65] offset:16
        s_wait_dscnt 0x0
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s10
        s_cbranch_scc1 .Lstep
        // each value times its token's scale: a lane's eight values are tokens 8 * (lane / 16) + e
        s_mul_i32 s25, s31, 16
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, s21
        v_lshlrev_b32 v5, 3, v4
        s_wait_alu 0xfffe
        v_add_u32 v5, s25, v5
        v_lshlrev_b32 v6, 2, v5
        global_load_dwordx4 v[40:43], v6, s[16:17] offset:0
        global_load_dwordx4 v[44:47], v6, s[16:17] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v8, v40, v8
        v_mul_f32 v9, v41, v9
        v_mul_f32 v10, v42, v10
        v_mul_f32 v11, v43, v11
        v_mul_f32 v12, v44, v12
        v_mul_f32 v13, v45, v13
        v_mul_f32 v14, v46, v14
        v_mul_f32 v15, v47, v15
        v_mul_f32 v16, v40, v16
        v_mul_f32 v17, v41, v17
        v_mul_f32 v18, v42, v18
        v_mul_f32 v19, v43, v19
        v_mul_f32 v20, v44, v20
        v_mul_f32 v21, v45, v21
        v_mul_f32 v22, v46, v22
        v_mul_f32 v23, v47, v23
        v_mul_f32 v24, v40, v24
        v_mul_f32 v25, v41, v25
        v_mul_f32 v26, v42, v26
        v_mul_f32 v27, v43, v27
        v_mul_f32 v28, v44, v28
        v_mul_f32 v29, v45, v29
        v_mul_f32 v30, v46, v30
        v_mul_f32 v31, v47, v31
        v_mul_f32 v32, v40, v32
        v_mul_f32 v33, v41, v33
        v_mul_f32 v34, v42, v34
        v_mul_f32 v35, v43, v35
        v_mul_f32 v36, v44, v36
        v_mul_f32 v37, v45, v37
        v_mul_f32 v38, v46, v38
        v_mul_f32 v39, v47, v39
        // the result, token major: a lane's row 16 (tn * s30 + j) + lane % 16, its tokens
        s_mul_i32 s26, s30, 64
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s19
        s_wait_alu 0xfffe
        v_add_u32 v7, s26, v3
        s_mov_b32 s35, exec_lo
        s_cmp_eq_u32 s13, 0
        s_cselect_b32 s13, -1, s13
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 0, v5
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v8, s[4:5] offset:0
        global_store_dword v189, v16, s[4:5] offset:64
        global_store_dword v189, v24, s[4:5] offset:128
        global_store_dword v189, v32, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 1, v5
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v9, s[4:5] offset:0
        global_store_dword v189, v17, s[4:5] offset:64
        global_store_dword v189, v25, s[4:5] offset:128
        global_store_dword v189, v33, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 2, v5
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v10, s[4:5] offset:0
        global_store_dword v189, v18, s[4:5] offset:64
        global_store_dword v189, v26, s[4:5] offset:128
        global_store_dword v189, v34, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 3, v5
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v11, s[4:5] offset:0
        global_store_dword v189, v19, s[4:5] offset:64
        global_store_dword v189, v27, s[4:5] offset:128
        global_store_dword v189, v35, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 4, v5
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v12, s[4:5] offset:0
        global_store_dword v189, v20, s[4:5] offset:64
        global_store_dword v189, v28, s[4:5] offset:128
        global_store_dword v189, v36, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 5, v5
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v13, s[4:5] offset:0
        global_store_dword v189, v21, s[4:5] offset:64
        global_store_dword v189, v29, s[4:5] offset:128
        global_store_dword v189, v37, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 6, v5
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v14, s[4:5] offset:0
        global_store_dword v189, v22, s[4:5] offset:64
        global_store_dword v189, v30, s[4:5] offset:128
        global_store_dword v189, v38, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v189, 7, v5
        v_cmp_gt_u32 vcc_lo, s13, v189
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v189, s11, v189
        v_add_u32 v189, v7, v189
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v15, s[4:5] offset:0
        global_store_dword v189, v23, s[4:5] offset:64
        global_store_dword v189, v31, s[4:5] offset:128
        global_store_dword v189, v39, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        s_cmp_eq_u64 s[68:69], 0
        s_cbranch_scc1 .Lnomirror
        s_mov_b32 s71, exec_lo
        s_bitcmp1_b32 s70, 31
        s_cselect_b32 s72, 1, 0
        s_bitset0_b32 s70, 31
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 0, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_0
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v8, s[68:69] offset:0
        global_store_dword v189, v16, s[68:69] offset:64
        global_store_dword v189, v24, s[68:69] offset:128
        global_store_dword v189, v32, s[68:69] offset:192
        s_branch .Lmirrored_0_0
.Lmirror_bf16_0_0:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v8, 16, 1
        v_add3_u32 v191, v8, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v16, 16, 1
        v_add3_u32 v191, v16, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v24, 16, 1
        v_add3_u32 v191, v24, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v24, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v32, 16, 1
        v_add3_u32 v191, v32, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 1, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_1
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v9, s[68:69] offset:0
        global_store_dword v189, v17, s[68:69] offset:64
        global_store_dword v189, v25, s[68:69] offset:128
        global_store_dword v189, v33, s[68:69] offset:192
        s_branch .Lmirrored_0_1
.Lmirror_bf16_0_1:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v9, 16, 1
        v_add3_u32 v191, v9, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v17, 16, 1
        v_add3_u32 v191, v17, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v25, 16, 1
        v_add3_u32 v191, v25, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v25, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v33, 16, 1
        v_add3_u32 v191, v33, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 2, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_2
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v10, s[68:69] offset:0
        global_store_dword v189, v18, s[68:69] offset:64
        global_store_dword v189, v26, s[68:69] offset:128
        global_store_dword v189, v34, s[68:69] offset:192
        s_branch .Lmirrored_0_2
.Lmirror_bf16_0_2:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v10, 16, 1
        v_add3_u32 v191, v10, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v18, 16, 1
        v_add3_u32 v191, v18, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v26, 16, 1
        v_add3_u32 v191, v26, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v26, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v34, 16, 1
        v_add3_u32 v191, v34, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 3, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_3
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v11, s[68:69] offset:0
        global_store_dword v189, v19, s[68:69] offset:64
        global_store_dword v189, v27, s[68:69] offset:128
        global_store_dword v189, v35, s[68:69] offset:192
        s_branch .Lmirrored_0_3
.Lmirror_bf16_0_3:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v11, 16, 1
        v_add3_u32 v191, v11, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v19, 16, 1
        v_add3_u32 v191, v19, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v27, 16, 1
        v_add3_u32 v191, v27, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v27, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v35, 16, 1
        v_add3_u32 v191, v35, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 4, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_4
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v12, s[68:69] offset:0
        global_store_dword v189, v20, s[68:69] offset:64
        global_store_dword v189, v28, s[68:69] offset:128
        global_store_dword v189, v36, s[68:69] offset:192
        s_branch .Lmirrored_0_4
.Lmirror_bf16_0_4:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v12, 16, 1
        v_add3_u32 v191, v12, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v20, 16, 1
        v_add3_u32 v191, v20, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v28, 16, 1
        v_add3_u32 v191, v28, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v28, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v36, 16, 1
        v_add3_u32 v191, v36, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 5, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_5
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v13, s[68:69] offset:0
        global_store_dword v189, v21, s[68:69] offset:64
        global_store_dword v189, v29, s[68:69] offset:128
        global_store_dword v189, v37, s[68:69] offset:192
        s_branch .Lmirrored_0_5
.Lmirror_bf16_0_5:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v13, 16, 1
        v_add3_u32 v191, v13, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v21, 16, 1
        v_add3_u32 v191, v21, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v29, 16, 1
        v_add3_u32 v191, v29, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v29, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v37, 16, 1
        v_add3_u32 v191, v37, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 6, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_6
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v14, s[68:69] offset:0
        global_store_dword v189, v22, s[68:69] offset:64
        global_store_dword v189, v30, s[68:69] offset:128
        global_store_dword v189, v38, s[68:69] offset:192
        s_branch .Lmirrored_0_6
.Lmirror_bf16_0_6:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v14, 16, 1
        v_add3_u32 v191, v14, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v22, 16, 1
        v_add3_u32 v191, v22, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v30, 16, 1
        v_add3_u32 v191, v30, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v38, 16, 1
        v_add3_u32 v191, v38, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v190, 7, v5
        v_cmp_gt_u32 vcc_lo, s70, v190
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v189, s11, v190
        v_add_u32 v189, v7, v189
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_7
        v_lshlrev_b32 v189, 2, v189
        global_store_dword v189, v15, s[68:69] offset:0
        global_store_dword v189, v23, s[68:69] offset:64
        global_store_dword v189, v31, s[68:69] offset:128
        global_store_dword v189, v39, s[68:69] offset:192
        s_branch .Lmirrored_0_7
.Lmirror_bf16_0_7:
        v_lshlrev_b32 v189, 1, v189
        v_bfe_u32 v191, v15, 16, 1
        v_add3_u32 v191, v15, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:0
        v_bfe_u32 v191, v23, 16, 1
        v_add3_u32 v191, v23, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:32
        v_bfe_u32 v191, v31, 16, 1
        v_add3_u32 v191, v31, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v31, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:64
        v_bfe_u32 v191, v39, 16, 1
        v_add3_u32 v191, v39, v191, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v191, v191, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v189, v191, s[68:69] offset:96
.Lmirrored_0_7:
        s_mov_b32 exec_lo, s71
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
