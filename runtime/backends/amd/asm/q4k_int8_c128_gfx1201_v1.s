// =============================================================================
// File: q4k_int8_c128_gfx1201_v1.s
// Description: gfx1201 Q4_K product of one-run superblocks by per-token INT8 activations on v_wmma_i32_16x16x16_iu8 (Muse Glimmer 1.5's INT4w / INT8a, ADR-0050 amendment of 2026-12-19): eight waves multiply 128 rows by 128 tokens, 2 token tiles by 4 row tiles a wave; a superblock's sixteen matrix steps one exact integer from the bits of 1.5 * 2^23, then acc = fma(wm, A_b, fma(ws, S_b, acc)) dual-issued over the row's superblocks in order and the token's scale applied once at the end (tenta_quant::token_int8).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_int8_c128_gfx1201_v1.s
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
        s_mul_i32 s21, s20, 128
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
        v_lshl_add_u32 v239, v7, 3, s22
        s_lshl_b32 s25, s29, 6
        s_wait_alu 0xfffe
        v_lshl_add_u32 v240, v7, 7, s25
        global_load_dwordx2 v[222:223], v239, s[6:7]
        global_load_dwordx4 v[218:221], v240, s[6:7]
        // its fragment stores: row tile r / 16 at lane r % 16, matrix steps 0 and 1 at lane half h (2 and 3 for high nibbles)
        v_lshrrev_b32 v7, 4, v5
        v_lshlrev_b32 v7, 8, v7
        v_and_b32 v8, 15, v5
        v_lshl_add_u32 v241, v8, 3, v7
        s_lshl_b32 s25, s29, 7
        s_wait_alu 0xfffe
        v_add_u32 v241, s25, v241
        // and its row's pair: PAIRS_AT + row * 8
        v_lshl_add_u32 v242, v5, 3, 16384
        // wave w: s30 = w % 2 its rows' tiles, s31 = w / 2 its tokens' tiles
        s_and_b32 s30, s28, 1
        s_lshr_b32 s31, s28, 1
        // the fragment reads: row tile tn * s30 + j at the lane, and its pairs at row 16 (tn * s30) + lane % 16
        s_mul_i32 s25, s30, 1024
        s_wait_alu 0xfffe
        v_lshl_add_u32 v237, v1, 3, s25
        s_mul_i32 s25, s30, 64
        s_wait_alu 0xfffe
        v_add_u32 v8, s25, v3
        v_lshl_add_u32 v238, v8, 3, 16384
        // the wave's sixteen-token groups: g_i = s21 / 16 + s31 * tm + i; their tiles' bases, superblocks * 16 tiles a group
        s_lshl_b32 s25, s10, 12
        s_lshr_b32 s26, s21, 4
        s_mul_i32 s27, s31, 2
        s_add_u32 s26, s26, s27
        s_wait_alu 0xfffe
        s_mul_i32 s27, s26, s25
        s_add_u32 s40, s8, s27
        s_addc_u32 s41, s9, 0
        s_add_u32 s42, s40, s25
        s_addc_u32 s43, s41, 0
        v_lshlrev_b32 v236, 3, v1
        s_lshl_b32 s25, s55, 12
        s_wait_alu 0xfffe
        v_add_u32 v236, s25, v236
        // the sums: ((g_i * superblocks + b) * 16 + 8 (lane / 16)) * 4, from the part's first superblock
        s_mul_i32 s27, s26, s10
        s_add_u32 s27, s27, s55
        s_lshl_b32 s27, s27, 6
        v_lshl_add_u32 v243, v4, 5, s27
        s_lshl_b32 s25, s10, 6
        s_wait_alu 0xfffe
        v_add_u32 v244, s25, v243
        // the walk over the part's superblocks
        s_mov_b32 s10, s56
        s_wait_alu 0xfffe
        s_add_i32 s39, s10, -1
        s_mov_b32 s37, 0x0f0f0f0f
        s_mov_b32 s38, 0x4b400000
        v_mov_b32 v208, s38
        v_mov_b32 v209, s38
        v_mov_b32 v210, s38
        v_mov_b32 v211, s38
        v_mov_b32 v212, s38
        v_mov_b32 v213, s38
        v_mov_b32 v214, s38
        v_mov_b32 v215, s38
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
        s_mov_b32 s27, s55
.Lstep:
        // s57 the superblock's pair buffer: (s27 & 1) * PAIRS_BYTES
        s_wait_alu 0xfffe
        s_and_b32 s57, s27, 1
        s_wait_alu 0xfffe
        s_mul_i32 s57, s57, 1024
        // slab 0: the wave's activation fragments
        global_load_dwordx2 v[136:137], v236, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v236, s[42:43] offset:0
        global_load_dwordx2 v[140:141], v236, s[40:41] offset:256
        global_load_dwordx2 v[142:143], v236, s[42:43] offset:256
        global_load_dwordx2 v[144:145], v236, s[40:41] offset:512
        global_load_dwordx2 v[146:147], v236, s[42:43] offset:512
        global_load_dwordx2 v[148:149], v236, s[40:41] offset:768
        global_load_dwordx2 v[150:151], v236, s[42:43] offset:768
        v_add_u32 v236, 1024, v236
        // the superblock's code sums of the wave's tokens
        global_load_dwordx4 v[192:195], v243, s[64:65]
        global_load_dwordx4 v[196:199], v243, s[64:65] offset:16
        v_add_u32 v243, 64, v243
        global_load_dwordx4 v[200:203], v244, s[64:65]
        global_load_dwordx4 v[204:207], v244, s[64:65] offset:16
        v_add_u32 v244, 64, v244
        s_wait_loadcnt 0xc
        v_mov_b32 v216, v222
        v_mov_b32 v217, v223
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Lpaired0
        s_wait_alu 0xfffe
        v_add_u32 v235, s57, v242
        ds_store_b64 v235, v[216:217]
.Lpaired0:
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v225, s37, v218
        v_lshrrev_b32 v229, 4, v218
        v_and_b32 v229, s37, v229
        v_and_b32 v226, s37, v219
        v_lshrrev_b32 v230, 4, v219
        v_and_b32 v230, s37, v230
        v_and_b32 v227, s37, v220
        v_lshrrev_b32 v231, 4, v220
        v_and_b32 v231, s37, v231
        v_and_b32 v228, s37, v221
        v_lshrrev_b32 v232, 4, v221
        v_and_b32 v232, s37, v232
        // the next slab's codes: this superblock's next chunk, or the next superblock's first (the last's again)
        global_load_dwordx4 v[218:221], v240, s[6:7] offset:16
        ds_store_b64 v241, v[225:226] offset:0
        ds_store_b64 v241, v[227:228] offset:2048
        ds_store_b64 v241, v[229:230] offset:4096
        ds_store_b64 v241, v[231:232] offset:6144
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x5
        ds_load_b64 v[152:153], v237 offset:0
        ds_load_b64 v[154:155], v237 offset:256
        ds_load_b64 v[156:157], v237 offset:512
        ds_load_b64 v[158:159], v237 offset:768
        ds_load_b64 v[160:161], v237 offset:2048
        ds_load_b64 v[162:163], v237 offset:2304
        ds_load_b64 v[164:165], v237 offset:2560
        ds_load_b64 v[166:167], v237 offset:2816
        ds_load_b64 v[168:169], v237 offset:4096
        ds_load_b64 v[170:171], v237 offset:4352
        ds_load_b64 v[172:173], v237 offset:4608
        ds_load_b64 v[174:175], v237 offset:4864
        ds_load_b64 v[176:177], v237 offset:6144
        ds_load_b64 v[178:179], v237 offset:6400
        ds_load_b64 v[180:181], v237 offset:6656
        ds_load_b64 v[182:183], v237 offset:6912
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[72:79], v[136:137], v[152:153], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[138:139], v[152:153], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[154:155], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[138:139], v[154:155], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[156:157], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[138:139], v[156:157], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[136:137], v[158:159], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[138:139], v[158:159], v[208:215] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[140:141], v[160:161], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[142:143], v[160:161], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[142:143], v[162:163], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[164:165], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[142:143], v[164:165], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[140:141], v[166:167], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[142:143], v[166:167], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[144:145], v[168:169], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[146:147], v[168:169], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[170:171], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[146:147], v[170:171], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[144:145], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[146:147], v[172:173], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[144:145], v[174:175], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[146:147], v[174:175], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[148:149], v[176:177], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[150:151], v[176:177], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[148:149], v[178:179], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[150:151], v[178:179], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[148:149], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[150:151], v[180:181], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[148:149], v[182:183], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[150:151], v[182:183], v[128:135] neg_lo:[1,1,0]
        s_wait_dscnt 0x0
        // slab 1: the wave's activation fragments
        global_load_dwordx2 v[136:137], v236, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v236, s[42:43] offset:0
        global_load_dwordx2 v[140:141], v236, s[40:41] offset:256
        global_load_dwordx2 v[142:143], v236, s[42:43] offset:256
        global_load_dwordx2 v[144:145], v236, s[40:41] offset:512
        global_load_dwordx2 v[146:147], v236, s[42:43] offset:512
        global_load_dwordx2 v[148:149], v236, s[40:41] offset:768
        global_load_dwordx2 v[150:151], v236, s[42:43] offset:768
        v_add_u32 v236, 1024, v236
        s_wait_loadcnt 0x8
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v225, s37, v218
        v_lshrrev_b32 v229, 4, v218
        v_and_b32 v229, s37, v229
        v_and_b32 v226, s37, v219
        v_lshrrev_b32 v230, 4, v219
        v_and_b32 v230, s37, v230
        v_and_b32 v227, s37, v220
        v_lshrrev_b32 v231, 4, v220
        v_and_b32 v231, s37, v231
        v_and_b32 v228, s37, v221
        v_lshrrev_b32 v232, 4, v221
        v_and_b32 v232, s37, v232
        // the next slab's codes: this superblock's next chunk, or the next superblock's first (the last's again)
        global_load_dwordx4 v[218:221], v240, s[6:7] offset:32
        ds_store_b64 v241, v[225:226] offset:8192
        ds_store_b64 v241, v[227:228] offset:10240
        ds_store_b64 v241, v[229:230] offset:12288
        ds_store_b64 v241, v[231:232] offset:14336
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x1
        ds_load_b64 v[152:153], v237 offset:8192
        ds_load_b64 v[154:155], v237 offset:8448
        ds_load_b64 v[156:157], v237 offset:8704
        ds_load_b64 v[158:159], v237 offset:8960
        ds_load_b64 v[160:161], v237 offset:10240
        ds_load_b64 v[162:163], v237 offset:10496
        ds_load_b64 v[164:165], v237 offset:10752
        ds_load_b64 v[166:167], v237 offset:11008
        ds_load_b64 v[168:169], v237 offset:12288
        ds_load_b64 v[170:171], v237 offset:12544
        ds_load_b64 v[172:173], v237 offset:12800
        ds_load_b64 v[174:175], v237 offset:13056
        ds_load_b64 v[176:177], v237 offset:14336
        ds_load_b64 v[178:179], v237 offset:14592
        ds_load_b64 v[180:181], v237 offset:14848
        ds_load_b64 v[182:183], v237 offset:15104
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[72:79], v[136:137], v[152:153], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[138:139], v[152:153], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[138:139], v[154:155], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[156:157], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[138:139], v[156:157], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[136:137], v[158:159], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[138:139], v[158:159], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[140:141], v[160:161], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[142:143], v[160:161], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[142:143], v[162:163], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[164:165], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[142:143], v[164:165], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[140:141], v[166:167], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[142:143], v[166:167], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[144:145], v[168:169], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[146:147], v[168:169], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[170:171], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[146:147], v[170:171], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[144:145], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[146:147], v[172:173], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[144:145], v[174:175], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[146:147], v[174:175], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[148:149], v[176:177], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[150:151], v[176:177], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[148:149], v[178:179], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[150:151], v[178:179], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[148:149], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[150:151], v[180:181], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[148:149], v[182:183], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[150:151], v[182:183], v[128:135] neg_lo:[1,1,0]
        s_wait_dscnt 0x0
        // slab 2: the wave's activation fragments
        global_load_dwordx2 v[136:137], v236, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v236, s[42:43] offset:0
        global_load_dwordx2 v[140:141], v236, s[40:41] offset:256
        global_load_dwordx2 v[142:143], v236, s[42:43] offset:256
        global_load_dwordx2 v[144:145], v236, s[40:41] offset:512
        global_load_dwordx2 v[146:147], v236, s[42:43] offset:512
        global_load_dwordx2 v[148:149], v236, s[40:41] offset:768
        global_load_dwordx2 v[150:151], v236, s[42:43] offset:768
        v_add_u32 v236, 1024, v236
        s_wait_loadcnt 0x8
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v225, s37, v218
        v_lshrrev_b32 v229, 4, v218
        v_and_b32 v229, s37, v229
        v_and_b32 v226, s37, v219
        v_lshrrev_b32 v230, 4, v219
        v_and_b32 v230, s37, v230
        v_and_b32 v227, s37, v220
        v_lshrrev_b32 v231, 4, v220
        v_and_b32 v231, s37, v231
        v_and_b32 v228, s37, v221
        v_lshrrev_b32 v232, 4, v221
        v_and_b32 v232, s37, v232
        // the next slab's codes: this superblock's next chunk, or the next superblock's first (the last's again)
        global_load_dwordx4 v[218:221], v240, s[6:7] offset:48
        ds_store_b64 v241, v[225:226] offset:0
        ds_store_b64 v241, v[227:228] offset:2048
        ds_store_b64 v241, v[229:230] offset:4096
        ds_store_b64 v241, v[231:232] offset:6144
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x1
        ds_load_b64 v[152:153], v237 offset:0
        ds_load_b64 v[154:155], v237 offset:256
        ds_load_b64 v[156:157], v237 offset:512
        ds_load_b64 v[158:159], v237 offset:768
        ds_load_b64 v[160:161], v237 offset:2048
        ds_load_b64 v[162:163], v237 offset:2304
        ds_load_b64 v[164:165], v237 offset:2560
        ds_load_b64 v[166:167], v237 offset:2816
        ds_load_b64 v[168:169], v237 offset:4096
        ds_load_b64 v[170:171], v237 offset:4352
        ds_load_b64 v[172:173], v237 offset:4608
        ds_load_b64 v[174:175], v237 offset:4864
        ds_load_b64 v[176:177], v237 offset:6144
        ds_load_b64 v[178:179], v237 offset:6400
        ds_load_b64 v[180:181], v237 offset:6656
        ds_load_b64 v[182:183], v237 offset:6912
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[72:79], v[136:137], v[152:153], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[138:139], v[152:153], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[138:139], v[154:155], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[156:157], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[138:139], v[156:157], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[136:137], v[158:159], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[138:139], v[158:159], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[140:141], v[160:161], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[142:143], v[160:161], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[142:143], v[162:163], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[164:165], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[142:143], v[164:165], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[140:141], v[166:167], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[142:143], v[166:167], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[144:145], v[168:169], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[146:147], v[168:169], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[170:171], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[146:147], v[170:171], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[144:145], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[146:147], v[172:173], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[144:145], v[174:175], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[146:147], v[174:175], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[148:149], v[176:177], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[150:151], v[176:177], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[148:149], v[178:179], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[150:151], v[178:179], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[148:149], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[150:151], v[180:181], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[148:149], v[182:183], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[150:151], v[182:183], v[128:135] neg_lo:[1,1,0]
        s_wait_dscnt 0x0
        // slab 3: the wave's activation fragments
        global_load_dwordx2 v[136:137], v236, s[40:41] offset:0
        global_load_dwordx2 v[138:139], v236, s[42:43] offset:0
        global_load_dwordx2 v[140:141], v236, s[40:41] offset:256
        global_load_dwordx2 v[142:143], v236, s[42:43] offset:256
        global_load_dwordx2 v[144:145], v236, s[40:41] offset:512
        global_load_dwordx2 v[146:147], v236, s[42:43] offset:512
        global_load_dwordx2 v[148:149], v236, s[40:41] offset:768
        global_load_dwordx2 v[150:151], v236, s[42:43] offset:768
        v_add_u32 v236, 1024, v236
        s_wait_loadcnt 0x8
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v225, s37, v218
        v_lshrrev_b32 v229, 4, v218
        v_and_b32 v229, s37, v229
        v_and_b32 v226, s37, v219
        v_lshrrev_b32 v230, 4, v219
        v_and_b32 v230, s37, v230
        v_and_b32 v227, s37, v220
        v_lshrrev_b32 v231, 4, v220
        v_and_b32 v231, s37, v231
        v_and_b32 v228, s37, v221
        v_lshrrev_b32 v232, 4, v221
        v_and_b32 v232, s37, v232
        // the next slab's codes: this superblock's next chunk, or the next superblock's first (the last's again)
        s_cmp_lt_u32 s27, s39
        s_cselect_b32 s25, s23, 0
        s_wait_alu 0xfffe
        v_add_u32 v239, s25, v239
        s_lshl_b32 s25, s25, 4
        s_wait_alu 0xfffe
        v_add_u32 v240, s25, v240
        global_load_dwordx2 v[222:223], v239, s[6:7]
        global_load_dwordx4 v[218:221], v240, s[6:7]
        ds_store_b64 v241, v[225:226] offset:8192
        ds_store_b64 v241, v[227:228] offset:10240
        ds_store_b64 v241, v[229:230] offset:12288
        ds_store_b64 v241, v[231:232] offset:14336
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x2
        ds_load_b64 v[152:153], v237 offset:8192
        ds_load_b64 v[154:155], v237 offset:8448
        ds_load_b64 v[156:157], v237 offset:8704
        ds_load_b64 v[158:159], v237 offset:8960
        ds_load_b64 v[160:161], v237 offset:10240
        ds_load_b64 v[162:163], v237 offset:10496
        ds_load_b64 v[164:165], v237 offset:10752
        ds_load_b64 v[166:167], v237 offset:11008
        ds_load_b64 v[168:169], v237 offset:12288
        ds_load_b64 v[170:171], v237 offset:12544
        ds_load_b64 v[172:173], v237 offset:12800
        ds_load_b64 v[174:175], v237 offset:13056
        ds_load_b64 v[176:177], v237 offset:14336
        ds_load_b64 v[178:179], v237 offset:14592
        ds_load_b64 v[180:181], v237 offset:14848
        ds_load_b64 v[182:183], v237 offset:15104
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[72:79], v[136:137], v[152:153], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[138:139], v[152:153], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[136:137], v[154:155], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[138:139], v[154:155], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[136:137], v[156:157], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[138:139], v[156:157], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[136:137], v[158:159], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[138:139], v[158:159], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[140:141], v[160:161], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[142:143], v[160:161], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[140:141], v[162:163], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[142:143], v[162:163], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[140:141], v[164:165], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[142:143], v[164:165], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[140:141], v[166:167], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[142:143], v[166:167], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[144:145], v[168:169], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[146:147], v[168:169], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[144:145], v[170:171], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[146:147], v[170:171], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[144:145], v[172:173], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[146:147], v[172:173], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[144:145], v[174:175], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[146:147], v[174:175], v[128:135] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[72:79], v[148:149], v[176:177], v[72:79] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[104:111], v[150:151], v[176:177], v[104:111] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[80:87], v[148:149], v[178:179], v[80:87] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[112:119], v[150:151], v[178:179], v[112:119] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[88:95], v[148:149], v[180:181], v[88:95] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[120:127], v[150:151], v[180:181], v[120:127] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[96:103], v[148:149], v[182:183], v[96:103] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[128:135], v[150:151], v[182:183], v[128:135] neg_lo:[1,1,0]
        // the superblock's end: its rows' pairs, its tokens' sums, two fused multiply-adds a value
        v_add_u32 v235, s57, v238
        ds_load_b64 v[184:185], v235 offset:0
        ds_load_b64 v[186:187], v235 offset:128
        ds_load_b64 v[188:189], v235 offset:256
        ds_load_b64 v[190:191], v235 offset:384
        s_wait_dscnt 0x0
        v_dual_sub_f32 v72, v72, v208 :: v_dual_sub_f32 v73, v73, v208
        v_dual_sub_f32 v74, v74, v208 :: v_dual_sub_f32 v75, v75, v208
        v_dual_sub_f32 v76, v76, v208 :: v_dual_sub_f32 v77, v77, v208
        v_dual_sub_f32 v78, v78, v208 :: v_dual_sub_f32 v79, v79, v208
        v_dual_fmac_f32 v8, v72, v184 :: v_dual_fmac_f32 v9, v73, v184
        v_dual_fmac_f32 v10, v74, v184 :: v_dual_fmac_f32 v11, v75, v184
        v_dual_fmac_f32 v12, v76, v184 :: v_dual_fmac_f32 v13, v77, v184
        v_dual_fmac_f32 v14, v78, v184 :: v_dual_fmac_f32 v15, v79, v184
        v_dual_fmac_f32 v8, v192, v185 :: v_dual_fmac_f32 v9, v193, v185
        v_dual_fmac_f32 v10, v194, v185 :: v_dual_fmac_f32 v11, v195, v185
        v_dual_fmac_f32 v12, v196, v185 :: v_dual_fmac_f32 v13, v197, v185
        v_dual_fmac_f32 v14, v198, v185 :: v_dual_fmac_f32 v15, v199, v185
        v_dual_sub_f32 v104, v104, v208 :: v_dual_sub_f32 v105, v105, v208
        v_dual_sub_f32 v106, v106, v208 :: v_dual_sub_f32 v107, v107, v208
        v_dual_sub_f32 v108, v108, v208 :: v_dual_sub_f32 v109, v109, v208
        v_dual_sub_f32 v110, v110, v208 :: v_dual_sub_f32 v111, v111, v208
        v_dual_fmac_f32 v40, v104, v184 :: v_dual_fmac_f32 v41, v105, v184
        v_dual_fmac_f32 v42, v106, v184 :: v_dual_fmac_f32 v43, v107, v184
        v_dual_fmac_f32 v44, v108, v184 :: v_dual_fmac_f32 v45, v109, v184
        v_dual_fmac_f32 v46, v110, v184 :: v_dual_fmac_f32 v47, v111, v184
        v_dual_fmac_f32 v40, v200, v185 :: v_dual_fmac_f32 v41, v201, v185
        v_dual_fmac_f32 v42, v202, v185 :: v_dual_fmac_f32 v43, v203, v185
        v_dual_fmac_f32 v44, v204, v185 :: v_dual_fmac_f32 v45, v205, v185
        v_dual_fmac_f32 v46, v206, v185 :: v_dual_fmac_f32 v47, v207, v185
        v_dual_sub_f32 v80, v80, v208 :: v_dual_sub_f32 v81, v81, v208
        v_dual_sub_f32 v82, v82, v208 :: v_dual_sub_f32 v83, v83, v208
        v_dual_sub_f32 v84, v84, v208 :: v_dual_sub_f32 v85, v85, v208
        v_dual_sub_f32 v86, v86, v208 :: v_dual_sub_f32 v87, v87, v208
        v_dual_fmac_f32 v16, v80, v186 :: v_dual_fmac_f32 v17, v81, v186
        v_dual_fmac_f32 v18, v82, v186 :: v_dual_fmac_f32 v19, v83, v186
        v_dual_fmac_f32 v20, v84, v186 :: v_dual_fmac_f32 v21, v85, v186
        v_dual_fmac_f32 v22, v86, v186 :: v_dual_fmac_f32 v23, v87, v186
        v_dual_fmac_f32 v16, v192, v187 :: v_dual_fmac_f32 v17, v193, v187
        v_dual_fmac_f32 v18, v194, v187 :: v_dual_fmac_f32 v19, v195, v187
        v_dual_fmac_f32 v20, v196, v187 :: v_dual_fmac_f32 v21, v197, v187
        v_dual_fmac_f32 v22, v198, v187 :: v_dual_fmac_f32 v23, v199, v187
        v_dual_sub_f32 v112, v112, v208 :: v_dual_sub_f32 v113, v113, v208
        v_dual_sub_f32 v114, v114, v208 :: v_dual_sub_f32 v115, v115, v208
        v_dual_sub_f32 v116, v116, v208 :: v_dual_sub_f32 v117, v117, v208
        v_dual_sub_f32 v118, v118, v208 :: v_dual_sub_f32 v119, v119, v208
        v_dual_fmac_f32 v48, v112, v186 :: v_dual_fmac_f32 v49, v113, v186
        v_dual_fmac_f32 v50, v114, v186 :: v_dual_fmac_f32 v51, v115, v186
        v_dual_fmac_f32 v52, v116, v186 :: v_dual_fmac_f32 v53, v117, v186
        v_dual_fmac_f32 v54, v118, v186 :: v_dual_fmac_f32 v55, v119, v186
        v_dual_fmac_f32 v48, v200, v187 :: v_dual_fmac_f32 v49, v201, v187
        v_dual_fmac_f32 v50, v202, v187 :: v_dual_fmac_f32 v51, v203, v187
        v_dual_fmac_f32 v52, v204, v187 :: v_dual_fmac_f32 v53, v205, v187
        v_dual_fmac_f32 v54, v206, v187 :: v_dual_fmac_f32 v55, v207, v187
        v_dual_sub_f32 v88, v88, v208 :: v_dual_sub_f32 v89, v89, v208
        v_dual_sub_f32 v90, v90, v208 :: v_dual_sub_f32 v91, v91, v208
        v_dual_sub_f32 v92, v92, v208 :: v_dual_sub_f32 v93, v93, v208
        v_dual_sub_f32 v94, v94, v208 :: v_dual_sub_f32 v95, v95, v208
        v_dual_fmac_f32 v24, v88, v188 :: v_dual_fmac_f32 v25, v89, v188
        v_dual_fmac_f32 v26, v90, v188 :: v_dual_fmac_f32 v27, v91, v188
        v_dual_fmac_f32 v28, v92, v188 :: v_dual_fmac_f32 v29, v93, v188
        v_dual_fmac_f32 v30, v94, v188 :: v_dual_fmac_f32 v31, v95, v188
        v_dual_fmac_f32 v24, v192, v189 :: v_dual_fmac_f32 v25, v193, v189
        v_dual_fmac_f32 v26, v194, v189 :: v_dual_fmac_f32 v27, v195, v189
        v_dual_fmac_f32 v28, v196, v189 :: v_dual_fmac_f32 v29, v197, v189
        v_dual_fmac_f32 v30, v198, v189 :: v_dual_fmac_f32 v31, v199, v189
        v_dual_sub_f32 v120, v120, v208 :: v_dual_sub_f32 v121, v121, v208
        v_dual_sub_f32 v122, v122, v208 :: v_dual_sub_f32 v123, v123, v208
        v_dual_sub_f32 v124, v124, v208 :: v_dual_sub_f32 v125, v125, v208
        v_dual_sub_f32 v126, v126, v208 :: v_dual_sub_f32 v127, v127, v208
        v_dual_fmac_f32 v56, v120, v188 :: v_dual_fmac_f32 v57, v121, v188
        v_dual_fmac_f32 v58, v122, v188 :: v_dual_fmac_f32 v59, v123, v188
        v_dual_fmac_f32 v60, v124, v188 :: v_dual_fmac_f32 v61, v125, v188
        v_dual_fmac_f32 v62, v126, v188 :: v_dual_fmac_f32 v63, v127, v188
        v_dual_fmac_f32 v56, v200, v189 :: v_dual_fmac_f32 v57, v201, v189
        v_dual_fmac_f32 v58, v202, v189 :: v_dual_fmac_f32 v59, v203, v189
        v_dual_fmac_f32 v60, v204, v189 :: v_dual_fmac_f32 v61, v205, v189
        v_dual_fmac_f32 v62, v206, v189 :: v_dual_fmac_f32 v63, v207, v189
        v_dual_sub_f32 v96, v96, v208 :: v_dual_sub_f32 v97, v97, v208
        v_dual_sub_f32 v98, v98, v208 :: v_dual_sub_f32 v99, v99, v208
        v_dual_sub_f32 v100, v100, v208 :: v_dual_sub_f32 v101, v101, v208
        v_dual_sub_f32 v102, v102, v208 :: v_dual_sub_f32 v103, v103, v208
        v_dual_fmac_f32 v32, v96, v190 :: v_dual_fmac_f32 v33, v97, v190
        v_dual_fmac_f32 v34, v98, v190 :: v_dual_fmac_f32 v35, v99, v190
        v_dual_fmac_f32 v36, v100, v190 :: v_dual_fmac_f32 v37, v101, v190
        v_dual_fmac_f32 v38, v102, v190 :: v_dual_fmac_f32 v39, v103, v190
        v_dual_fmac_f32 v32, v192, v191 :: v_dual_fmac_f32 v33, v193, v191
        v_dual_fmac_f32 v34, v194, v191 :: v_dual_fmac_f32 v35, v195, v191
        v_dual_fmac_f32 v36, v196, v191 :: v_dual_fmac_f32 v37, v197, v191
        v_dual_fmac_f32 v38, v198, v191 :: v_dual_fmac_f32 v39, v199, v191
        v_dual_sub_f32 v128, v128, v208 :: v_dual_sub_f32 v129, v129, v208
        v_dual_sub_f32 v130, v130, v208 :: v_dual_sub_f32 v131, v131, v208
        v_dual_sub_f32 v132, v132, v208 :: v_dual_sub_f32 v133, v133, v208
        v_dual_sub_f32 v134, v134, v208 :: v_dual_sub_f32 v135, v135, v208
        v_dual_fmac_f32 v64, v128, v190 :: v_dual_fmac_f32 v65, v129, v190
        v_dual_fmac_f32 v66, v130, v190 :: v_dual_fmac_f32 v67, v131, v190
        v_dual_fmac_f32 v68, v132, v190 :: v_dual_fmac_f32 v69, v133, v190
        v_dual_fmac_f32 v70, v134, v190 :: v_dual_fmac_f32 v71, v135, v190
        v_dual_fmac_f32 v64, v200, v191 :: v_dual_fmac_f32 v65, v201, v191
        v_dual_fmac_f32 v66, v202, v191 :: v_dual_fmac_f32 v67, v203, v191
        v_dual_fmac_f32 v68, v204, v191 :: v_dual_fmac_f32 v69, v205, v191
        v_dual_fmac_f32 v70, v206, v191 :: v_dual_fmac_f32 v71, v207, v191
        s_wait_dscnt 0x0
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s10
        s_cbranch_scc1 .Lstep
        // each value times its token's scale: a lane's eight values are tokens 8 * (lane / 16) + e
        s_mul_i32 s25, s31, 32
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, s21
        v_lshlrev_b32 v5, 3, v4
        s_wait_alu 0xfffe
        v_add_u32 v5, s25, v5
        v_lshlrev_b32 v6, 2, v5
        global_load_dwordx4 v[72:75], v6, s[16:17] offset:0
        global_load_dwordx4 v[76:79], v6, s[16:17] offset:16
        global_load_dwordx4 v[80:83], v6, s[16:17] offset:64
        global_load_dwordx4 v[84:87], v6, s[16:17] offset:80
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v8, v72, v8
        v_mul_f32 v9, v73, v9
        v_mul_f32 v10, v74, v10
        v_mul_f32 v11, v75, v11
        v_mul_f32 v12, v76, v12
        v_mul_f32 v13, v77, v13
        v_mul_f32 v14, v78, v14
        v_mul_f32 v15, v79, v15
        v_mul_f32 v16, v72, v16
        v_mul_f32 v17, v73, v17
        v_mul_f32 v18, v74, v18
        v_mul_f32 v19, v75, v19
        v_mul_f32 v20, v76, v20
        v_mul_f32 v21, v77, v21
        v_mul_f32 v22, v78, v22
        v_mul_f32 v23, v79, v23
        v_mul_f32 v24, v72, v24
        v_mul_f32 v25, v73, v25
        v_mul_f32 v26, v74, v26
        v_mul_f32 v27, v75, v27
        v_mul_f32 v28, v76, v28
        v_mul_f32 v29, v77, v29
        v_mul_f32 v30, v78, v30
        v_mul_f32 v31, v79, v31
        v_mul_f32 v32, v72, v32
        v_mul_f32 v33, v73, v33
        v_mul_f32 v34, v74, v34
        v_mul_f32 v35, v75, v35
        v_mul_f32 v36, v76, v36
        v_mul_f32 v37, v77, v37
        v_mul_f32 v38, v78, v38
        v_mul_f32 v39, v79, v39
        v_mul_f32 v40, v80, v40
        v_mul_f32 v41, v81, v41
        v_mul_f32 v42, v82, v42
        v_mul_f32 v43, v83, v43
        v_mul_f32 v44, v84, v44
        v_mul_f32 v45, v85, v45
        v_mul_f32 v46, v86, v46
        v_mul_f32 v47, v87, v47
        v_mul_f32 v48, v80, v48
        v_mul_f32 v49, v81, v49
        v_mul_f32 v50, v82, v50
        v_mul_f32 v51, v83, v51
        v_mul_f32 v52, v84, v52
        v_mul_f32 v53, v85, v53
        v_mul_f32 v54, v86, v54
        v_mul_f32 v55, v87, v55
        v_mul_f32 v56, v80, v56
        v_mul_f32 v57, v81, v57
        v_mul_f32 v58, v82, v58
        v_mul_f32 v59, v83, v59
        v_mul_f32 v60, v84, v60
        v_mul_f32 v61, v85, v61
        v_mul_f32 v62, v86, v62
        v_mul_f32 v63, v87, v63
        v_mul_f32 v64, v80, v64
        v_mul_f32 v65, v81, v65
        v_mul_f32 v66, v82, v66
        v_mul_f32 v67, v83, v67
        v_mul_f32 v68, v84, v68
        v_mul_f32 v69, v85, v69
        v_mul_f32 v70, v86, v70
        v_mul_f32 v71, v87, v71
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
        v_add_u32 v233, 0, v5
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v8, s[4:5] offset:0
        global_store_dword v233, v16, s[4:5] offset:64
        global_store_dword v233, v24, s[4:5] offset:128
        global_store_dword v233, v32, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 1, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v9, s[4:5] offset:0
        global_store_dword v233, v17, s[4:5] offset:64
        global_store_dword v233, v25, s[4:5] offset:128
        global_store_dword v233, v33, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 2, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v10, s[4:5] offset:0
        global_store_dword v233, v18, s[4:5] offset:64
        global_store_dword v233, v26, s[4:5] offset:128
        global_store_dword v233, v34, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 3, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v11, s[4:5] offset:0
        global_store_dword v233, v19, s[4:5] offset:64
        global_store_dword v233, v27, s[4:5] offset:128
        global_store_dword v233, v35, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 4, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v12, s[4:5] offset:0
        global_store_dword v233, v20, s[4:5] offset:64
        global_store_dword v233, v28, s[4:5] offset:128
        global_store_dword v233, v36, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 5, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v13, s[4:5] offset:0
        global_store_dword v233, v21, s[4:5] offset:64
        global_store_dword v233, v29, s[4:5] offset:128
        global_store_dword v233, v37, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 6, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v14, s[4:5] offset:0
        global_store_dword v233, v22, s[4:5] offset:64
        global_store_dword v233, v30, s[4:5] offset:128
        global_store_dword v233, v38, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 7, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v15, s[4:5] offset:0
        global_store_dword v233, v23, s[4:5] offset:64
        global_store_dword v233, v31, s[4:5] offset:128
        global_store_dword v233, v39, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 16, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v40, s[4:5] offset:0
        global_store_dword v233, v48, s[4:5] offset:64
        global_store_dword v233, v56, s[4:5] offset:128
        global_store_dword v233, v64, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 17, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v41, s[4:5] offset:0
        global_store_dword v233, v49, s[4:5] offset:64
        global_store_dword v233, v57, s[4:5] offset:128
        global_store_dword v233, v65, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 18, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v42, s[4:5] offset:0
        global_store_dword v233, v50, s[4:5] offset:64
        global_store_dword v233, v58, s[4:5] offset:128
        global_store_dword v233, v66, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 19, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v43, s[4:5] offset:0
        global_store_dword v233, v51, s[4:5] offset:64
        global_store_dword v233, v59, s[4:5] offset:128
        global_store_dword v233, v67, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 20, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v44, s[4:5] offset:0
        global_store_dword v233, v52, s[4:5] offset:64
        global_store_dword v233, v60, s[4:5] offset:128
        global_store_dword v233, v68, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 21, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v45, s[4:5] offset:0
        global_store_dword v233, v53, s[4:5] offset:64
        global_store_dword v233, v61, s[4:5] offset:128
        global_store_dword v233, v69, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 22, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v46, s[4:5] offset:0
        global_store_dword v233, v54, s[4:5] offset:64
        global_store_dword v233, v62, s[4:5] offset:128
        global_store_dword v233, v70, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        v_add_u32 v233, 23, v5
        v_cmp_gt_u32 vcc_lo, s13, v233
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v233, s11, v233
        v_add_u32 v233, v7, v233
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v47, s[4:5] offset:0
        global_store_dword v233, v55, s[4:5] offset:64
        global_store_dword v233, v63, s[4:5] offset:128
        global_store_dword v233, v71, s[4:5] offset:192
        s_mov_b32 exec_lo, s35
        s_cmp_eq_u64 s[68:69], 0
        s_cbranch_scc1 .Lnomirror
        s_mov_b32 s71, exec_lo
        s_bitcmp1_b32 s70, 31
        s_cselect_b32 s72, 1, 0
        s_bitset0_b32 s70, 31
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 0, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_0
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v8, s[68:69] offset:0
        global_store_dword v233, v16, s[68:69] offset:64
        global_store_dword v233, v24, s[68:69] offset:128
        global_store_dword v233, v32, s[68:69] offset:192
        s_branch .Lmirrored_0_0
.Lmirror_bf16_0_0:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v8, 16, 1
        v_add3_u32 v235, v8, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v16, 16, 1
        v_add3_u32 v235, v16, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v24, 16, 1
        v_add3_u32 v235, v24, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v24, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v32, 16, 1
        v_add3_u32 v235, v32, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 1, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_1
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v9, s[68:69] offset:0
        global_store_dword v233, v17, s[68:69] offset:64
        global_store_dword v233, v25, s[68:69] offset:128
        global_store_dword v233, v33, s[68:69] offset:192
        s_branch .Lmirrored_0_1
.Lmirror_bf16_0_1:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v9, 16, 1
        v_add3_u32 v235, v9, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v17, 16, 1
        v_add3_u32 v235, v17, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v25, 16, 1
        v_add3_u32 v235, v25, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v25, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v33, 16, 1
        v_add3_u32 v235, v33, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 2, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_2
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v10, s[68:69] offset:0
        global_store_dword v233, v18, s[68:69] offset:64
        global_store_dword v233, v26, s[68:69] offset:128
        global_store_dword v233, v34, s[68:69] offset:192
        s_branch .Lmirrored_0_2
.Lmirror_bf16_0_2:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v10, 16, 1
        v_add3_u32 v235, v10, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v18, 16, 1
        v_add3_u32 v235, v18, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v26, 16, 1
        v_add3_u32 v235, v26, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v26, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v34, 16, 1
        v_add3_u32 v235, v34, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 3, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_3
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v11, s[68:69] offset:0
        global_store_dword v233, v19, s[68:69] offset:64
        global_store_dword v233, v27, s[68:69] offset:128
        global_store_dword v233, v35, s[68:69] offset:192
        s_branch .Lmirrored_0_3
.Lmirror_bf16_0_3:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v11, 16, 1
        v_add3_u32 v235, v11, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v19, 16, 1
        v_add3_u32 v235, v19, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v27, 16, 1
        v_add3_u32 v235, v27, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v27, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v35, 16, 1
        v_add3_u32 v235, v35, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 4, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_4
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v12, s[68:69] offset:0
        global_store_dword v233, v20, s[68:69] offset:64
        global_store_dword v233, v28, s[68:69] offset:128
        global_store_dword v233, v36, s[68:69] offset:192
        s_branch .Lmirrored_0_4
.Lmirror_bf16_0_4:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v12, 16, 1
        v_add3_u32 v235, v12, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v20, 16, 1
        v_add3_u32 v235, v20, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v28, 16, 1
        v_add3_u32 v235, v28, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v28, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v36, 16, 1
        v_add3_u32 v235, v36, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 5, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_5
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v13, s[68:69] offset:0
        global_store_dword v233, v21, s[68:69] offset:64
        global_store_dword v233, v29, s[68:69] offset:128
        global_store_dword v233, v37, s[68:69] offset:192
        s_branch .Lmirrored_0_5
.Lmirror_bf16_0_5:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v13, 16, 1
        v_add3_u32 v235, v13, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v21, 16, 1
        v_add3_u32 v235, v21, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v29, 16, 1
        v_add3_u32 v235, v29, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v29, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v37, 16, 1
        v_add3_u32 v235, v37, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 6, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_6
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v14, s[68:69] offset:0
        global_store_dword v233, v22, s[68:69] offset:64
        global_store_dword v233, v30, s[68:69] offset:128
        global_store_dword v233, v38, s[68:69] offset:192
        s_branch .Lmirrored_0_6
.Lmirror_bf16_0_6:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v14, 16, 1
        v_add3_u32 v235, v14, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v22, 16, 1
        v_add3_u32 v235, v22, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v30, 16, 1
        v_add3_u32 v235, v30, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v38, 16, 1
        v_add3_u32 v235, v38, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 7, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_7
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v15, s[68:69] offset:0
        global_store_dword v233, v23, s[68:69] offset:64
        global_store_dword v233, v31, s[68:69] offset:128
        global_store_dword v233, v39, s[68:69] offset:192
        s_branch .Lmirrored_0_7
.Lmirror_bf16_0_7:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v15, 16, 1
        v_add3_u32 v235, v15, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v23, 16, 1
        v_add3_u32 v235, v23, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v31, 16, 1
        v_add3_u32 v235, v31, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v31, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v39, 16, 1
        v_add3_u32 v235, v39, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_0_7:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 16, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_0
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v40, s[68:69] offset:0
        global_store_dword v233, v48, s[68:69] offset:64
        global_store_dword v233, v56, s[68:69] offset:128
        global_store_dword v233, v64, s[68:69] offset:192
        s_branch .Lmirrored_1_0
.Lmirror_bf16_1_0:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v40, 16, 1
        v_add3_u32 v235, v40, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v48, 16, 1
        v_add3_u32 v235, v48, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v48, v48
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v56, 16, 1
        v_add3_u32 v235, v56, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v56, v56
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v64, 16, 1
        v_add3_u32 v235, v64, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v64, v64
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 17, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_1
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v41, s[68:69] offset:0
        global_store_dword v233, v49, s[68:69] offset:64
        global_store_dword v233, v57, s[68:69] offset:128
        global_store_dword v233, v65, s[68:69] offset:192
        s_branch .Lmirrored_1_1
.Lmirror_bf16_1_1:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v41, 16, 1
        v_add3_u32 v235, v41, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v49, 16, 1
        v_add3_u32 v235, v49, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v49, v49
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v57, 16, 1
        v_add3_u32 v235, v57, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v57, v57
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v65, 16, 1
        v_add3_u32 v235, v65, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v65, v65
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 18, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_2
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v42, s[68:69] offset:0
        global_store_dword v233, v50, s[68:69] offset:64
        global_store_dword v233, v58, s[68:69] offset:128
        global_store_dword v233, v66, s[68:69] offset:192
        s_branch .Lmirrored_1_2
.Lmirror_bf16_1_2:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v42, 16, 1
        v_add3_u32 v235, v42, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v50, 16, 1
        v_add3_u32 v235, v50, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v50, v50
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v58, 16, 1
        v_add3_u32 v235, v58, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v58, v58
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v66, 16, 1
        v_add3_u32 v235, v66, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v66, v66
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 19, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_3
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v43, s[68:69] offset:0
        global_store_dword v233, v51, s[68:69] offset:64
        global_store_dword v233, v59, s[68:69] offset:128
        global_store_dword v233, v67, s[68:69] offset:192
        s_branch .Lmirrored_1_3
.Lmirror_bf16_1_3:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v43, 16, 1
        v_add3_u32 v235, v43, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v51, 16, 1
        v_add3_u32 v235, v51, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v51, v51
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v59, 16, 1
        v_add3_u32 v235, v59, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v59, v59
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v67, 16, 1
        v_add3_u32 v235, v67, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v67, v67
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 20, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_4
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v44, s[68:69] offset:0
        global_store_dword v233, v52, s[68:69] offset:64
        global_store_dword v233, v60, s[68:69] offset:128
        global_store_dword v233, v68, s[68:69] offset:192
        s_branch .Lmirrored_1_4
.Lmirror_bf16_1_4:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v44, 16, 1
        v_add3_u32 v235, v44, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v52, 16, 1
        v_add3_u32 v235, v52, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v52, v52
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v60, 16, 1
        v_add3_u32 v235, v60, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v60, v60
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v68, 16, 1
        v_add3_u32 v235, v68, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v68, v68
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 21, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_5
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v45, s[68:69] offset:0
        global_store_dword v233, v53, s[68:69] offset:64
        global_store_dword v233, v61, s[68:69] offset:128
        global_store_dword v233, v69, s[68:69] offset:192
        s_branch .Lmirrored_1_5
.Lmirror_bf16_1_5:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v45, 16, 1
        v_add3_u32 v235, v45, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v53, 16, 1
        v_add3_u32 v235, v53, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v53, v53
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v61, 16, 1
        v_add3_u32 v235, v61, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v61, v61
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v69, 16, 1
        v_add3_u32 v235, v69, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v69, v69
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 22, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_6
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v46, s[68:69] offset:0
        global_store_dword v233, v54, s[68:69] offset:64
        global_store_dword v233, v62, s[68:69] offset:128
        global_store_dword v233, v70, s[68:69] offset:192
        s_branch .Lmirrored_1_6
.Lmirror_bf16_1_6:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v46, 16, 1
        v_add3_u32 v235, v46, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v54, 16, 1
        v_add3_u32 v235, v54, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v54, v54
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v62, 16, 1
        v_add3_u32 v235, v62, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v62, v62
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v70, 16, 1
        v_add3_u32 v235, v70, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v70, v70
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v234, 23, v5
        v_cmp_gt_u32 vcc_lo, s70, v234
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v233, s11, v234
        v_add_u32 v233, v7, v233
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_7
        v_lshlrev_b32 v233, 2, v233
        global_store_dword v233, v47, s[68:69] offset:0
        global_store_dword v233, v55, s[68:69] offset:64
        global_store_dword v233, v63, s[68:69] offset:128
        global_store_dword v233, v71, s[68:69] offset:192
        s_branch .Lmirrored_1_7
.Lmirror_bf16_1_7:
        v_lshlrev_b32 v233, 1, v233
        v_bfe_u32 v235, v47, 16, 1
        v_add3_u32 v235, v47, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:0
        v_bfe_u32 v235, v55, 16, 1
        v_add3_u32 v235, v55, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v55, v55
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:32
        v_bfe_u32 v235, v63, 16, 1
        v_add3_u32 v235, v63, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v63, v63
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:64
        v_bfe_u32 v235, v71, 16, 1
        v_add3_u32 v235, v71, v235, 0x7fff
        v_cmp_u_f32 vcc_lo, v71, v71
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v235, v235, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v233, v235, s[68:69] offset:96
.Lmirrored_1_7:
        s_mov_b32 exec_lo, s71
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
