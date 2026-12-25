// =============================================================================
// File: q4k_int8_c32_gfx1201_v1.s
// Description: gfx1201 Q4_K product of one-run superblocks by per-token INT8 activations on v_wmma_i32_16x16x16_iu8 (Muse Glimmer 1.5's INT4w / INT8a, ADR-0050 amendment of 2026-12-19): eight waves multiply 128 rows by 32 tokens, 1 token tiles by 2 row tiles a wave; a superblock's sixteen matrix steps one exact integer from the bits of 1.5 * 2^23, then acc = fma(wm, A_b, fma(ws, S_b, acc)) dual-issued over the row's superblocks in order and the token's scale applied once at the end (tenta_quant::token_int8).
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_int8_c32_gfx1201_v1.s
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
        s_mul_i32 s21, s20, 32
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
        v_lshl_add_u32 v143, v7, 3, s22
        s_lshl_b32 s25, s29, 6
        s_wait_alu 0xfffe
        v_lshl_add_u32 v144, v7, 7, s25
        // its fragment stores: row tile r / 16 at lane r % 16, matrix steps 0 and 1 at lane half h (2 and 3 for high nibbles)
        v_lshrrev_b32 v7, 4, v5
        v_lshlrev_b32 v7, 8, v7
        v_and_b32 v8, 15, v5
        v_lshl_add_u32 v145, v8, 3, v7
        s_lshl_b32 s25, s29, 7
        s_wait_alu 0xfffe
        v_add_u32 v145, s25, v145
        // and its row's pair: PAIRS_AT + row * 8
        v_lshl_add_u32 v146, v5, 3, 16384
        // wave w: s30 = w % 4 its rows' tiles, s31 = w / 4 its tokens' tiles
        s_and_b32 s30, s28, 3
        s_lshr_b32 s31, s28, 2
        // the fragment reads: row tile tn * s30 + j at the lane, and its pairs at row 16 (tn * s30) + lane % 16
        s_mul_i32 s25, s30, 512
        s_wait_alu 0xfffe
        v_lshl_add_u32 v141, v1, 3, s25
        s_mul_i32 s25, s30, 32
        s_wait_alu 0xfffe
        v_add_u32 v8, s25, v3
        v_lshl_add_u32 v142, v8, 3, 16384
        // the wave's sixteen-token groups: g_i = s21 / 16 + s31 * tm + i; their tiles' bases, superblocks * 16 tiles a group
        s_lshl_b32 s25, s10, 12
        s_lshr_b32 s26, s21, 4
        s_mul_i32 s27, s31, 1
        s_add_u32 s26, s26, s27
        s_wait_alu 0xfffe
        s_mul_i32 s27, s26, s25
        s_add_u32 s40, s8, s27
        s_addc_u32 s41, s9, 0
        v_lshlrev_b32 v140, 3, v1
        s_lshl_b32 s25, s55, 12
        s_wait_alu 0xfffe
        v_add_u32 v140, s25, v140
        // the sums: ((g_i * superblocks + b) * 16 + 8 (lane / 16)) * 4, from the part's first superblock
        s_mul_i32 s27, s26, s10
        s_add_u32 s27, s27, s55
        s_lshl_b32 s27, s27, 6
        v_lshl_add_u32 v147, v4, 5, s27
        // the walk over the part's superblocks
        s_mov_b32 s10, s56
        s_wait_alu 0xfffe
        s_add_i32 s39, s10, -1
        s_mov_b32 s37, 0x0f0f0f0f
        s_mov_b32 s38, 0x4b400000
        v_mov_b32 v100, s38
        v_mov_b32 v101, s38
        v_mov_b32 v102, s38
        v_mov_b32 v103, s38
        v_mov_b32 v104, s38
        v_mov_b32 v105, s38
        v_mov_b32 v106, s38
        v_mov_b32 v107, s38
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
        s_mov_b32 s27, s55
        // the part's first superblock's four bundles
        global_load_dwordx2 v[126:127], v143, s[6:7]
        global_load_dwordx4 v[110:113], v144, s[6:7] offset:0
        global_load_dwordx2 v[40:41], v140, s[40:41] offset:0
        global_load_dwordx2 v[42:43], v140, s[40:41] offset:256
        global_load_dwordx2 v[44:45], v140, s[40:41] offset:512
        global_load_dwordx2 v[46:47], v140, s[40:41] offset:768
        global_load_dwordx4 v[114:117], v144, s[6:7] offset:16
        global_load_dwordx2 v[48:49], v140, s[40:41] offset:1024
        global_load_dwordx2 v[50:51], v140, s[40:41] offset:1280
        global_load_dwordx2 v[52:53], v140, s[40:41] offset:1536
        global_load_dwordx2 v[54:55], v140, s[40:41] offset:1792
        global_load_dwordx4 v[118:121], v144, s[6:7] offset:32
        global_load_dwordx2 v[56:57], v140, s[40:41] offset:2048
        global_load_dwordx2 v[58:59], v140, s[40:41] offset:2304
        global_load_dwordx2 v[60:61], v140, s[40:41] offset:2560
        global_load_dwordx2 v[62:63], v140, s[40:41] offset:2816
        global_load_dwordx4 v[122:125], v144, s[6:7] offset:48
        global_load_dwordx2 v[64:65], v140, s[40:41] offset:3072
        global_load_dwordx2 v[66:67], v140, s[40:41] offset:3328
        global_load_dwordx2 v[68:69], v140, s[40:41] offset:3584
        global_load_dwordx2 v[70:71], v140, s[40:41] offset:3840
        global_load_dwordx4 v[92:95], v147, s[64:65]
        global_load_dwordx4 v[96:99], v147, s[64:65] offset:16
.Lstep:
        // s57 the superblock's pair buffer: (s27 & 1) * PAIRS_BYTES
        s_wait_alu 0xfffe
        s_and_b32 s57, s27, 1
        s_wait_alu 0xfffe
        s_mul_i32 s57, s57, 1024
        // slab 0: its bundle, issued a superblock ago
        s_wait_loadcnt 0x11
        v_mov_b32 v108, v126
        v_mov_b32 v109, v127
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Lpaired0
        s_wait_alu 0xfffe
        v_add_u32 v139, s57, v146
        ds_store_b64 v139, v[108:109]
.Lpaired0:
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v129, s37, v110
        v_lshrrev_b32 v133, 4, v110
        v_and_b32 v133, s37, v133
        v_and_b32 v130, s37, v111
        v_lshrrev_b32 v134, 4, v111
        v_and_b32 v134, s37, v134
        v_and_b32 v131, s37, v112
        v_lshrrev_b32 v135, 4, v112
        v_and_b32 v135, s37, v135
        v_and_b32 v132, s37, v113
        v_lshrrev_b32 v136, 4, v113
        v_and_b32 v136, s37, v136
        ds_store_b64 v145, v[129:130] offset:0
        ds_store_b64 v145, v[131:132] offset:2048
        ds_store_b64 v145, v[133:134] offset:4096
        ds_store_b64 v145, v[135:136] offset:6144
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[72:73], v141 offset:0
        ds_load_b64 v[74:75], v141 offset:256
        ds_load_b64 v[76:77], v141 offset:2048
        ds_load_b64 v[78:79], v141 offset:2304
        ds_load_b64 v[80:81], v141 offset:4096
        ds_load_b64 v[82:83], v141 offset:4352
        ds_load_b64 v[84:85], v141 offset:6144
        ds_load_b64 v[86:87], v141 offset:6400
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[24:31], v[40:41], v[72:73], v[100:107] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[40:41], v[74:75], v[100:107] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[42:43], v[76:77], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[42:43], v[78:79], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[44:45], v[80:81], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[44:45], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[46:47], v[84:85], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[46:47], v[86:87], v[32:39] neg_lo:[1,1,0]
        // the pointers on to the next superblock (the last's again)
        s_cmp_lt_u32 s27, s39
        s_cselect_b32 s25, s23, 0
        s_cselect_b32 s32, 4096, 0
        s_cselect_b32 s33, 64, 0
        s_wait_alu 0xfffe
        v_add_u32 v143, s25, v143
        s_lshl_b32 s25, s25, 4
        s_wait_alu 0xfffe
        v_add_u32 v144, s25, v144
        v_add_u32 v140, s32, v140
        v_add_u32 v147, s33, v147
        // the next superblock's bundle 0
        global_load_dwordx2 v[126:127], v143, s[6:7]
        global_load_dwordx4 v[110:113], v144, s[6:7] offset:0
        global_load_dwordx2 v[40:41], v140, s[40:41] offset:0
        global_load_dwordx2 v[42:43], v140, s[40:41] offset:256
        global_load_dwordx2 v[44:45], v140, s[40:41] offset:512
        global_load_dwordx2 v[46:47], v140, s[40:41] offset:768
        s_wait_dscnt 0x0
        // slab 1: its bundle, issued a superblock ago
        s_wait_loadcnt 0x12
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v129, s37, v114
        v_lshrrev_b32 v133, 4, v114
        v_and_b32 v133, s37, v133
        v_and_b32 v130, s37, v115
        v_lshrrev_b32 v134, 4, v115
        v_and_b32 v134, s37, v134
        v_and_b32 v131, s37, v116
        v_lshrrev_b32 v135, 4, v116
        v_and_b32 v135, s37, v135
        v_and_b32 v132, s37, v117
        v_lshrrev_b32 v136, 4, v117
        v_and_b32 v136, s37, v136
        ds_store_b64 v145, v[129:130] offset:8192
        ds_store_b64 v145, v[131:132] offset:10240
        ds_store_b64 v145, v[133:134] offset:12288
        ds_store_b64 v145, v[135:136] offset:14336
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[72:73], v141 offset:8192
        ds_load_b64 v[74:75], v141 offset:8448
        ds_load_b64 v[76:77], v141 offset:10240
        ds_load_b64 v[78:79], v141 offset:10496
        ds_load_b64 v[80:81], v141 offset:12288
        ds_load_b64 v[82:83], v141 offset:12544
        ds_load_b64 v[84:85], v141 offset:14336
        ds_load_b64 v[86:87], v141 offset:14592
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[24:31], v[48:49], v[72:73], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[48:49], v[74:75], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[50:51], v[76:77], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[50:51], v[78:79], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[52:53], v[80:81], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[52:53], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[54:55], v[84:85], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[54:55], v[86:87], v[32:39] neg_lo:[1,1,0]
        // the next superblock's bundle 1
        global_load_dwordx4 v[114:117], v144, s[6:7] offset:16
        global_load_dwordx2 v[48:49], v140, s[40:41] offset:1024
        global_load_dwordx2 v[50:51], v140, s[40:41] offset:1280
        global_load_dwordx2 v[52:53], v140, s[40:41] offset:1536
        global_load_dwordx2 v[54:55], v140, s[40:41] offset:1792
        s_wait_dscnt 0x0
        // slab 2: its bundle, issued a superblock ago
        s_wait_loadcnt 0x12
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v129, s37, v118
        v_lshrrev_b32 v133, 4, v118
        v_and_b32 v133, s37, v133
        v_and_b32 v130, s37, v119
        v_lshrrev_b32 v134, 4, v119
        v_and_b32 v134, s37, v134
        v_and_b32 v131, s37, v120
        v_lshrrev_b32 v135, 4, v120
        v_and_b32 v135, s37, v135
        v_and_b32 v132, s37, v121
        v_lshrrev_b32 v136, 4, v121
        v_and_b32 v136, s37, v136
        ds_store_b64 v145, v[129:130] offset:0
        ds_store_b64 v145, v[131:132] offset:2048
        ds_store_b64 v145, v[133:134] offset:4096
        ds_store_b64 v145, v[135:136] offset:6144
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[72:73], v141 offset:0
        ds_load_b64 v[74:75], v141 offset:256
        ds_load_b64 v[76:77], v141 offset:2048
        ds_load_b64 v[78:79], v141 offset:2304
        ds_load_b64 v[80:81], v141 offset:4096
        ds_load_b64 v[82:83], v141 offset:4352
        ds_load_b64 v[84:85], v141 offset:6144
        ds_load_b64 v[86:87], v141 offset:6400
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[24:31], v[56:57], v[72:73], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[56:57], v[74:75], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[58:59], v[76:77], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[58:59], v[78:79], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[60:61], v[80:81], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[60:61], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[62:63], v[84:85], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[62:63], v[86:87], v[32:39] neg_lo:[1,1,0]
        // the next superblock's bundle 2
        global_load_dwordx4 v[118:121], v144, s[6:7] offset:32
        global_load_dwordx2 v[56:57], v140, s[40:41] offset:2048
        global_load_dwordx2 v[58:59], v140, s[40:41] offset:2304
        global_load_dwordx2 v[60:61], v140, s[40:41] offset:2560
        global_load_dwordx2 v[62:63], v140, s[40:41] offset:2816
        s_wait_dscnt 0x0
        // slab 3: its bundle, issued a superblock ago
        s_wait_loadcnt 0x10
        // the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3
        v_and_b32 v129, s37, v122
        v_lshrrev_b32 v133, 4, v122
        v_and_b32 v133, s37, v133
        v_and_b32 v130, s37, v123
        v_lshrrev_b32 v134, 4, v123
        v_and_b32 v134, s37, v134
        v_and_b32 v131, s37, v124
        v_lshrrev_b32 v135, 4, v124
        v_and_b32 v135, s37, v135
        v_and_b32 v132, s37, v125
        v_lshrrev_b32 v136, 4, v125
        v_and_b32 v136, s37, v136
        ds_store_b64 v145, v[129:130] offset:8192
        ds_store_b64 v145, v[131:132] offset:10240
        ds_store_b64 v145, v[133:134] offset:12288
        ds_store_b64 v145, v[135:136] offset:14336
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b64 v[72:73], v141 offset:8192
        ds_load_b64 v[74:75], v141 offset:8448
        ds_load_b64 v[76:77], v141 offset:10240
        ds_load_b64 v[78:79], v141 offset:10496
        ds_load_b64 v[80:81], v141 offset:12288
        ds_load_b64 v[82:83], v141 offset:12544
        ds_load_b64 v[84:85], v141 offset:14336
        ds_load_b64 v[86:87], v141 offset:14592
        s_wait_dscnt 0x0
        v_wmma_i32_16x16x16_iu8 v[24:31], v[64:65], v[72:73], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[64:65], v[74:75], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[66:67], v[76:77], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[66:67], v[78:79], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[68:69], v[80:81], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[68:69], v[82:83], v[32:39] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[24:31], v[70:71], v[84:85], v[24:31] neg_lo:[1,1,0]
        v_wmma_i32_16x16x16_iu8 v[32:39], v[70:71], v[86:87], v[32:39] neg_lo:[1,1,0]
        // the superblock's end: its rows' pairs, its tokens' sums, two fused multiply-adds a value
        v_add_u32 v139, s57, v142
        ds_load_b64 v[88:89], v139 offset:0
        ds_load_b64 v[90:91], v139 offset:128
        s_wait_dscnt 0x0
        v_dual_sub_f32 v24, v24, v100 :: v_dual_sub_f32 v25, v25, v100
        v_dual_sub_f32 v26, v26, v100 :: v_dual_sub_f32 v27, v27, v100
        v_dual_sub_f32 v28, v28, v100 :: v_dual_sub_f32 v29, v29, v100
        v_dual_sub_f32 v30, v30, v100 :: v_dual_sub_f32 v31, v31, v100
        v_dual_fmac_f32 v8, v24, v88 :: v_dual_fmac_f32 v9, v25, v88
        v_dual_fmac_f32 v10, v26, v88 :: v_dual_fmac_f32 v11, v27, v88
        v_dual_fmac_f32 v12, v28, v88 :: v_dual_fmac_f32 v13, v29, v88
        v_dual_fmac_f32 v14, v30, v88 :: v_dual_fmac_f32 v15, v31, v88
        v_dual_fmac_f32 v8, v92, v89 :: v_dual_fmac_f32 v9, v93, v89
        v_dual_fmac_f32 v10, v94, v89 :: v_dual_fmac_f32 v11, v95, v89
        v_dual_fmac_f32 v12, v96, v89 :: v_dual_fmac_f32 v13, v97, v89
        v_dual_fmac_f32 v14, v98, v89 :: v_dual_fmac_f32 v15, v99, v89
        v_dual_sub_f32 v32, v32, v100 :: v_dual_sub_f32 v33, v33, v100
        v_dual_sub_f32 v34, v34, v100 :: v_dual_sub_f32 v35, v35, v100
        v_dual_sub_f32 v36, v36, v100 :: v_dual_sub_f32 v37, v37, v100
        v_dual_sub_f32 v38, v38, v100 :: v_dual_sub_f32 v39, v39, v100
        v_dual_fmac_f32 v16, v32, v90 :: v_dual_fmac_f32 v17, v33, v90
        v_dual_fmac_f32 v18, v34, v90 :: v_dual_fmac_f32 v19, v35, v90
        v_dual_fmac_f32 v20, v36, v90 :: v_dual_fmac_f32 v21, v37, v90
        v_dual_fmac_f32 v22, v38, v90 :: v_dual_fmac_f32 v23, v39, v90
        v_dual_fmac_f32 v16, v92, v91 :: v_dual_fmac_f32 v17, v93, v91
        v_dual_fmac_f32 v18, v94, v91 :: v_dual_fmac_f32 v19, v95, v91
        v_dual_fmac_f32 v20, v96, v91 :: v_dual_fmac_f32 v21, v97, v91
        v_dual_fmac_f32 v22, v98, v91 :: v_dual_fmac_f32 v23, v99, v91
        // the next superblock's bundle 3
        global_load_dwordx4 v[122:125], v144, s[6:7] offset:48
        global_load_dwordx2 v[64:65], v140, s[40:41] offset:3072
        global_load_dwordx2 v[66:67], v140, s[40:41] offset:3328
        global_load_dwordx2 v[68:69], v140, s[40:41] offset:3584
        global_load_dwordx2 v[70:71], v140, s[40:41] offset:3840
        global_load_dwordx4 v[92:95], v147, s[64:65]
        global_load_dwordx4 v[96:99], v147, s[64:65] offset:16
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
        global_load_dwordx4 v[24:27], v6, s[16:17] offset:0
        global_load_dwordx4 v[28:31], v6, s[16:17] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v8, v24, v8
        v_mul_f32 v9, v25, v9
        v_mul_f32 v10, v26, v10
        v_mul_f32 v11, v27, v11
        v_mul_f32 v12, v28, v12
        v_mul_f32 v13, v29, v13
        v_mul_f32 v14, v30, v14
        v_mul_f32 v15, v31, v15
        v_mul_f32 v16, v24, v16
        v_mul_f32 v17, v25, v17
        v_mul_f32 v18, v26, v18
        v_mul_f32 v19, v27, v19
        v_mul_f32 v20, v28, v20
        v_mul_f32 v21, v29, v21
        v_mul_f32 v22, v30, v22
        v_mul_f32 v23, v31, v23
        // the result, token major: a lane's row 16 (tn * s30 + j) + lane % 16, its tokens
        s_mul_i32 s26, s30, 32
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s19
        s_wait_alu 0xfffe
        v_add_u32 v7, s26, v3
        s_mov_b32 s35, exec_lo
        s_cmp_eq_u32 s13, 0
        s_cselect_b32 s13, -1, s13
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 0, v5
        s_wait_alu 0xfffe
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v8, s[4:5] offset:0
        global_store_dword v137, v16, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 1, v5
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v9, s[4:5] offset:0
        global_store_dword v137, v17, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 2, v5
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v10, s[4:5] offset:0
        global_store_dword v137, v18, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 3, v5
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v11, s[4:5] offset:0
        global_store_dword v137, v19, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 4, v5
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v12, s[4:5] offset:0
        global_store_dword v137, v20, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 5, v5
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v13, s[4:5] offset:0
        global_store_dword v137, v21, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 6, v5
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v14, s[4:5] offset:0
        global_store_dword v137, v22, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        v_add_u32 v137, 7, v5
        v_cmp_gt_u32 vcc_lo, s13, v137
        s_and_b32 exec_lo, s35, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v7, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v15, s[4:5] offset:0
        global_store_dword v137, v23, s[4:5] offset:64
        s_mov_b32 exec_lo, s35
        s_cmp_eq_u64 s[68:69], 0
        s_cbranch_scc1 .Lnomirror
        s_mov_b32 s71, exec_lo
        s_bitcmp1_b32 s70, 31
        s_cselect_b32 s72, 1, 0
        s_bitset0_b32 s70, 31
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 0, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_0
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v8, s[68:69] offset:0
        global_store_dword v137, v16, s[68:69] offset:64
        s_branch .Lmirrored_0_0
.Lmirror_bf16_0_0:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v8, 16, 1
        v_add3_u32 v139, v8, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v16, 16, 1
        v_add3_u32 v139, v16, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 1, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_1
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v9, s[68:69] offset:0
        global_store_dword v137, v17, s[68:69] offset:64
        s_branch .Lmirrored_0_1
.Lmirror_bf16_0_1:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v9, 16, 1
        v_add3_u32 v139, v9, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v17, 16, 1
        v_add3_u32 v139, v17, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 2, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_2
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v10, s[68:69] offset:0
        global_store_dword v137, v18, s[68:69] offset:64
        s_branch .Lmirrored_0_2
.Lmirror_bf16_0_2:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v10, 16, 1
        v_add3_u32 v139, v10, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v18, 16, 1
        v_add3_u32 v139, v18, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 3, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_3
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v11, s[68:69] offset:0
        global_store_dword v137, v19, s[68:69] offset:64
        s_branch .Lmirrored_0_3
.Lmirror_bf16_0_3:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v11, 16, 1
        v_add3_u32 v139, v11, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v19, 16, 1
        v_add3_u32 v139, v19, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 4, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_4
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v12, s[68:69] offset:0
        global_store_dword v137, v20, s[68:69] offset:64
        s_branch .Lmirrored_0_4
.Lmirror_bf16_0_4:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v12, 16, 1
        v_add3_u32 v139, v12, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v20, 16, 1
        v_add3_u32 v139, v20, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 5, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_5
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v13, s[68:69] offset:0
        global_store_dword v137, v21, s[68:69] offset:64
        s_branch .Lmirrored_0_5
.Lmirror_bf16_0_5:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v13, 16, 1
        v_add3_u32 v139, v13, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v21, 16, 1
        v_add3_u32 v139, v21, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 6, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_6
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v14, s[68:69] offset:0
        global_store_dword v137, v22, s[68:69] offset:64
        s_branch .Lmirrored_0_6
.Lmirror_bf16_0_6:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v14, 16, 1
        v_add3_u32 v139, v14, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v22, 16, 1
        v_add3_u32 v139, v22, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v138, 7, v5
        v_cmp_gt_u32 vcc_lo, s70, v138
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v137, s11, v138
        v_add_u32 v137, v7, v137
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_7
        v_lshlrev_b32 v137, 2, v137
        global_store_dword v137, v15, s[68:69] offset:0
        global_store_dword v137, v23, s[68:69] offset:64
        s_branch .Lmirrored_0_7
.Lmirror_bf16_0_7:
        v_lshlrev_b32 v137, 1, v137
        v_bfe_u32 v139, v15, 16, 1
        v_add3_u32 v139, v15, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:0
        v_bfe_u32 v139, v23, 16, 1
        v_add3_u32 v139, v23, v139, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v139, v139, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v137, v139, s[68:69] offset:32
.Lmirrored_0_7:
        s_mov_b32 exec_lo, s71
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
