// =============================================================================
// File: q4_0_w4a8_t256_gfx1201_v1.s
// Description: gfx1201 Q4_0 prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 (Gemma 4's FP8 prompt mode, ADR-0016 amendment of 2026-12-07): eight waves multiply 128 rows by 256 tokens, four token tiles by four row tiles a wave; a block's codes q - 8 staged as exact E4M3 integers through the group segment a 64-value slab at a time, its two matrix steps summed from zero and added into the row's accumulator by one fused multiply-add by the block's half-precision scale, the token's scale applied once at the end.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4_0_w4a8_t256_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s14, s[0:1], 0x28
        s_load_dwordx2 s[16:17], s[0:1], 0x30
        s_load_dwordx2 s[48:49], s[0:1], 0x38
        s_load_dword s50, s[0:1], 0x40
        // a pair's mirror (the pair scaling series of 2026-12-12): s[68:69] the peer's slot, s70 its tokens and BF16 bit
        s_load_dwordx2 s[68:69], s[0:1], 0x70
        s_load_dword s70, s[0:1], 0x6c
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        v_readfirstlane_b32 s28, v2
        // the workgroup: its row group s18 (first row s19) and its token tile s20 (first token s21)
        s_mov_b32 s15, ttmp9
        // the split: s51 the parts, s53 this workgroup's part (the number's two lowest bits where it splits)
        s_lshr_b32 s51, s50, 24
        s_cmp_gt_u32 s51, 1
        s_cselect_b32 s52, 2, 0
        s_bfm_b32 s54, s52, 0
        s_and_b32 s53, s15, s54
        s_lshr_b32 s15, s15, s52
        s_cmp_lt_u32 s53, s51
        s_cbranch_scc1 .Lpart
        s_endpgm
.Lpart:
        // its steps: s55 the first, s56 past the last
        s_lshl_b32 s54, s53, 3
        s_sub_u32 s54, s54, 8
        s_lshr_b32 s55, s50, s54
        s_and_b32 s55, s55, 0xff
        s_cmp_eq_u32 s53, 0
        s_cselect_b32 s55, 0, s55
        s_lshl_b32 s54, s53, 3
        s_lshr_b32 s56, s50, s54
        s_and_b32 s56, s56, 0xff
        s_add_u32 s57, s53, 1
        s_cmp_eq_u32 s57, s51
        s_cselect_b32 s56, s10, s56
        s_and_b32 s20, s15, s13
        s_lshr_b32 s18, s15, s12
        s_mul_i32 s19, s18, 128
        s_lshl_b32 s21, s20, 8
        // the plane's strides: a group of 1 << shift rows holds its steps together
        s_mul_i32 s22, s10, 144
        s_lshl_b32 s22, s22, s14
        s_lshl_b32 s23, 144, s14
        s_lshl_b32 s24, 1, s14
        s_add_i32 s24, s24, -1
        // the staging thread: row t % 128, the slab's block t / 128 (wave-uniform: s29)
        s_lshr_b32 s29, s28, 2
        v_and_b32 v5, 127, v0
        v_add_u32 v6, s19, v5
        v_lshrrev_b32 v7, s14, v6
        v_mul_lo_u32 v247, s22, v7
        v_and_b32 v7, s24, v6
        v_mul_u32_u24 v7, 144, v7
        v_add_u32 v247, v7, v247
        // an odd block of a slab is loaded from 16 bytes past the slab: its scale, then its codes
        s_lshl_b32 s25, s29, 4
        s_wait_alu 0xfffe
        v_add_u32 v247, s25, v247
        // the part's first step
        s_mul_i32 s25, s55, s23
        s_wait_alu 0xfffe
        v_add_u32 v247, s25, v247
        global_load_dwordx4 v[220:223], v247, s[6:7]
        global_load_dword v224, v247, s[6:7] offset:16
        // its stores: row tile r / 16 at lane r % 16 (and + 16 for the step's upper half)
        v_lshrrev_b32 v7, 4, v5
        s_lshl_b32 s25, s29, 4
        s_wait_alu 0xfffe
        v_add_u32 v7, s25, v7
        v_lshlrev_b32 v7, 8, v7
        v_and_b32 v8, 15, v5
        v_lshl_add_u32 v248, v8, 3, v7
        // and its scale's: SLAB_CODES + (block * 128 + row) * 4
        s_lshl_b32 s25, s29, 7
        s_wait_alu 0xfffe
        v_add_u32 v8, s25, v5
        v_lshl_add_u32 v250, v8, 2, 8192
        // wave w: s30 = w % 2 its rows' sixty-fours, s31 = w / 2 its tokens' sixty-fours
        s_and_b32 s30, s28, 1
        s_lshr_b32 s31, s28, 1
        // the fragment reads: row tile 4 * s30 + j at lane, and its scales at 64 * s30 + lane % 16
        s_lshl_b32 s25, s30, 10
        s_wait_alu 0xfffe
        v_lshl_add_u32 v245, v1, 3, s25
        s_lshl_b32 s25, s30, 6
        s_wait_alu 0xfffe
        v_add_u32 v8, s25, v3
        v_lshl_add_u32 v246, v8, 2, 8192
        // the activation tiles' bases: steps * 16 tiles of 256 bytes a sixteen-token group
        s_lshl_b32 s25, s10, 12
        s_lshl_b32 s26, s20, 4
        s_lshl_b32 s27, s31, 2
        s_add_u32 s26, s26, s27
        s_wait_alu 0xfffe
        s_mul_i32 s26, s26, s25
        s_add_u32 s40, s8, s26
        s_addc_u32 s41, s9, 0
        s_add_u32 s42, s40, s25
        s_addc_u32 s43, s41, 0
        s_add_u32 s44, s42, s25
        s_addc_u32 s45, s43, 0
        s_add_u32 s46, s44, s25
        s_addc_u32 s47, s45, 0
        v_lshlrev_b32 v244, 3, v1
        s_lshl_b32 s25, s55, 12
        s_wait_alu 0xfffe
        v_add_u32 v244, s25, v244
        // the walk over the part's steps (the strides above took the row's)
        s_mov_b32 s10, s56
        // the lookup tables and the masks
        s_mov_b32 s32, 0x44403800
        s_mov_b32 s33, 0x4e4c4a48
        s_mov_b32 s34, 0xcaccced0
        s_mov_b32 s35, 0xb8c0c4c8
        s_mov_b32 s37, 0x07070707
        s_mov_b32 s38, 0x04040404
        s_add_i32 s39, s10, -1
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
        s_mov_b32 s27, s55
.Lstep:
        // slab 0: the wave's activation fragments
        global_load_dwordx2 v[168:169], v244, s[40:41] offset:0
        global_load_dwordx2 v[170:171], v244, s[42:43] offset:0
        global_load_dwordx2 v[172:173], v244, s[44:45] offset:0
        global_load_dwordx2 v[174:175], v244, s[46:47] offset:0
        global_load_dwordx2 v[176:177], v244, s[40:41] offset:256
        global_load_dwordx2 v[178:179], v244, s[42:43] offset:256
        global_load_dwordx2 v[180:181], v244, s[44:45] offset:256
        global_load_dwordx2 v[182:183], v244, s[46:47] offset:256
        global_load_dwordx2 v[184:185], v244, s[40:41] offset:512
        global_load_dwordx2 v[186:187], v244, s[42:43] offset:512
        global_load_dwordx2 v[188:189], v244, s[44:45] offset:512
        global_load_dwordx2 v[190:191], v244, s[46:47] offset:512
        global_load_dwordx2 v[192:193], v244, s[40:41] offset:768
        global_load_dwordx2 v[194:195], v244, s[42:43] offset:768
        global_load_dwordx2 v[196:197], v244, s[44:45] offset:768
        global_load_dwordx2 v[198:199], v244, s[46:47] offset:768
        v_add_u32 v244, 1024, v244
        s_wait_loadcnt 0x10
        // the block's codes and scale, realigned by the slab's parity
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Lodd0
        v_alignbyte_b32 v225, v221, v220, 2
        v_alignbyte_b32 v226, v222, v221, 2
        v_alignbyte_b32 v227, v223, v222, 2
        v_alignbyte_b32 v228, v224, v223, 2
        v_cvt_f32_f16 v249, v220
        s_branch .Ljoined0
.Lodd0:
        v_mov_b32 v225, v221
        v_mov_b32 v226, v222
        v_mov_b32 v227, v223
        v_mov_b32 v228, v224
        v_lshrrev_b32 v249, 16, v220
        v_cvt_f32_f16 v249, v249
.Ljoined0:
        // the next slab's block: this step's next, or the next step's first (the last's again)
        global_load_dwordx4 v[220:223], v247, s[6:7] offset:36
        global_load_dword v224, v247, s[6:7] offset:52
        // each nibble q as the E4M3 code of q - 8: values 0..7 the low nibbles of bytes 0..7, 8..15 of
        // bytes 8..15, 16..31 the high nibbles of the same; a piece is a lane's eight bytes
        v_and_b32 v230, s37, v225
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v236, v232, v231, v234
        v_and_b32 v230, s37, v226
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v237, v232, v231, v234
        v_and_b32 v230, s37, v227
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v238, v232, v231, v234
        v_and_b32 v230, s37, v228
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v239, v232, v231, v234
        v_lshrrev_b32 v235, 4, v225
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v240, v232, v231, v234
        v_lshrrev_b32 v235, 4, v226
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v241, v232, v231, v234
        v_lshrrev_b32 v235, 4, v227
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v242, v232, v231, v234
        v_lshrrev_b32 v235, 4, v228
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v243, v232, v231, v234
        ds_store_b64 v248, v[236:237] offset:0
        ds_store_b64 v248, v[238:239] offset:128
        ds_store_b64 v248, v[240:241] offset:2048
        ds_store_b64 v248, v[242:243] offset:2176
        ds_store_b32 v250, v249 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x2
        // block 0: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:0
        ds_load_b64 v[202:203], v245 offset:256
        ds_load_b64 v[204:205], v245 offset:512
        ds_load_b64 v[206:207], v245 offset:768
        ds_load_b64 v[208:209], v245 offset:2048
        ds_load_b64 v[210:211], v245 offset:2304
        ds_load_b64 v[212:213], v245 offset:2560
        ds_load_b64 v[214:215], v245 offset:2816
        ds_load_b32 v216, v246 offset:0
        ds_load_b32 v217, v246 offset:64
        ds_load_b32 v218, v246 offset:128
        ds_load_b32 v219, v246 offset:192
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        // block 1: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:4096
        ds_load_b64 v[202:203], v245 offset:4352
        ds_load_b64 v[204:205], v245 offset:4608
        ds_load_b64 v[206:207], v245 offset:4864
        ds_load_b64 v[208:209], v245 offset:6144
        ds_load_b64 v[210:211], v245 offset:6400
        ds_load_b64 v[212:213], v245 offset:6656
        ds_load_b64 v[214:215], v245 offset:6912
        ds_load_b32 v216, v246 offset:512
        ds_load_b32 v217, v246 offset:576
        ds_load_b32 v218, v246 offset:640
        ds_load_b32 v219, v246 offset:704
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        s_wait_dscnt 0x0
        // slab 1: the wave's activation fragments
        global_load_dwordx2 v[168:169], v244, s[40:41] offset:0
        global_load_dwordx2 v[170:171], v244, s[42:43] offset:0
        global_load_dwordx2 v[172:173], v244, s[44:45] offset:0
        global_load_dwordx2 v[174:175], v244, s[46:47] offset:0
        global_load_dwordx2 v[176:177], v244, s[40:41] offset:256
        global_load_dwordx2 v[178:179], v244, s[42:43] offset:256
        global_load_dwordx2 v[180:181], v244, s[44:45] offset:256
        global_load_dwordx2 v[182:183], v244, s[46:47] offset:256
        global_load_dwordx2 v[184:185], v244, s[40:41] offset:512
        global_load_dwordx2 v[186:187], v244, s[42:43] offset:512
        global_load_dwordx2 v[188:189], v244, s[44:45] offset:512
        global_load_dwordx2 v[190:191], v244, s[46:47] offset:512
        global_load_dwordx2 v[192:193], v244, s[40:41] offset:768
        global_load_dwordx2 v[194:195], v244, s[42:43] offset:768
        global_load_dwordx2 v[196:197], v244, s[44:45] offset:768
        global_load_dwordx2 v[198:199], v244, s[46:47] offset:768
        v_add_u32 v244, 1024, v244
        s_wait_loadcnt 0x10
        // the block's codes and scale, realigned by the slab's parity
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Lodd1
        v_alignbyte_b32 v225, v221, v220, 2
        v_alignbyte_b32 v226, v222, v221, 2
        v_alignbyte_b32 v227, v223, v222, 2
        v_alignbyte_b32 v228, v224, v223, 2
        v_cvt_f32_f16 v249, v220
        s_branch .Ljoined1
.Lodd1:
        v_mov_b32 v225, v221
        v_mov_b32 v226, v222
        v_mov_b32 v227, v223
        v_mov_b32 v228, v224
        v_lshrrev_b32 v249, 16, v220
        v_cvt_f32_f16 v249, v249
.Ljoined1:
        // the next slab's block: this step's next, or the next step's first (the last's again)
        global_load_dwordx4 v[220:223], v247, s[6:7] offset:72
        global_load_dword v224, v247, s[6:7] offset:88
        // each nibble q as the E4M3 code of q - 8: values 0..7 the low nibbles of bytes 0..7, 8..15 of
        // bytes 8..15, 16..31 the high nibbles of the same; a piece is a lane's eight bytes
        v_and_b32 v230, s37, v225
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v236, v232, v231, v234
        v_and_b32 v230, s37, v226
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v237, v232, v231, v234
        v_and_b32 v230, s37, v227
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v238, v232, v231, v234
        v_and_b32 v230, s37, v228
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v239, v232, v231, v234
        v_lshrrev_b32 v235, 4, v225
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v240, v232, v231, v234
        v_lshrrev_b32 v235, 4, v226
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v241, v232, v231, v234
        v_lshrrev_b32 v235, 4, v227
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v242, v232, v231, v234
        v_lshrrev_b32 v235, 4, v228
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v243, v232, v231, v234
        ds_store_b64 v248, v[236:237] offset:9216
        ds_store_b64 v248, v[238:239] offset:9344
        ds_store_b64 v248, v[240:241] offset:11264
        ds_store_b64 v248, v[242:243] offset:11392
        ds_store_b32 v250, v249 offset:9216
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x2
        // block 0: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:9216
        ds_load_b64 v[202:203], v245 offset:9472
        ds_load_b64 v[204:205], v245 offset:9728
        ds_load_b64 v[206:207], v245 offset:9984
        ds_load_b64 v[208:209], v245 offset:11264
        ds_load_b64 v[210:211], v245 offset:11520
        ds_load_b64 v[212:213], v245 offset:11776
        ds_load_b64 v[214:215], v245 offset:12032
        ds_load_b32 v216, v246 offset:9216
        ds_load_b32 v217, v246 offset:9280
        ds_load_b32 v218, v246 offset:9344
        ds_load_b32 v219, v246 offset:9408
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        // block 1: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:13312
        ds_load_b64 v[202:203], v245 offset:13568
        ds_load_b64 v[204:205], v245 offset:13824
        ds_load_b64 v[206:207], v245 offset:14080
        ds_load_b64 v[208:209], v245 offset:15360
        ds_load_b64 v[210:211], v245 offset:15616
        ds_load_b64 v[212:213], v245 offset:15872
        ds_load_b64 v[214:215], v245 offset:16128
        ds_load_b32 v216, v246 offset:9728
        ds_load_b32 v217, v246 offset:9792
        ds_load_b32 v218, v246 offset:9856
        ds_load_b32 v219, v246 offset:9920
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        s_wait_dscnt 0x0
        // slab 2: the wave's activation fragments
        global_load_dwordx2 v[168:169], v244, s[40:41] offset:0
        global_load_dwordx2 v[170:171], v244, s[42:43] offset:0
        global_load_dwordx2 v[172:173], v244, s[44:45] offset:0
        global_load_dwordx2 v[174:175], v244, s[46:47] offset:0
        global_load_dwordx2 v[176:177], v244, s[40:41] offset:256
        global_load_dwordx2 v[178:179], v244, s[42:43] offset:256
        global_load_dwordx2 v[180:181], v244, s[44:45] offset:256
        global_load_dwordx2 v[182:183], v244, s[46:47] offset:256
        global_load_dwordx2 v[184:185], v244, s[40:41] offset:512
        global_load_dwordx2 v[186:187], v244, s[42:43] offset:512
        global_load_dwordx2 v[188:189], v244, s[44:45] offset:512
        global_load_dwordx2 v[190:191], v244, s[46:47] offset:512
        global_load_dwordx2 v[192:193], v244, s[40:41] offset:768
        global_load_dwordx2 v[194:195], v244, s[42:43] offset:768
        global_load_dwordx2 v[196:197], v244, s[44:45] offset:768
        global_load_dwordx2 v[198:199], v244, s[46:47] offset:768
        v_add_u32 v244, 1024, v244
        s_wait_loadcnt 0x10
        // the block's codes and scale, realigned by the slab's parity
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Lodd2
        v_alignbyte_b32 v225, v221, v220, 2
        v_alignbyte_b32 v226, v222, v221, 2
        v_alignbyte_b32 v227, v223, v222, 2
        v_alignbyte_b32 v228, v224, v223, 2
        v_cvt_f32_f16 v249, v220
        s_branch .Ljoined2
.Lodd2:
        v_mov_b32 v225, v221
        v_mov_b32 v226, v222
        v_mov_b32 v227, v223
        v_mov_b32 v228, v224
        v_lshrrev_b32 v249, 16, v220
        v_cvt_f32_f16 v249, v249
.Ljoined2:
        // the next slab's block: this step's next, or the next step's first (the last's again)
        global_load_dwordx4 v[220:223], v247, s[6:7] offset:108
        global_load_dword v224, v247, s[6:7] offset:124
        // each nibble q as the E4M3 code of q - 8: values 0..7 the low nibbles of bytes 0..7, 8..15 of
        // bytes 8..15, 16..31 the high nibbles of the same; a piece is a lane's eight bytes
        v_and_b32 v230, s37, v225
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v236, v232, v231, v234
        v_and_b32 v230, s37, v226
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v237, v232, v231, v234
        v_and_b32 v230, s37, v227
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v238, v232, v231, v234
        v_and_b32 v230, s37, v228
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v239, v232, v231, v234
        v_lshrrev_b32 v235, 4, v225
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v240, v232, v231, v234
        v_lshrrev_b32 v235, 4, v226
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v241, v232, v231, v234
        v_lshrrev_b32 v235, 4, v227
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v242, v232, v231, v234
        v_lshrrev_b32 v235, 4, v228
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v243, v232, v231, v234
        ds_store_b64 v248, v[236:237] offset:0
        ds_store_b64 v248, v[238:239] offset:128
        ds_store_b64 v248, v[240:241] offset:2048
        ds_store_b64 v248, v[242:243] offset:2176
        ds_store_b32 v250, v249 offset:0
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x2
        // block 0: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:0
        ds_load_b64 v[202:203], v245 offset:256
        ds_load_b64 v[204:205], v245 offset:512
        ds_load_b64 v[206:207], v245 offset:768
        ds_load_b64 v[208:209], v245 offset:2048
        ds_load_b64 v[210:211], v245 offset:2304
        ds_load_b64 v[212:213], v245 offset:2560
        ds_load_b64 v[214:215], v245 offset:2816
        ds_load_b32 v216, v246 offset:0
        ds_load_b32 v217, v246 offset:64
        ds_load_b32 v218, v246 offset:128
        ds_load_b32 v219, v246 offset:192
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        // block 1: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:4096
        ds_load_b64 v[202:203], v245 offset:4352
        ds_load_b64 v[204:205], v245 offset:4608
        ds_load_b64 v[206:207], v245 offset:4864
        ds_load_b64 v[208:209], v245 offset:6144
        ds_load_b64 v[210:211], v245 offset:6400
        ds_load_b64 v[212:213], v245 offset:6656
        ds_load_b64 v[214:215], v245 offset:6912
        ds_load_b32 v216, v246 offset:512
        ds_load_b32 v217, v246 offset:576
        ds_load_b32 v218, v246 offset:640
        ds_load_b32 v219, v246 offset:704
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        s_wait_dscnt 0x0
        // slab 3: the wave's activation fragments
        global_load_dwordx2 v[168:169], v244, s[40:41] offset:0
        global_load_dwordx2 v[170:171], v244, s[42:43] offset:0
        global_load_dwordx2 v[172:173], v244, s[44:45] offset:0
        global_load_dwordx2 v[174:175], v244, s[46:47] offset:0
        global_load_dwordx2 v[176:177], v244, s[40:41] offset:256
        global_load_dwordx2 v[178:179], v244, s[42:43] offset:256
        global_load_dwordx2 v[180:181], v244, s[44:45] offset:256
        global_load_dwordx2 v[182:183], v244, s[46:47] offset:256
        global_load_dwordx2 v[184:185], v244, s[40:41] offset:512
        global_load_dwordx2 v[186:187], v244, s[42:43] offset:512
        global_load_dwordx2 v[188:189], v244, s[44:45] offset:512
        global_load_dwordx2 v[190:191], v244, s[46:47] offset:512
        global_load_dwordx2 v[192:193], v244, s[40:41] offset:768
        global_load_dwordx2 v[194:195], v244, s[42:43] offset:768
        global_load_dwordx2 v[196:197], v244, s[44:45] offset:768
        global_load_dwordx2 v[198:199], v244, s[46:47] offset:768
        v_add_u32 v244, 1024, v244
        s_wait_loadcnt 0x10
        // the block's codes and scale, realigned by the slab's parity
        s_cmp_eq_u32 s29, 0
        s_cbranch_scc0 .Lodd3
        v_alignbyte_b32 v225, v221, v220, 2
        v_alignbyte_b32 v226, v222, v221, 2
        v_alignbyte_b32 v227, v223, v222, 2
        v_alignbyte_b32 v228, v224, v223, 2
        v_cvt_f32_f16 v249, v220
        s_branch .Ljoined3
.Lodd3:
        v_mov_b32 v225, v221
        v_mov_b32 v226, v222
        v_mov_b32 v227, v223
        v_mov_b32 v228, v224
        v_lshrrev_b32 v249, 16, v220
        v_cvt_f32_f16 v249, v249
.Ljoined3:
        // the next slab's block: this step's next, or the next step's first (the last's again)
        s_cmp_lt_u32 s27, s39
        s_cselect_b32 s25, s23, 0
        s_wait_alu 0xfffe
        v_add_u32 v247, s25, v247
        global_load_dwordx4 v[220:223], v247, s[6:7] offset:0
        global_load_dword v224, v247, s[6:7] offset:16
        // each nibble q as the E4M3 code of q - 8: values 0..7 the low nibbles of bytes 0..7, 8..15 of
        // bytes 8..15, 16..31 the high nibbles of the same; a piece is a lane's eight bytes
        v_and_b32 v230, s37, v225
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v236, v232, v231, v234
        v_and_b32 v230, s37, v226
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v237, v232, v231, v234
        v_and_b32 v230, s37, v227
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v238, v232, v231, v234
        v_and_b32 v230, s37, v228
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 1, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v239, v232, v231, v234
        v_lshrrev_b32 v235, 4, v225
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v225
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v240, v232, v231, v234
        v_lshrrev_b32 v235, 4, v226
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v226
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v241, v232, v231, v234
        v_lshrrev_b32 v235, 4, v227
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v227
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v242, v232, v231, v234
        v_lshrrev_b32 v235, 4, v228
        v_and_b32 v230, s37, v235
        v_perm_b32 v232, s33, s32, v230
        v_perm_b32 v231, s35, s34, v230
        v_lshrrev_b32 v233, 5, v228
        v_and_or_b32 v234, v233, s38, 0x03020100
        v_perm_b32 v243, v232, v231, v234
        ds_store_b64 v248, v[236:237] offset:9216
        ds_store_b64 v248, v[238:239] offset:9344
        ds_store_b64 v248, v[240:241] offset:11264
        ds_store_b64 v248, v[242:243] offset:11392
        ds_store_b32 v250, v249 offset:9216
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        s_wait_loadcnt 0x2
        // block 0: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:9216
        ds_load_b64 v[202:203], v245 offset:9472
        ds_load_b64 v[204:205], v245 offset:9728
        ds_load_b64 v[206:207], v245 offset:9984
        ds_load_b64 v[208:209], v245 offset:11264
        ds_load_b64 v[210:211], v245 offset:11520
        ds_load_b64 v[212:213], v245 offset:11776
        ds_load_b64 v[214:215], v245 offset:12032
        ds_load_b32 v216, v246 offset:9216
        ds_load_b32 v217, v246 offset:9280
        ds_load_b32 v218, v246 offset:9344
        ds_load_b32 v219, v246 offset:9408
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[168:169], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[170:171], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[172:173], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[174:175], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[176:177], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[178:179], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[180:181], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[182:183], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        // block 1: its weight fragments and the rows' scales
        ds_load_b64 v[200:201], v245 offset:13312
        ds_load_b64 v[202:203], v245 offset:13568
        ds_load_b64 v[204:205], v245 offset:13824
        ds_load_b64 v[206:207], v245 offset:14080
        ds_load_b64 v[208:209], v245 offset:15360
        ds_load_b64 v[210:211], v245 offset:15616
        ds_load_b64 v[212:213], v245 offset:15872
        ds_load_b64 v[214:215], v245 offset:16128
        ds_load_b32 v216, v246 offset:9728
        ds_load_b32 v217, v246 offset:9792
        ds_load_b32 v218, v246 offset:9856
        ds_load_b32 v219, v246 offset:9920
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[200:201], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[208:209], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[208:209], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[208:209], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[208:209], v[160:167]
        v_dual_fmac_f32 v8, v136, v216 :: v_dual_fmac_f32 v9, v137, v216
        v_dual_fmac_f32 v10, v138, v216 :: v_dual_fmac_f32 v11, v139, v216
        v_dual_fmac_f32 v12, v140, v216 :: v_dual_fmac_f32 v13, v141, v216
        v_dual_fmac_f32 v14, v142, v216 :: v_dual_fmac_f32 v15, v143, v216
        v_dual_fmac_f32 v40, v144, v216 :: v_dual_fmac_f32 v41, v145, v216
        v_dual_fmac_f32 v42, v146, v216 :: v_dual_fmac_f32 v43, v147, v216
        v_dual_fmac_f32 v44, v148, v216 :: v_dual_fmac_f32 v45, v149, v216
        v_dual_fmac_f32 v46, v150, v216 :: v_dual_fmac_f32 v47, v151, v216
        v_dual_fmac_f32 v72, v152, v216 :: v_dual_fmac_f32 v73, v153, v216
        v_dual_fmac_f32 v74, v154, v216 :: v_dual_fmac_f32 v75, v155, v216
        v_dual_fmac_f32 v76, v156, v216 :: v_dual_fmac_f32 v77, v157, v216
        v_dual_fmac_f32 v78, v158, v216 :: v_dual_fmac_f32 v79, v159, v216
        v_dual_fmac_f32 v104, v160, v216 :: v_dual_fmac_f32 v105, v161, v216
        v_dual_fmac_f32 v106, v162, v216 :: v_dual_fmac_f32 v107, v163, v216
        v_dual_fmac_f32 v108, v164, v216 :: v_dual_fmac_f32 v109, v165, v216
        v_dual_fmac_f32 v110, v166, v216 :: v_dual_fmac_f32 v111, v167, v216
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[202:203], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[210:211], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[210:211], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[210:211], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[210:211], v[160:167]
        v_dual_fmac_f32 v16, v136, v217 :: v_dual_fmac_f32 v17, v137, v217
        v_dual_fmac_f32 v18, v138, v217 :: v_dual_fmac_f32 v19, v139, v217
        v_dual_fmac_f32 v20, v140, v217 :: v_dual_fmac_f32 v21, v141, v217
        v_dual_fmac_f32 v22, v142, v217 :: v_dual_fmac_f32 v23, v143, v217
        v_dual_fmac_f32 v48, v144, v217 :: v_dual_fmac_f32 v49, v145, v217
        v_dual_fmac_f32 v50, v146, v217 :: v_dual_fmac_f32 v51, v147, v217
        v_dual_fmac_f32 v52, v148, v217 :: v_dual_fmac_f32 v53, v149, v217
        v_dual_fmac_f32 v54, v150, v217 :: v_dual_fmac_f32 v55, v151, v217
        v_dual_fmac_f32 v80, v152, v217 :: v_dual_fmac_f32 v81, v153, v217
        v_dual_fmac_f32 v82, v154, v217 :: v_dual_fmac_f32 v83, v155, v217
        v_dual_fmac_f32 v84, v156, v217 :: v_dual_fmac_f32 v85, v157, v217
        v_dual_fmac_f32 v86, v158, v217 :: v_dual_fmac_f32 v87, v159, v217
        v_dual_fmac_f32 v112, v160, v217 :: v_dual_fmac_f32 v113, v161, v217
        v_dual_fmac_f32 v114, v162, v217 :: v_dual_fmac_f32 v115, v163, v217
        v_dual_fmac_f32 v116, v164, v217 :: v_dual_fmac_f32 v117, v165, v217
        v_dual_fmac_f32 v118, v166, v217 :: v_dual_fmac_f32 v119, v167, v217
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[204:205], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[212:213], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[212:213], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[212:213], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[212:213], v[160:167]
        v_dual_fmac_f32 v24, v136, v218 :: v_dual_fmac_f32 v25, v137, v218
        v_dual_fmac_f32 v26, v138, v218 :: v_dual_fmac_f32 v27, v139, v218
        v_dual_fmac_f32 v28, v140, v218 :: v_dual_fmac_f32 v29, v141, v218
        v_dual_fmac_f32 v30, v142, v218 :: v_dual_fmac_f32 v31, v143, v218
        v_dual_fmac_f32 v56, v144, v218 :: v_dual_fmac_f32 v57, v145, v218
        v_dual_fmac_f32 v58, v146, v218 :: v_dual_fmac_f32 v59, v147, v218
        v_dual_fmac_f32 v60, v148, v218 :: v_dual_fmac_f32 v61, v149, v218
        v_dual_fmac_f32 v62, v150, v218 :: v_dual_fmac_f32 v63, v151, v218
        v_dual_fmac_f32 v88, v152, v218 :: v_dual_fmac_f32 v89, v153, v218
        v_dual_fmac_f32 v90, v154, v218 :: v_dual_fmac_f32 v91, v155, v218
        v_dual_fmac_f32 v92, v156, v218 :: v_dual_fmac_f32 v93, v157, v218
        v_dual_fmac_f32 v94, v158, v218 :: v_dual_fmac_f32 v95, v159, v218
        v_dual_fmac_f32 v120, v160, v218 :: v_dual_fmac_f32 v121, v161, v218
        v_dual_fmac_f32 v122, v162, v218 :: v_dual_fmac_f32 v123, v163, v218
        v_dual_fmac_f32 v124, v164, v218 :: v_dual_fmac_f32 v125, v165, v218
        v_dual_fmac_f32 v126, v166, v218 :: v_dual_fmac_f32 v127, v167, v218
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[184:185], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[186:187], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[188:189], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[190:191], v[206:207], 0
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[192:193], v[214:215], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[194:195], v[214:215], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[196:197], v[214:215], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[198:199], v[214:215], v[160:167]
        v_dual_fmac_f32 v32, v136, v219 :: v_dual_fmac_f32 v33, v137, v219
        v_dual_fmac_f32 v34, v138, v219 :: v_dual_fmac_f32 v35, v139, v219
        v_dual_fmac_f32 v36, v140, v219 :: v_dual_fmac_f32 v37, v141, v219
        v_dual_fmac_f32 v38, v142, v219 :: v_dual_fmac_f32 v39, v143, v219
        v_dual_fmac_f32 v64, v144, v219 :: v_dual_fmac_f32 v65, v145, v219
        v_dual_fmac_f32 v66, v146, v219 :: v_dual_fmac_f32 v67, v147, v219
        v_dual_fmac_f32 v68, v148, v219 :: v_dual_fmac_f32 v69, v149, v219
        v_dual_fmac_f32 v70, v150, v219 :: v_dual_fmac_f32 v71, v151, v219
        v_dual_fmac_f32 v96, v152, v219 :: v_dual_fmac_f32 v97, v153, v219
        v_dual_fmac_f32 v98, v154, v219 :: v_dual_fmac_f32 v99, v155, v219
        v_dual_fmac_f32 v100, v156, v219 :: v_dual_fmac_f32 v101, v157, v219
        v_dual_fmac_f32 v102, v158, v219 :: v_dual_fmac_f32 v103, v159, v219
        v_dual_fmac_f32 v128, v160, v219 :: v_dual_fmac_f32 v129, v161, v219
        v_dual_fmac_f32 v130, v162, v219 :: v_dual_fmac_f32 v131, v163, v219
        v_dual_fmac_f32 v132, v164, v219 :: v_dual_fmac_f32 v133, v165, v219
        v_dual_fmac_f32 v134, v166, v219 :: v_dual_fmac_f32 v135, v167, v219
        s_wait_dscnt 0x0
        s_add_u32 s27, s27, 1
        s_cmp_lt_u32 s27, s10
        s_cbranch_scc1 .Lstep
        s_cmp_gt_u32 s51, 1
        s_cbranch_scc0 .Lwhole
        // s58 the wave's slot ((row group's token tile: the workgroup's number past its part) * 8 + wave), s[60:61] its counter, s[62:63] its part 0's sums
        s_lshl_b32 s58, s15, 3
        s_add_u32 s58, s58, s28
        s_lshl_b32 s59, s58, 2
        s_add_u32 s60, s48, s59
        s_addc_u32 s61, s49, 0
        s_mul_i32 s59, s58, s51
        s_mul_i32 s59, s59, 16384
        s_add_u32 s59, s59, 65536
        s_add_u32 s62, s48, s59
        s_addc_u32 s63, s49, 0
        // this part's sums, unscaled
        s_mul_i32 s59, s53, 16384
        s_add_u32 s64, s62, s59
        s_addc_u32 s65, s63, 0
        v_lshlrev_b32 v249, 4, v1
        global_store_dwordx4 v249, v[8:11], s[64:65] offset:0 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[12:15], s[64:65] offset:512 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[16:19], s[64:65] offset:1024 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[20:23], s[64:65] offset:1536 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[24:27], s[64:65] offset:2048 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[28:31], s[64:65] offset:2560 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[32:35], s[64:65] offset:3072 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[36:39], s[64:65] offset:3584 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[40:43], s[64:65] offset:4096 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[44:47], s[64:65] offset:4608 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[48:51], s[64:65] offset:5120 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[52:55], s[64:65] offset:5632 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[56:59], s[64:65] offset:6144 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[60:63], s[64:65] offset:6656 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[64:67], s[64:65] offset:7168 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[68:71], s[64:65] offset:7680 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[72:75], s[64:65] offset:8192 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[76:79], s[64:65] offset:8704 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[80:83], s[64:65] offset:9216 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[84:87], s[64:65] offset:9728 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[88:91], s[64:65] offset:10240 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[92:95], s[64:65] offset:10752 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[96:99], s[64:65] offset:11264 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[100:103], s[64:65] offset:11776 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[104:107], s[64:65] offset:12288 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[108:111], s[64:65] offset:12800 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[112:115], s[64:65] offset:13312 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[116:119], s[64:65] offset:13824 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[120:123], s[64:65] offset:14336 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[124:127], s[64:65] offset:14848 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[128:131], s[64:65] offset:15360 scope:SCOPE_DEV
        global_store_dwordx4 v249, v[132:135], s[64:65] offset:15872 scope:SCOPE_DEV
        // published at device scope, then counted in by the wave's first lane
        global_wb scope:SCOPE_DEV
        s_wait_storecnt 0x0
        v_mov_b32 v230, 0
        v_mov_b32 v250, 1
        s_mov_b32 s66, exec_lo
        s_mov_b32 exec_lo, 1
        global_atomic_add_u32 v250, v230, v250, s[60:61] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        s_mov_b32 exec_lo, s66
        v_readfirstlane_b32 s67, v250
        s_add_u32 s67, s67, 1
        s_cmp_eq_u32 s67, s51
        s_cbranch_scc1 .Llast_part
        s_endpgm
.Llast_part:
        // an acquire at device scope; the counter back to zero for the next dispatch
        global_inv scope:SCOPE_DEV
        s_mov_b32 exec_lo, 1
        global_store_dword v230, v230, s[60:61] scope:SCOPE_DEV
        s_mov_b32 exec_lo, s66
        // part 0's sums, then each later part's added in part order
        global_load_dwordx4 v[8:11], v249, s[62:63] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[12:15], v249, s[62:63] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[16:19], v249, s[62:63] offset:1024 scope:SCOPE_DEV
        global_load_dwordx4 v[20:23], v249, s[62:63] offset:1536 scope:SCOPE_DEV
        global_load_dwordx4 v[24:27], v249, s[62:63] offset:2048 scope:SCOPE_DEV
        global_load_dwordx4 v[28:31], v249, s[62:63] offset:2560 scope:SCOPE_DEV
        global_load_dwordx4 v[32:35], v249, s[62:63] offset:3072 scope:SCOPE_DEV
        global_load_dwordx4 v[36:39], v249, s[62:63] offset:3584 scope:SCOPE_DEV
        global_load_dwordx4 v[40:43], v249, s[62:63] offset:4096 scope:SCOPE_DEV
        global_load_dwordx4 v[44:47], v249, s[62:63] offset:4608 scope:SCOPE_DEV
        global_load_dwordx4 v[48:51], v249, s[62:63] offset:5120 scope:SCOPE_DEV
        global_load_dwordx4 v[52:55], v249, s[62:63] offset:5632 scope:SCOPE_DEV
        global_load_dwordx4 v[56:59], v249, s[62:63] offset:6144 scope:SCOPE_DEV
        global_load_dwordx4 v[60:63], v249, s[62:63] offset:6656 scope:SCOPE_DEV
        global_load_dwordx4 v[64:67], v249, s[62:63] offset:7168 scope:SCOPE_DEV
        global_load_dwordx4 v[68:71], v249, s[62:63] offset:7680 scope:SCOPE_DEV
        global_load_dwordx4 v[72:75], v249, s[62:63] offset:8192 scope:SCOPE_DEV
        global_load_dwordx4 v[76:79], v249, s[62:63] offset:8704 scope:SCOPE_DEV
        global_load_dwordx4 v[80:83], v249, s[62:63] offset:9216 scope:SCOPE_DEV
        global_load_dwordx4 v[84:87], v249, s[62:63] offset:9728 scope:SCOPE_DEV
        global_load_dwordx4 v[88:91], v249, s[62:63] offset:10240 scope:SCOPE_DEV
        global_load_dwordx4 v[92:95], v249, s[62:63] offset:10752 scope:SCOPE_DEV
        global_load_dwordx4 v[96:99], v249, s[62:63] offset:11264 scope:SCOPE_DEV
        global_load_dwordx4 v[100:103], v249, s[62:63] offset:11776 scope:SCOPE_DEV
        global_load_dwordx4 v[104:107], v249, s[62:63] offset:12288 scope:SCOPE_DEV
        global_load_dwordx4 v[108:111], v249, s[62:63] offset:12800 scope:SCOPE_DEV
        global_load_dwordx4 v[112:115], v249, s[62:63] offset:13312 scope:SCOPE_DEV
        global_load_dwordx4 v[116:119], v249, s[62:63] offset:13824 scope:SCOPE_DEV
        global_load_dwordx4 v[120:123], v249, s[62:63] offset:14336 scope:SCOPE_DEV
        global_load_dwordx4 v[124:127], v249, s[62:63] offset:14848 scope:SCOPE_DEV
        global_load_dwordx4 v[128:131], v249, s[62:63] offset:15360 scope:SCOPE_DEV
        global_load_dwordx4 v[132:135], v249, s[62:63] offset:15872 scope:SCOPE_DEV
        s_cmp_gt_u32 s51, 1
        s_cbranch_scc0 .Lparts_added
        s_add_u32 s62, s62, 16384
        s_addc_u32 s63, s63, 0
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:1024 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:1536 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:2048 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:2560 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:3072 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:3584 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v8, v8, v136
        v_add_f32 v9, v9, v137
        v_add_f32 v10, v10, v138
        v_add_f32 v11, v11, v139
        v_add_f32 v12, v12, v140
        v_add_f32 v13, v13, v141
        v_add_f32 v14, v14, v142
        v_add_f32 v15, v15, v143
        v_add_f32 v16, v16, v144
        v_add_f32 v17, v17, v145
        v_add_f32 v18, v18, v146
        v_add_f32 v19, v19, v147
        v_add_f32 v20, v20, v148
        v_add_f32 v21, v21, v149
        v_add_f32 v22, v22, v150
        v_add_f32 v23, v23, v151
        v_add_f32 v24, v24, v152
        v_add_f32 v25, v25, v153
        v_add_f32 v26, v26, v154
        v_add_f32 v27, v27, v155
        v_add_f32 v28, v28, v156
        v_add_f32 v29, v29, v157
        v_add_f32 v30, v30, v158
        v_add_f32 v31, v31, v159
        v_add_f32 v32, v32, v160
        v_add_f32 v33, v33, v161
        v_add_f32 v34, v34, v162
        v_add_f32 v35, v35, v163
        v_add_f32 v36, v36, v164
        v_add_f32 v37, v37, v165
        v_add_f32 v38, v38, v166
        v_add_f32 v39, v39, v167
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:4096 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:4608 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:5120 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:5632 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:6144 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:6656 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:7168 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:7680 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v136
        v_add_f32 v41, v41, v137
        v_add_f32 v42, v42, v138
        v_add_f32 v43, v43, v139
        v_add_f32 v44, v44, v140
        v_add_f32 v45, v45, v141
        v_add_f32 v46, v46, v142
        v_add_f32 v47, v47, v143
        v_add_f32 v48, v48, v144
        v_add_f32 v49, v49, v145
        v_add_f32 v50, v50, v146
        v_add_f32 v51, v51, v147
        v_add_f32 v52, v52, v148
        v_add_f32 v53, v53, v149
        v_add_f32 v54, v54, v150
        v_add_f32 v55, v55, v151
        v_add_f32 v56, v56, v152
        v_add_f32 v57, v57, v153
        v_add_f32 v58, v58, v154
        v_add_f32 v59, v59, v155
        v_add_f32 v60, v60, v156
        v_add_f32 v61, v61, v157
        v_add_f32 v62, v62, v158
        v_add_f32 v63, v63, v159
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:8192 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:8704 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:9216 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:9728 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:10240 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:10752 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:11264 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:11776 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v72, v72, v136
        v_add_f32 v73, v73, v137
        v_add_f32 v74, v74, v138
        v_add_f32 v75, v75, v139
        v_add_f32 v76, v76, v140
        v_add_f32 v77, v77, v141
        v_add_f32 v78, v78, v142
        v_add_f32 v79, v79, v143
        v_add_f32 v80, v80, v144
        v_add_f32 v81, v81, v145
        v_add_f32 v82, v82, v146
        v_add_f32 v83, v83, v147
        v_add_f32 v84, v84, v148
        v_add_f32 v85, v85, v149
        v_add_f32 v86, v86, v150
        v_add_f32 v87, v87, v151
        v_add_f32 v88, v88, v152
        v_add_f32 v89, v89, v153
        v_add_f32 v90, v90, v154
        v_add_f32 v91, v91, v155
        v_add_f32 v92, v92, v156
        v_add_f32 v93, v93, v157
        v_add_f32 v94, v94, v158
        v_add_f32 v95, v95, v159
        v_add_f32 v96, v96, v160
        v_add_f32 v97, v97, v161
        v_add_f32 v98, v98, v162
        v_add_f32 v99, v99, v163
        v_add_f32 v100, v100, v164
        v_add_f32 v101, v101, v165
        v_add_f32 v102, v102, v166
        v_add_f32 v103, v103, v167
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:12288 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:12800 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:13312 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:13824 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:14336 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:14848 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:15360 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:15872 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v104, v104, v136
        v_add_f32 v105, v105, v137
        v_add_f32 v106, v106, v138
        v_add_f32 v107, v107, v139
        v_add_f32 v108, v108, v140
        v_add_f32 v109, v109, v141
        v_add_f32 v110, v110, v142
        v_add_f32 v111, v111, v143
        v_add_f32 v112, v112, v144
        v_add_f32 v113, v113, v145
        v_add_f32 v114, v114, v146
        v_add_f32 v115, v115, v147
        v_add_f32 v116, v116, v148
        v_add_f32 v117, v117, v149
        v_add_f32 v118, v118, v150
        v_add_f32 v119, v119, v151
        v_add_f32 v120, v120, v152
        v_add_f32 v121, v121, v153
        v_add_f32 v122, v122, v154
        v_add_f32 v123, v123, v155
        v_add_f32 v124, v124, v156
        v_add_f32 v125, v125, v157
        v_add_f32 v126, v126, v158
        v_add_f32 v127, v127, v159
        v_add_f32 v128, v128, v160
        v_add_f32 v129, v129, v161
        v_add_f32 v130, v130, v162
        v_add_f32 v131, v131, v163
        v_add_f32 v132, v132, v164
        v_add_f32 v133, v133, v165
        v_add_f32 v134, v134, v166
        v_add_f32 v135, v135, v167
        s_cmp_gt_u32 s51, 2
        s_cbranch_scc0 .Lparts_added
        s_add_u32 s62, s62, 16384
        s_addc_u32 s63, s63, 0
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:0 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:512 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:1024 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:1536 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:2048 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:2560 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:3072 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:3584 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v8, v8, v136
        v_add_f32 v9, v9, v137
        v_add_f32 v10, v10, v138
        v_add_f32 v11, v11, v139
        v_add_f32 v12, v12, v140
        v_add_f32 v13, v13, v141
        v_add_f32 v14, v14, v142
        v_add_f32 v15, v15, v143
        v_add_f32 v16, v16, v144
        v_add_f32 v17, v17, v145
        v_add_f32 v18, v18, v146
        v_add_f32 v19, v19, v147
        v_add_f32 v20, v20, v148
        v_add_f32 v21, v21, v149
        v_add_f32 v22, v22, v150
        v_add_f32 v23, v23, v151
        v_add_f32 v24, v24, v152
        v_add_f32 v25, v25, v153
        v_add_f32 v26, v26, v154
        v_add_f32 v27, v27, v155
        v_add_f32 v28, v28, v156
        v_add_f32 v29, v29, v157
        v_add_f32 v30, v30, v158
        v_add_f32 v31, v31, v159
        v_add_f32 v32, v32, v160
        v_add_f32 v33, v33, v161
        v_add_f32 v34, v34, v162
        v_add_f32 v35, v35, v163
        v_add_f32 v36, v36, v164
        v_add_f32 v37, v37, v165
        v_add_f32 v38, v38, v166
        v_add_f32 v39, v39, v167
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:4096 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:4608 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:5120 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:5632 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:6144 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:6656 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:7168 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:7680 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v40, v40, v136
        v_add_f32 v41, v41, v137
        v_add_f32 v42, v42, v138
        v_add_f32 v43, v43, v139
        v_add_f32 v44, v44, v140
        v_add_f32 v45, v45, v141
        v_add_f32 v46, v46, v142
        v_add_f32 v47, v47, v143
        v_add_f32 v48, v48, v144
        v_add_f32 v49, v49, v145
        v_add_f32 v50, v50, v146
        v_add_f32 v51, v51, v147
        v_add_f32 v52, v52, v148
        v_add_f32 v53, v53, v149
        v_add_f32 v54, v54, v150
        v_add_f32 v55, v55, v151
        v_add_f32 v56, v56, v152
        v_add_f32 v57, v57, v153
        v_add_f32 v58, v58, v154
        v_add_f32 v59, v59, v155
        v_add_f32 v60, v60, v156
        v_add_f32 v61, v61, v157
        v_add_f32 v62, v62, v158
        v_add_f32 v63, v63, v159
        v_add_f32 v64, v64, v160
        v_add_f32 v65, v65, v161
        v_add_f32 v66, v66, v162
        v_add_f32 v67, v67, v163
        v_add_f32 v68, v68, v164
        v_add_f32 v69, v69, v165
        v_add_f32 v70, v70, v166
        v_add_f32 v71, v71, v167
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:8192 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:8704 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:9216 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:9728 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:10240 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:10752 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:11264 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:11776 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v72, v72, v136
        v_add_f32 v73, v73, v137
        v_add_f32 v74, v74, v138
        v_add_f32 v75, v75, v139
        v_add_f32 v76, v76, v140
        v_add_f32 v77, v77, v141
        v_add_f32 v78, v78, v142
        v_add_f32 v79, v79, v143
        v_add_f32 v80, v80, v144
        v_add_f32 v81, v81, v145
        v_add_f32 v82, v82, v146
        v_add_f32 v83, v83, v147
        v_add_f32 v84, v84, v148
        v_add_f32 v85, v85, v149
        v_add_f32 v86, v86, v150
        v_add_f32 v87, v87, v151
        v_add_f32 v88, v88, v152
        v_add_f32 v89, v89, v153
        v_add_f32 v90, v90, v154
        v_add_f32 v91, v91, v155
        v_add_f32 v92, v92, v156
        v_add_f32 v93, v93, v157
        v_add_f32 v94, v94, v158
        v_add_f32 v95, v95, v159
        v_add_f32 v96, v96, v160
        v_add_f32 v97, v97, v161
        v_add_f32 v98, v98, v162
        v_add_f32 v99, v99, v163
        v_add_f32 v100, v100, v164
        v_add_f32 v101, v101, v165
        v_add_f32 v102, v102, v166
        v_add_f32 v103, v103, v167
        global_load_dwordx4 v[136:139], v249, s[62:63] offset:12288 scope:SCOPE_DEV
        global_load_dwordx4 v[140:143], v249, s[62:63] offset:12800 scope:SCOPE_DEV
        global_load_dwordx4 v[144:147], v249, s[62:63] offset:13312 scope:SCOPE_DEV
        global_load_dwordx4 v[148:151], v249, s[62:63] offset:13824 scope:SCOPE_DEV
        global_load_dwordx4 v[152:155], v249, s[62:63] offset:14336 scope:SCOPE_DEV
        global_load_dwordx4 v[156:159], v249, s[62:63] offset:14848 scope:SCOPE_DEV
        global_load_dwordx4 v[160:163], v249, s[62:63] offset:15360 scope:SCOPE_DEV
        global_load_dwordx4 v[164:167], v249, s[62:63] offset:15872 scope:SCOPE_DEV
        s_wait_loadcnt 0x0
        v_add_f32 v104, v104, v136
        v_add_f32 v105, v105, v137
        v_add_f32 v106, v106, v138
        v_add_f32 v107, v107, v139
        v_add_f32 v108, v108, v140
        v_add_f32 v109, v109, v141
        v_add_f32 v110, v110, v142
        v_add_f32 v111, v111, v143
        v_add_f32 v112, v112, v144
        v_add_f32 v113, v113, v145
        v_add_f32 v114, v114, v146
        v_add_f32 v115, v115, v147
        v_add_f32 v116, v116, v148
        v_add_f32 v117, v117, v149
        v_add_f32 v118, v118, v150
        v_add_f32 v119, v119, v151
        v_add_f32 v120, v120, v152
        v_add_f32 v121, v121, v153
        v_add_f32 v122, v122, v154
        v_add_f32 v123, v123, v155
        v_add_f32 v124, v124, v156
        v_add_f32 v125, v125, v157
        v_add_f32 v126, v126, v158
        v_add_f32 v127, v127, v159
        v_add_f32 v128, v128, v160
        v_add_f32 v129, v129, v161
        v_add_f32 v130, v130, v162
        v_add_f32 v131, v131, v163
        v_add_f32 v132, v132, v164
        v_add_f32 v133, v133, v165
        v_add_f32 v134, v134, v166
        v_add_f32 v135, v135, v167
.Lparts_added:
        s_wait_loadcnt 0x0
.Lwhole:
        // each value times its token's scale: a lane's eight values are tokens 8 * (lane / 16) + e
        s_lshl_b32 s25, s31, 6
        s_wait_alu 0xfffe
        s_add_u32 s25, s25, s21
        v_lshlrev_b32 v5, 3, v4
        s_wait_alu 0xfffe
        v_add_u32 v5, s25, v5
        v_lshlrev_b32 v6, 2, v5
        global_load_dwordx4 v[168:171], v6, s[16:17] offset:0
        global_load_dwordx4 v[172:175], v6, s[16:17] offset:16
        global_load_dwordx4 v[176:179], v6, s[16:17] offset:64
        global_load_dwordx4 v[180:183], v6, s[16:17] offset:80
        global_load_dwordx4 v[184:187], v6, s[16:17] offset:128
        global_load_dwordx4 v[188:191], v6, s[16:17] offset:144
        global_load_dwordx4 v[192:195], v6, s[16:17] offset:192
        global_load_dwordx4 v[196:199], v6, s[16:17] offset:208
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mul_f32 v8, v168, v8
        v_mul_f32 v9, v169, v9
        v_mul_f32 v10, v170, v10
        v_mul_f32 v11, v171, v11
        v_mul_f32 v12, v172, v12
        v_mul_f32 v13, v173, v13
        v_mul_f32 v14, v174, v14
        v_mul_f32 v15, v175, v15
        v_mul_f32 v16, v168, v16
        v_mul_f32 v17, v169, v17
        v_mul_f32 v18, v170, v18
        v_mul_f32 v19, v171, v19
        v_mul_f32 v20, v172, v20
        v_mul_f32 v21, v173, v21
        v_mul_f32 v22, v174, v22
        v_mul_f32 v23, v175, v23
        v_mul_f32 v24, v168, v24
        v_mul_f32 v25, v169, v25
        v_mul_f32 v26, v170, v26
        v_mul_f32 v27, v171, v27
        v_mul_f32 v28, v172, v28
        v_mul_f32 v29, v173, v29
        v_mul_f32 v30, v174, v30
        v_mul_f32 v31, v175, v31
        v_mul_f32 v32, v168, v32
        v_mul_f32 v33, v169, v33
        v_mul_f32 v34, v170, v34
        v_mul_f32 v35, v171, v35
        v_mul_f32 v36, v172, v36
        v_mul_f32 v37, v173, v37
        v_mul_f32 v38, v174, v38
        v_mul_f32 v39, v175, v39
        v_mul_f32 v40, v176, v40
        v_mul_f32 v41, v177, v41
        v_mul_f32 v42, v178, v42
        v_mul_f32 v43, v179, v43
        v_mul_f32 v44, v180, v44
        v_mul_f32 v45, v181, v45
        v_mul_f32 v46, v182, v46
        v_mul_f32 v47, v183, v47
        v_mul_f32 v48, v176, v48
        v_mul_f32 v49, v177, v49
        v_mul_f32 v50, v178, v50
        v_mul_f32 v51, v179, v51
        v_mul_f32 v52, v180, v52
        v_mul_f32 v53, v181, v53
        v_mul_f32 v54, v182, v54
        v_mul_f32 v55, v183, v55
        v_mul_f32 v56, v176, v56
        v_mul_f32 v57, v177, v57
        v_mul_f32 v58, v178, v58
        v_mul_f32 v59, v179, v59
        v_mul_f32 v60, v180, v60
        v_mul_f32 v61, v181, v61
        v_mul_f32 v62, v182, v62
        v_mul_f32 v63, v183, v63
        v_mul_f32 v64, v176, v64
        v_mul_f32 v65, v177, v65
        v_mul_f32 v66, v178, v66
        v_mul_f32 v67, v179, v67
        v_mul_f32 v68, v180, v68
        v_mul_f32 v69, v181, v69
        v_mul_f32 v70, v182, v70
        v_mul_f32 v71, v183, v71
        v_mul_f32 v72, v184, v72
        v_mul_f32 v73, v185, v73
        v_mul_f32 v74, v186, v74
        v_mul_f32 v75, v187, v75
        v_mul_f32 v76, v188, v76
        v_mul_f32 v77, v189, v77
        v_mul_f32 v78, v190, v78
        v_mul_f32 v79, v191, v79
        v_mul_f32 v80, v184, v80
        v_mul_f32 v81, v185, v81
        v_mul_f32 v82, v186, v82
        v_mul_f32 v83, v187, v83
        v_mul_f32 v84, v188, v84
        v_mul_f32 v85, v189, v85
        v_mul_f32 v86, v190, v86
        v_mul_f32 v87, v191, v87
        v_mul_f32 v88, v184, v88
        v_mul_f32 v89, v185, v89
        v_mul_f32 v90, v186, v90
        v_mul_f32 v91, v187, v91
        v_mul_f32 v92, v188, v92
        v_mul_f32 v93, v189, v93
        v_mul_f32 v94, v190, v94
        v_mul_f32 v95, v191, v95
        v_mul_f32 v96, v184, v96
        v_mul_f32 v97, v185, v97
        v_mul_f32 v98, v186, v98
        v_mul_f32 v99, v187, v99
        v_mul_f32 v100, v188, v100
        v_mul_f32 v101, v189, v101
        v_mul_f32 v102, v190, v102
        v_mul_f32 v103, v191, v103
        v_mul_f32 v104, v192, v104
        v_mul_f32 v105, v193, v105
        v_mul_f32 v106, v194, v106
        v_mul_f32 v107, v195, v107
        v_mul_f32 v108, v196, v108
        v_mul_f32 v109, v197, v109
        v_mul_f32 v110, v198, v110
        v_mul_f32 v111, v199, v111
        v_mul_f32 v112, v192, v112
        v_mul_f32 v113, v193, v113
        v_mul_f32 v114, v194, v114
        v_mul_f32 v115, v195, v115
        v_mul_f32 v116, v196, v116
        v_mul_f32 v117, v197, v117
        v_mul_f32 v118, v198, v118
        v_mul_f32 v119, v199, v119
        v_mul_f32 v120, v192, v120
        v_mul_f32 v121, v193, v121
        v_mul_f32 v122, v194, v122
        v_mul_f32 v123, v195, v123
        v_mul_f32 v124, v196, v124
        v_mul_f32 v125, v197, v125
        v_mul_f32 v126, v198, v126
        v_mul_f32 v127, v199, v127
        v_mul_f32 v128, v192, v128
        v_mul_f32 v129, v193, v129
        v_mul_f32 v130, v194, v130
        v_mul_f32 v131, v195, v131
        v_mul_f32 v132, v196, v132
        v_mul_f32 v133, v197, v133
        v_mul_f32 v134, v198, v134
        v_mul_f32 v135, v199, v135
        // the result, token major: a lane's row 64 * (w % 2) + 16 j + lane % 16, its tokens
        s_lshl_b32 s26, s30, 6
        s_add_u32 s26, s26, s19
        v_add_u32 v7, s26, v3
        v_add_u32 v249, 0, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v8, s[4:5] offset:0
        global_store_dword v249, v16, s[4:5] offset:64
        global_store_dword v249, v24, s[4:5] offset:128
        global_store_dword v249, v32, s[4:5] offset:192
        v_add_u32 v249, 1, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v9, s[4:5] offset:0
        global_store_dword v249, v17, s[4:5] offset:64
        global_store_dword v249, v25, s[4:5] offset:128
        global_store_dword v249, v33, s[4:5] offset:192
        v_add_u32 v249, 2, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v10, s[4:5] offset:0
        global_store_dword v249, v18, s[4:5] offset:64
        global_store_dword v249, v26, s[4:5] offset:128
        global_store_dword v249, v34, s[4:5] offset:192
        v_add_u32 v249, 3, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v11, s[4:5] offset:0
        global_store_dword v249, v19, s[4:5] offset:64
        global_store_dword v249, v27, s[4:5] offset:128
        global_store_dword v249, v35, s[4:5] offset:192
        v_add_u32 v249, 4, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v12, s[4:5] offset:0
        global_store_dword v249, v20, s[4:5] offset:64
        global_store_dword v249, v28, s[4:5] offset:128
        global_store_dword v249, v36, s[4:5] offset:192
        v_add_u32 v249, 5, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v13, s[4:5] offset:0
        global_store_dword v249, v21, s[4:5] offset:64
        global_store_dword v249, v29, s[4:5] offset:128
        global_store_dword v249, v37, s[4:5] offset:192
        v_add_u32 v249, 6, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v14, s[4:5] offset:0
        global_store_dword v249, v22, s[4:5] offset:64
        global_store_dword v249, v30, s[4:5] offset:128
        global_store_dword v249, v38, s[4:5] offset:192
        v_add_u32 v249, 7, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v15, s[4:5] offset:0
        global_store_dword v249, v23, s[4:5] offset:64
        global_store_dword v249, v31, s[4:5] offset:128
        global_store_dword v249, v39, s[4:5] offset:192
        v_add_u32 v249, 16, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v40, s[4:5] offset:0
        global_store_dword v249, v48, s[4:5] offset:64
        global_store_dword v249, v56, s[4:5] offset:128
        global_store_dword v249, v64, s[4:5] offset:192
        v_add_u32 v249, 17, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v41, s[4:5] offset:0
        global_store_dword v249, v49, s[4:5] offset:64
        global_store_dword v249, v57, s[4:5] offset:128
        global_store_dword v249, v65, s[4:5] offset:192
        v_add_u32 v249, 18, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v42, s[4:5] offset:0
        global_store_dword v249, v50, s[4:5] offset:64
        global_store_dword v249, v58, s[4:5] offset:128
        global_store_dword v249, v66, s[4:5] offset:192
        v_add_u32 v249, 19, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v43, s[4:5] offset:0
        global_store_dword v249, v51, s[4:5] offset:64
        global_store_dword v249, v59, s[4:5] offset:128
        global_store_dword v249, v67, s[4:5] offset:192
        v_add_u32 v249, 20, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v44, s[4:5] offset:0
        global_store_dword v249, v52, s[4:5] offset:64
        global_store_dword v249, v60, s[4:5] offset:128
        global_store_dword v249, v68, s[4:5] offset:192
        v_add_u32 v249, 21, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v45, s[4:5] offset:0
        global_store_dword v249, v53, s[4:5] offset:64
        global_store_dword v249, v61, s[4:5] offset:128
        global_store_dword v249, v69, s[4:5] offset:192
        v_add_u32 v249, 22, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v46, s[4:5] offset:0
        global_store_dword v249, v54, s[4:5] offset:64
        global_store_dword v249, v62, s[4:5] offset:128
        global_store_dword v249, v70, s[4:5] offset:192
        v_add_u32 v249, 23, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v47, s[4:5] offset:0
        global_store_dword v249, v55, s[4:5] offset:64
        global_store_dword v249, v63, s[4:5] offset:128
        global_store_dword v249, v71, s[4:5] offset:192
        v_add_u32 v249, 32, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v72, s[4:5] offset:0
        global_store_dword v249, v80, s[4:5] offset:64
        global_store_dword v249, v88, s[4:5] offset:128
        global_store_dword v249, v96, s[4:5] offset:192
        v_add_u32 v249, 33, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v73, s[4:5] offset:0
        global_store_dword v249, v81, s[4:5] offset:64
        global_store_dword v249, v89, s[4:5] offset:128
        global_store_dword v249, v97, s[4:5] offset:192
        v_add_u32 v249, 34, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v74, s[4:5] offset:0
        global_store_dword v249, v82, s[4:5] offset:64
        global_store_dword v249, v90, s[4:5] offset:128
        global_store_dword v249, v98, s[4:5] offset:192
        v_add_u32 v249, 35, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v75, s[4:5] offset:0
        global_store_dword v249, v83, s[4:5] offset:64
        global_store_dword v249, v91, s[4:5] offset:128
        global_store_dword v249, v99, s[4:5] offset:192
        v_add_u32 v249, 36, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v76, s[4:5] offset:0
        global_store_dword v249, v84, s[4:5] offset:64
        global_store_dword v249, v92, s[4:5] offset:128
        global_store_dword v249, v100, s[4:5] offset:192
        v_add_u32 v249, 37, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v77, s[4:5] offset:0
        global_store_dword v249, v85, s[4:5] offset:64
        global_store_dword v249, v93, s[4:5] offset:128
        global_store_dword v249, v101, s[4:5] offset:192
        v_add_u32 v249, 38, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v78, s[4:5] offset:0
        global_store_dword v249, v86, s[4:5] offset:64
        global_store_dword v249, v94, s[4:5] offset:128
        global_store_dword v249, v102, s[4:5] offset:192
        v_add_u32 v249, 39, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v79, s[4:5] offset:0
        global_store_dword v249, v87, s[4:5] offset:64
        global_store_dword v249, v95, s[4:5] offset:128
        global_store_dword v249, v103, s[4:5] offset:192
        v_add_u32 v249, 48, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v104, s[4:5] offset:0
        global_store_dword v249, v112, s[4:5] offset:64
        global_store_dword v249, v120, s[4:5] offset:128
        global_store_dword v249, v128, s[4:5] offset:192
        v_add_u32 v249, 49, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v105, s[4:5] offset:0
        global_store_dword v249, v113, s[4:5] offset:64
        global_store_dword v249, v121, s[4:5] offset:128
        global_store_dword v249, v129, s[4:5] offset:192
        v_add_u32 v249, 50, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v106, s[4:5] offset:0
        global_store_dword v249, v114, s[4:5] offset:64
        global_store_dword v249, v122, s[4:5] offset:128
        global_store_dword v249, v130, s[4:5] offset:192
        v_add_u32 v249, 51, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v107, s[4:5] offset:0
        global_store_dword v249, v115, s[4:5] offset:64
        global_store_dword v249, v123, s[4:5] offset:128
        global_store_dword v249, v131, s[4:5] offset:192
        v_add_u32 v249, 52, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v108, s[4:5] offset:0
        global_store_dword v249, v116, s[4:5] offset:64
        global_store_dword v249, v124, s[4:5] offset:128
        global_store_dword v249, v132, s[4:5] offset:192
        v_add_u32 v249, 53, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v109, s[4:5] offset:0
        global_store_dword v249, v117, s[4:5] offset:64
        global_store_dword v249, v125, s[4:5] offset:128
        global_store_dword v249, v133, s[4:5] offset:192
        v_add_u32 v249, 54, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v110, s[4:5] offset:0
        global_store_dword v249, v118, s[4:5] offset:64
        global_store_dword v249, v126, s[4:5] offset:128
        global_store_dword v249, v134, s[4:5] offset:192
        v_add_u32 v249, 55, v5
        v_mul_lo_u32 v249, s11, v249
        v_add_u32 v249, v7, v249
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v111, s[4:5] offset:0
        global_store_dword v249, v119, s[4:5] offset:64
        global_store_dword v249, v127, s[4:5] offset:128
        global_store_dword v249, v135, s[4:5] offset:192
        s_cmp_eq_u64 s[68:69], 0
        s_cbranch_scc1 .Lnomirror
        s_mov_b32 s71, exec_lo
        s_bitcmp1_b32 s70, 31
        s_cselect_b32 s72, 1, 0
        s_bitset0_b32 s70, 31
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 0, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_0
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v8, s[68:69] offset:0
        global_store_dword v249, v16, s[68:69] offset:64
        global_store_dword v249, v24, s[68:69] offset:128
        global_store_dword v249, v32, s[68:69] offset:192
        s_branch .Lmirrored_0_0
.Lmirror_bf16_0_0:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v8, 16, 1
        v_add3_u32 v230, v8, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v8, v8
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v16, 16, 1
        v_add3_u32 v230, v16, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v16, v16
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v24, 16, 1
        v_add3_u32 v230, v24, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v24, v24
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v32, 16, 1
        v_add3_u32 v230, v32, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 1, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_1
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v9, s[68:69] offset:0
        global_store_dword v249, v17, s[68:69] offset:64
        global_store_dword v249, v25, s[68:69] offset:128
        global_store_dword v249, v33, s[68:69] offset:192
        s_branch .Lmirrored_0_1
.Lmirror_bf16_0_1:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v9, 16, 1
        v_add3_u32 v230, v9, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v9, v9
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v17, 16, 1
        v_add3_u32 v230, v17, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v17, v17
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v25, 16, 1
        v_add3_u32 v230, v25, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v25, v25
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v33, 16, 1
        v_add3_u32 v230, v33, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 2, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_2
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v10, s[68:69] offset:0
        global_store_dword v249, v18, s[68:69] offset:64
        global_store_dword v249, v26, s[68:69] offset:128
        global_store_dword v249, v34, s[68:69] offset:192
        s_branch .Lmirrored_0_2
.Lmirror_bf16_0_2:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v10, 16, 1
        v_add3_u32 v230, v10, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v10, v10
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v18, 16, 1
        v_add3_u32 v230, v18, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v18, v18
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v26, 16, 1
        v_add3_u32 v230, v26, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v26, v26
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v34, 16, 1
        v_add3_u32 v230, v34, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 3, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_3
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v11, s[68:69] offset:0
        global_store_dword v249, v19, s[68:69] offset:64
        global_store_dword v249, v27, s[68:69] offset:128
        global_store_dword v249, v35, s[68:69] offset:192
        s_branch .Lmirrored_0_3
.Lmirror_bf16_0_3:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v11, 16, 1
        v_add3_u32 v230, v11, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v11, v11
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v19, 16, 1
        v_add3_u32 v230, v19, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v19, v19
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v27, 16, 1
        v_add3_u32 v230, v27, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v27, v27
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v35, 16, 1
        v_add3_u32 v230, v35, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 4, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_4
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v12, s[68:69] offset:0
        global_store_dword v249, v20, s[68:69] offset:64
        global_store_dword v249, v28, s[68:69] offset:128
        global_store_dword v249, v36, s[68:69] offset:192
        s_branch .Lmirrored_0_4
.Lmirror_bf16_0_4:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v12, 16, 1
        v_add3_u32 v230, v12, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v12, v12
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v20, 16, 1
        v_add3_u32 v230, v20, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v20, v20
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v28, 16, 1
        v_add3_u32 v230, v28, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v28, v28
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v36, 16, 1
        v_add3_u32 v230, v36, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 5, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_5
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v13, s[68:69] offset:0
        global_store_dword v249, v21, s[68:69] offset:64
        global_store_dword v249, v29, s[68:69] offset:128
        global_store_dword v249, v37, s[68:69] offset:192
        s_branch .Lmirrored_0_5
.Lmirror_bf16_0_5:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v13, 16, 1
        v_add3_u32 v230, v13, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v13, v13
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v21, 16, 1
        v_add3_u32 v230, v21, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v21, v21
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v29, 16, 1
        v_add3_u32 v230, v29, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v29, v29
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v37, 16, 1
        v_add3_u32 v230, v37, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 6, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_6
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v14, s[68:69] offset:0
        global_store_dword v249, v22, s[68:69] offset:64
        global_store_dword v249, v30, s[68:69] offset:128
        global_store_dword v249, v38, s[68:69] offset:192
        s_branch .Lmirrored_0_6
.Lmirror_bf16_0_6:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v14, 16, 1
        v_add3_u32 v230, v14, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v14, v14
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v22, 16, 1
        v_add3_u32 v230, v22, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v22, v22
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v30, 16, 1
        v_add3_u32 v230, v30, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v30, v30
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v38, 16, 1
        v_add3_u32 v230, v38, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 7, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_0_7
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v15, s[68:69] offset:0
        global_store_dword v249, v23, s[68:69] offset:64
        global_store_dword v249, v31, s[68:69] offset:128
        global_store_dword v249, v39, s[68:69] offset:192
        s_branch .Lmirrored_0_7
.Lmirror_bf16_0_7:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v15, 16, 1
        v_add3_u32 v230, v15, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v15, v15
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v23, 16, 1
        v_add3_u32 v230, v23, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v23, v23
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v31, 16, 1
        v_add3_u32 v230, v31, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v31, v31
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v39, 16, 1
        v_add3_u32 v230, v39, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_0_7:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 16, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_0
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v40, s[68:69] offset:0
        global_store_dword v249, v48, s[68:69] offset:64
        global_store_dword v249, v56, s[68:69] offset:128
        global_store_dword v249, v64, s[68:69] offset:192
        s_branch .Lmirrored_1_0
.Lmirror_bf16_1_0:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v40, 16, 1
        v_add3_u32 v230, v40, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v48, 16, 1
        v_add3_u32 v230, v48, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v48, v48
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v56, 16, 1
        v_add3_u32 v230, v56, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v56, v56
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v64, 16, 1
        v_add3_u32 v230, v64, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v64, v64
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 17, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_1
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v41, s[68:69] offset:0
        global_store_dword v249, v49, s[68:69] offset:64
        global_store_dword v249, v57, s[68:69] offset:128
        global_store_dword v249, v65, s[68:69] offset:192
        s_branch .Lmirrored_1_1
.Lmirror_bf16_1_1:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v41, 16, 1
        v_add3_u32 v230, v41, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v49, 16, 1
        v_add3_u32 v230, v49, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v49, v49
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v57, 16, 1
        v_add3_u32 v230, v57, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v57, v57
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v65, 16, 1
        v_add3_u32 v230, v65, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v65, v65
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 18, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_2
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v42, s[68:69] offset:0
        global_store_dword v249, v50, s[68:69] offset:64
        global_store_dword v249, v58, s[68:69] offset:128
        global_store_dword v249, v66, s[68:69] offset:192
        s_branch .Lmirrored_1_2
.Lmirror_bf16_1_2:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v42, 16, 1
        v_add3_u32 v230, v42, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v50, 16, 1
        v_add3_u32 v230, v50, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v50, v50
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v58, 16, 1
        v_add3_u32 v230, v58, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v58, v58
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v66, 16, 1
        v_add3_u32 v230, v66, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v66, v66
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 19, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_3
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v43, s[68:69] offset:0
        global_store_dword v249, v51, s[68:69] offset:64
        global_store_dword v249, v59, s[68:69] offset:128
        global_store_dword v249, v67, s[68:69] offset:192
        s_branch .Lmirrored_1_3
.Lmirror_bf16_1_3:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v43, 16, 1
        v_add3_u32 v230, v43, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v51, 16, 1
        v_add3_u32 v230, v51, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v51, v51
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v59, 16, 1
        v_add3_u32 v230, v59, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v59, v59
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v67, 16, 1
        v_add3_u32 v230, v67, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v67, v67
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 20, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_4
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v44, s[68:69] offset:0
        global_store_dword v249, v52, s[68:69] offset:64
        global_store_dword v249, v60, s[68:69] offset:128
        global_store_dword v249, v68, s[68:69] offset:192
        s_branch .Lmirrored_1_4
.Lmirror_bf16_1_4:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v44, 16, 1
        v_add3_u32 v230, v44, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v52, 16, 1
        v_add3_u32 v230, v52, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v52, v52
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v60, 16, 1
        v_add3_u32 v230, v60, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v60, v60
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v68, 16, 1
        v_add3_u32 v230, v68, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v68, v68
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 21, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_5
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v45, s[68:69] offset:0
        global_store_dword v249, v53, s[68:69] offset:64
        global_store_dword v249, v61, s[68:69] offset:128
        global_store_dword v249, v69, s[68:69] offset:192
        s_branch .Lmirrored_1_5
.Lmirror_bf16_1_5:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v45, 16, 1
        v_add3_u32 v230, v45, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v53, 16, 1
        v_add3_u32 v230, v53, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v53, v53
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v61, 16, 1
        v_add3_u32 v230, v61, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v61, v61
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v69, 16, 1
        v_add3_u32 v230, v69, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v69, v69
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 22, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_6
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v46, s[68:69] offset:0
        global_store_dword v249, v54, s[68:69] offset:64
        global_store_dword v249, v62, s[68:69] offset:128
        global_store_dword v249, v70, s[68:69] offset:192
        s_branch .Lmirrored_1_6
.Lmirror_bf16_1_6:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v46, 16, 1
        v_add3_u32 v230, v46, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v54, 16, 1
        v_add3_u32 v230, v54, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v54, v54
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v62, 16, 1
        v_add3_u32 v230, v62, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v62, v62
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v70, 16, 1
        v_add3_u32 v230, v70, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v70, v70
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 23, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_1_7
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v47, s[68:69] offset:0
        global_store_dword v249, v55, s[68:69] offset:64
        global_store_dword v249, v63, s[68:69] offset:128
        global_store_dword v249, v71, s[68:69] offset:192
        s_branch .Lmirrored_1_7
.Lmirror_bf16_1_7:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v47, 16, 1
        v_add3_u32 v230, v47, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v55, 16, 1
        v_add3_u32 v230, v55, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v55, v55
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v63, 16, 1
        v_add3_u32 v230, v63, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v63, v63
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v71, 16, 1
        v_add3_u32 v230, v71, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v71, v71
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_1_7:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 32, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_0
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v72, s[68:69] offset:0
        global_store_dword v249, v80, s[68:69] offset:64
        global_store_dword v249, v88, s[68:69] offset:128
        global_store_dword v249, v96, s[68:69] offset:192
        s_branch .Lmirrored_2_0
.Lmirror_bf16_2_0:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v72, 16, 1
        v_add3_u32 v230, v72, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v72, v72
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v80, 16, 1
        v_add3_u32 v230, v80, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v80, v80
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v88, 16, 1
        v_add3_u32 v230, v88, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v88, v88
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v96, 16, 1
        v_add3_u32 v230, v96, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v96, v96
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 33, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_1
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v73, s[68:69] offset:0
        global_store_dword v249, v81, s[68:69] offset:64
        global_store_dword v249, v89, s[68:69] offset:128
        global_store_dword v249, v97, s[68:69] offset:192
        s_branch .Lmirrored_2_1
.Lmirror_bf16_2_1:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v73, 16, 1
        v_add3_u32 v230, v73, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v73, v73
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v81, 16, 1
        v_add3_u32 v230, v81, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v81, v81
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v89, 16, 1
        v_add3_u32 v230, v89, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v89, v89
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v97, 16, 1
        v_add3_u32 v230, v97, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v97, v97
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 34, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_2
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v74, s[68:69] offset:0
        global_store_dword v249, v82, s[68:69] offset:64
        global_store_dword v249, v90, s[68:69] offset:128
        global_store_dword v249, v98, s[68:69] offset:192
        s_branch .Lmirrored_2_2
.Lmirror_bf16_2_2:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v74, 16, 1
        v_add3_u32 v230, v74, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v74, v74
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v82, 16, 1
        v_add3_u32 v230, v82, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v82, v82
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v90, 16, 1
        v_add3_u32 v230, v90, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v90, v90
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v98, 16, 1
        v_add3_u32 v230, v98, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v98, v98
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 35, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_3
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v75, s[68:69] offset:0
        global_store_dword v249, v83, s[68:69] offset:64
        global_store_dword v249, v91, s[68:69] offset:128
        global_store_dword v249, v99, s[68:69] offset:192
        s_branch .Lmirrored_2_3
.Lmirror_bf16_2_3:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v75, 16, 1
        v_add3_u32 v230, v75, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v75, v75
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v83, 16, 1
        v_add3_u32 v230, v83, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v83, v83
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v91, 16, 1
        v_add3_u32 v230, v91, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v91, v91
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v99, 16, 1
        v_add3_u32 v230, v99, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v99, v99
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 36, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_4
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v76, s[68:69] offset:0
        global_store_dword v249, v84, s[68:69] offset:64
        global_store_dword v249, v92, s[68:69] offset:128
        global_store_dword v249, v100, s[68:69] offset:192
        s_branch .Lmirrored_2_4
.Lmirror_bf16_2_4:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v76, 16, 1
        v_add3_u32 v230, v76, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v76, v76
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v84, 16, 1
        v_add3_u32 v230, v84, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v84, v84
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v92, 16, 1
        v_add3_u32 v230, v92, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v92, v92
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v100, 16, 1
        v_add3_u32 v230, v100, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v100, v100
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 37, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_5
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v77, s[68:69] offset:0
        global_store_dword v249, v85, s[68:69] offset:64
        global_store_dword v249, v93, s[68:69] offset:128
        global_store_dword v249, v101, s[68:69] offset:192
        s_branch .Lmirrored_2_5
.Lmirror_bf16_2_5:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v77, 16, 1
        v_add3_u32 v230, v77, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v77, v77
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v85, 16, 1
        v_add3_u32 v230, v85, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v85, v85
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v93, 16, 1
        v_add3_u32 v230, v93, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v93, v93
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v101, 16, 1
        v_add3_u32 v230, v101, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v101, v101
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 38, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_6
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v78, s[68:69] offset:0
        global_store_dword v249, v86, s[68:69] offset:64
        global_store_dword v249, v94, s[68:69] offset:128
        global_store_dword v249, v102, s[68:69] offset:192
        s_branch .Lmirrored_2_6
.Lmirror_bf16_2_6:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v78, 16, 1
        v_add3_u32 v230, v78, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v78, v78
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v86, 16, 1
        v_add3_u32 v230, v86, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v86, v86
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v94, 16, 1
        v_add3_u32 v230, v94, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v94, v94
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v102, 16, 1
        v_add3_u32 v230, v102, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v102, v102
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 39, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_2_7
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v79, s[68:69] offset:0
        global_store_dword v249, v87, s[68:69] offset:64
        global_store_dword v249, v95, s[68:69] offset:128
        global_store_dword v249, v103, s[68:69] offset:192
        s_branch .Lmirrored_2_7
.Lmirror_bf16_2_7:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v79, 16, 1
        v_add3_u32 v230, v79, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v79, v79
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v87, 16, 1
        v_add3_u32 v230, v87, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v87, v87
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v95, 16, 1
        v_add3_u32 v230, v95, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v95, v95
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v103, 16, 1
        v_add3_u32 v230, v103, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v103, v103
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_2_7:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 48, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_0
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v104, s[68:69] offset:0
        global_store_dword v249, v112, s[68:69] offset:64
        global_store_dword v249, v120, s[68:69] offset:128
        global_store_dword v249, v128, s[68:69] offset:192
        s_branch .Lmirrored_3_0
.Lmirror_bf16_3_0:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v104, 16, 1
        v_add3_u32 v230, v104, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v104, v104
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v112, 16, 1
        v_add3_u32 v230, v112, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v112, v112
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v120, 16, 1
        v_add3_u32 v230, v120, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v120, v120
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v128, 16, 1
        v_add3_u32 v230, v128, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v128, v128
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_0:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 49, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_1
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v105, s[68:69] offset:0
        global_store_dword v249, v113, s[68:69] offset:64
        global_store_dword v249, v121, s[68:69] offset:128
        global_store_dword v249, v129, s[68:69] offset:192
        s_branch .Lmirrored_3_1
.Lmirror_bf16_3_1:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v105, 16, 1
        v_add3_u32 v230, v105, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v105, v105
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v113, 16, 1
        v_add3_u32 v230, v113, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v113, v113
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v121, 16, 1
        v_add3_u32 v230, v121, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v121, v121
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v129, 16, 1
        v_add3_u32 v230, v129, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v129, v129
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_1:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 50, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_2
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v106, s[68:69] offset:0
        global_store_dword v249, v114, s[68:69] offset:64
        global_store_dword v249, v122, s[68:69] offset:128
        global_store_dword v249, v130, s[68:69] offset:192
        s_branch .Lmirrored_3_2
.Lmirror_bf16_3_2:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v106, 16, 1
        v_add3_u32 v230, v106, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v106, v106
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v114, 16, 1
        v_add3_u32 v230, v114, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v114, v114
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v122, 16, 1
        v_add3_u32 v230, v122, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v122, v122
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v130, 16, 1
        v_add3_u32 v230, v130, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v130, v130
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_2:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 51, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_3
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v107, s[68:69] offset:0
        global_store_dword v249, v115, s[68:69] offset:64
        global_store_dword v249, v123, s[68:69] offset:128
        global_store_dword v249, v131, s[68:69] offset:192
        s_branch .Lmirrored_3_3
.Lmirror_bf16_3_3:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v107, 16, 1
        v_add3_u32 v230, v107, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v107, v107
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v115, 16, 1
        v_add3_u32 v230, v115, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v115, v115
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v123, 16, 1
        v_add3_u32 v230, v123, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v123, v123
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v131, 16, 1
        v_add3_u32 v230, v131, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v131, v131
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_3:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 52, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_4
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v108, s[68:69] offset:0
        global_store_dword v249, v116, s[68:69] offset:64
        global_store_dword v249, v124, s[68:69] offset:128
        global_store_dword v249, v132, s[68:69] offset:192
        s_branch .Lmirrored_3_4
.Lmirror_bf16_3_4:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v108, 16, 1
        v_add3_u32 v230, v108, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v108, v108
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v116, 16, 1
        v_add3_u32 v230, v116, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v116, v116
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v124, 16, 1
        v_add3_u32 v230, v124, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v124, v124
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v132, 16, 1
        v_add3_u32 v230, v132, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v132, v132
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_4:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 53, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_5
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v109, s[68:69] offset:0
        global_store_dword v249, v117, s[68:69] offset:64
        global_store_dword v249, v125, s[68:69] offset:128
        global_store_dword v249, v133, s[68:69] offset:192
        s_branch .Lmirrored_3_5
.Lmirror_bf16_3_5:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v109, 16, 1
        v_add3_u32 v230, v109, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v109, v109
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v117, 16, 1
        v_add3_u32 v230, v117, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v117, v117
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v125, 16, 1
        v_add3_u32 v230, v125, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v125, v125
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v133, 16, 1
        v_add3_u32 v230, v133, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v133, v133
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_5:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 54, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_6
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v110, s[68:69] offset:0
        global_store_dword v249, v118, s[68:69] offset:64
        global_store_dword v249, v126, s[68:69] offset:128
        global_store_dword v249, v134, s[68:69] offset:192
        s_branch .Lmirrored_3_6
.Lmirror_bf16_3_6:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v110, 16, 1
        v_add3_u32 v230, v110, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v110, v110
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v118, 16, 1
        v_add3_u32 v230, v118, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v118, v118
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v126, 16, 1
        v_add3_u32 v230, v126, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v126, v126
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v134, 16, 1
        v_add3_u32 v230, v134, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v134, v134
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_6:
        s_mov_b32 exec_lo, s71
        v_add_u32 v250, 55, v5
        v_cmp_gt_u32 vcc_lo, s70, v250
        s_and_b32 exec_lo, s71, vcc_lo
        v_mul_lo_u32 v249, s11, v250
        v_add_u32 v249, v7, v249
        s_cmp_eq_u32 s72, 0
        s_cbranch_scc0 .Lmirror_bf16_3_7
        v_lshlrev_b32 v249, 2, v249
        global_store_dword v249, v111, s[68:69] offset:0
        global_store_dword v249, v119, s[68:69] offset:64
        global_store_dword v249, v127, s[68:69] offset:128
        global_store_dword v249, v135, s[68:69] offset:192
        s_branch .Lmirrored_3_7
.Lmirror_bf16_3_7:
        v_lshlrev_b32 v249, 1, v249
        v_bfe_u32 v230, v111, 16, 1
        v_add3_u32 v230, v111, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v111, v111
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:0
        v_bfe_u32 v230, v119, 16, 1
        v_add3_u32 v230, v119, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v119, v119
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:32
        v_bfe_u32 v230, v127, 16, 1
        v_add3_u32 v230, v127, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v127, v127
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:64
        v_bfe_u32 v230, v135, 16, 1
        v_add3_u32 v230, v135, v230, 0x7fff
        v_cmp_u_f32 vcc_lo, v135, v135
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v230, v230, 0x7fc00000, vcc_lo
        global_store_d16_hi_b16 v249, v230, s[68:69] offset:96
.Lmirrored_3_7:
        s_mov_b32 exec_lo, s71
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
