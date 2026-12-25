// =============================================================================
// File: attention_flash_wide_q8_kv1_gfx1201_v1.s
// Description: Project-owned gfx1201 causal grouped-query prompt attention over one rank's key head of Qwen4-35B-A3B's full-attention layers on a tensor group (ADR-0049 amendment of 2026-12-11): eight heads of two hundred and fifty-six elements over one key head, a cache row of two hundred and fifty-six whose key blocks end in two rows of block keys, on half-precision matrix instructions. The sixteen-head program's body emitted at this geometry, so every head answers what it answers on one card: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_wide_q8_kv1_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_load_dword s16, s[0:1], 0x38
        s_load_dwordx2 s[40:41], s[0:1], 0x20
        // the chunk's mask, a row a token, and a row's words (a null mask selects every block)
        s_load_dwordx2 s[56:57], s[0:1], 0x40
        s_load_dword s58, s[0:1], 0x48
        // nonzero: every tile walked, none skipped (the card test's comparison)
        s_load_dword s62, s[0:1], 0x4c
        // the chunk's real rows (the count word's high half; zero: every row is real)
        s_load_dword s63, s[0:1], 0x3c
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        // The head count is not a power of two here, so the tile of queries and the head come
        // out of a division rather than a shift and a mask.
        s_mov_b32 s19, ttmp9
        // a workgroup is a key head's query heads over one tile: wave w the head
        // key head * group + w
        v_lshrrev_b32 v5, 5, v0
        v_readfirstlane_b32 s48, v5
        v_mov_b32 v4, s19
        v_cvt_f32_u32 v5, 1
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 1, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 1
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s30, v5
        v_readfirstlane_b32 s31, v6
        s_mul_i32 s20, s31, 8
        s_add_u32 s20, s20, s48
        s_lshl_b32 s21, s30, 4
        s_mul_i32 s22, s31, 256
        s_add_u32 s22, s18, s22
        s_mul_i32 s23, s20, 256
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v245, 3, v3
        v_add_u32 v246, s21, v2
        v_add_u32 v246, s14, v246
        v_mov_b32 v247, 0xf149f2ca
        // the identity lane pattern, so the exchange swaps the two halves of the wave
        // rather than broadcasting one lane of them
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // A tile can run past the last token of the chunk. Its rows are held to the last token
        // there is, so nothing they read leaves the buffer, and their answers are not stored.
        s_sub_u32 s17, s16, 1
        v_add_u32 v248, s21, v2
        v_min_u32 v249, s17, v248
        // v4 this lane's row of the mask (its token's, held to the last), v5 the walked tile's word of it:
        // every block selected under a null mask
        s_cmp_eq_u32 s63, 0
        s_cselect_b32 s63, s16, s63
        s_min_u32 s63, s63, s16
        s_sub_u32 s63, s63, 1
        v_min_u32 v5, s63, v249
        v_mul_lo_u32 v4, s58, v5
        v_lshlrev_b32 v4, 2, v4
        v_mov_b32 v5, -1
        // query operand: loaded as single precision, converted once
        v_mul_u32_u24 v244, 2048, v249
        v_add_u32 v244, s23, v244
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v244, v248, v244
        v_lshlrev_b32 v244, 2, v244
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:0
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:16
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:64
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:80
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v8, v208, v209
        v_pack_b32_f16 v9, v210, v211
        v_pack_b32_f16 v10, v212, v213
        v_pack_b32_f16 v11, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v12, v216, v217
        v_pack_b32_f16 v13, v218, v219
        v_pack_b32_f16 v14, v220, v221
        v_pack_b32_f16 v15, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:128
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:144
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:192
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:208
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v16, v208, v209
        v_pack_b32_f16 v17, v210, v211
        v_pack_b32_f16 v18, v212, v213
        v_pack_b32_f16 v19, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v20, v216, v217
        v_pack_b32_f16 v21, v218, v219
        v_pack_b32_f16 v22, v220, v221
        v_pack_b32_f16 v23, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:256
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:272
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:320
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:336
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v24, v208, v209
        v_pack_b32_f16 v25, v210, v211
        v_pack_b32_f16 v26, v212, v213
        v_pack_b32_f16 v27, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v28, v216, v217
        v_pack_b32_f16 v29, v218, v219
        v_pack_b32_f16 v30, v220, v221
        v_pack_b32_f16 v31, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:384
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:400
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:448
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:464
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v32, v208, v209
        v_pack_b32_f16 v33, v210, v211
        v_pack_b32_f16 v34, v212, v213
        v_pack_b32_f16 v35, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v36, v216, v217
        v_pack_b32_f16 v37, v218, v219
        v_pack_b32_f16 v38, v220, v221
        v_pack_b32_f16 v39, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:512
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:528
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:576
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:592
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v40, v208, v209
        v_pack_b32_f16 v41, v210, v211
        v_pack_b32_f16 v42, v212, v213
        v_pack_b32_f16 v43, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v44, v216, v217
        v_pack_b32_f16 v45, v218, v219
        v_pack_b32_f16 v46, v220, v221
        v_pack_b32_f16 v47, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:640
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:656
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:704
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:720
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v48, v208, v209
        v_pack_b32_f16 v49, v210, v211
        v_pack_b32_f16 v50, v212, v213
        v_pack_b32_f16 v51, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v52, v216, v217
        v_pack_b32_f16 v53, v218, v219
        v_pack_b32_f16 v54, v220, v221
        v_pack_b32_f16 v55, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:768
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:784
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:832
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:848
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v56, v208, v209
        v_pack_b32_f16 v57, v210, v211
        v_pack_b32_f16 v58, v212, v213
        v_pack_b32_f16 v59, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v60, v216, v217
        v_pack_b32_f16 v61, v218, v219
        v_pack_b32_f16 v62, v220, v221
        v_pack_b32_f16 v63, v222, v223
        global_load_dwordx4 v[208:211], v244, s[6:7] offset:896
        global_load_dwordx4 v[212:215], v244, s[6:7] offset:912
        global_load_dwordx4 v[216:219], v244, s[6:7] offset:960
        global_load_dwordx4 v[220:223], v244, s[6:7] offset:976
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v64, v208, v209
        v_pack_b32_f16 v65, v210, v211
        v_pack_b32_f16 v66, v212, v213
        v_pack_b32_f16 v67, v214, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v68, v216, v217
        v_pack_b32_f16 v69, v218, v219
        v_pack_b32_f16 v70, v220, v221
        v_pack_b32_f16 v71, v222, v223
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        v_mul_u32_u24 v254, 256, v2
        v_add_u32 v254, s22, v254
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v254, v248, v254
        v_lshlrev_b32 v254, 1, v254
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and dimension 8*((D/8) mod 2)
        v_lshrrev_b32 v248, 4, v1
        v_lshlrev_b32 v248, 3, v248
        v_and_b32 v249, 7, v1
        v_add_u32 v248, v249, v248
        v_mul_u32_u24 v255, 256, v248
        v_add_u32 v255, s22, v255
        v_lshrrev_b32 v248, 3, v1
        v_and_b32 v248, 1, v248
        v_lshlrev_b32 v248, 3, v248
        v_add_u32 v255, v248, v255
        v_lshlrev_b32 v255, 1, v255
        v_mov_b32 v240, v247
        v_mov_b32 v241, 0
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
        v_mov_b32 v184, 0
        v_mov_b32 v185, 0
        v_mov_b32 v186, 0
        v_mov_b32 v187, 0
        v_mov_b32 v188, 0
        v_mov_b32 v189, 0
        v_mov_b32 v190, 0
        v_mov_b32 v191, 0
        v_mov_b32 v192, 0
        v_mov_b32 v193, 0
        v_mov_b32 v194, 0
        v_mov_b32 v195, 0
        v_mov_b32 v196, 0
        v_mov_b32 v197, 0
        v_mov_b32 v198, 0
        v_mov_b32 v199, 0
        // key tiles this wave must walk: every position up to the last query of its tile
        // Counted from the tile's **last** query, not its first: a chunk that does not start on
        // a tile boundary would otherwise stop one tile short of what its last row can see.
        s_add_u32 s24, s14, s21
        s_add_u32 s25, s24, 15
        s_lshr_b32 s25, s25, 4
        s_add_u32 s25, s25, 1
        s_mov_b32 s26, 0
        s_mov_b32 s27, 0
        // this lane's sixteen bytes of every staged operand, and the buffer a tile takes
        v_lshlrev_b32 v244, 4, v1
        s_mov_b32 s50, 0
        // this wave's share of a tile: key and value operands w, w + group, w + 2 group, ... clamped to the last
        s_add_u32 s52, s48, 8
        // **The mask a word of tiles ahead**: v5 holds the word of the tile being walked (s59 its index, none
        // yet), v7 the next word in flight (s61 a row's last word, which the next is held to)
        s_mov_b32 s59, -1
        s_sub_u32 s61, s58, 1
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lmask_first
        global_load_dword v7, v4, s[56:57]
.Lmask_first:
.Lkeytile:
        // the tile's four blocks in every row of the wave: a tile no row sees is skipped whole
        s_cmp_eq_u64 s[56:57], 0
        s_cbranch_scc1 .Lmask_ready
        s_lshr_b32 s44, s26, 7
        s_wait_alu 0xfffe
        s_cmp_eq_u32 s44, s59
        s_cbranch_scc1 .Lmask_held
        // a new word: the one in flight lands, and the next is asked for
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_mov_b32 v5, v7
        // a word past the row's last selects nothing
        s_cmp_le_u32 s44, s61
        s_cbranch_scc1 .Lword_within
        v_mov_b32 v5, 0
.Lword_within:
        s_mov_b32 s59, s44
        s_add_u32 s60, s44, 1
        s_wait_alu 0xfffe
        s_min_u32 s60, s60, s61
        s_wait_alu 0xfffe
        s_lshl_b32 s60, s60, 2
        s_wait_alu 0xfffe
        v_add_u32 v6, s60, v4
        global_load_dword v7, v6, s[56:57]
.Lmask_held:
        s_lshr_b32 s60, s26, 2
        s_wait_alu 0xfffe
        v_lshrrev_b32 v6, s60, v5
        v_and_b32 v6, 15, v6
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_or_b32 s60, vcc_lo, s62
        s_cbranch_scc0 .Lskipped
.Lmask_ready:
        // **Where this tile is, from the block table.** A tile is sixteen positions and a block
        // is sixteen positions, and the walk starts at zero, so a tile is exactly one block and
        // one entry places it; the lane's own part is added to it and nothing is
        // advanced from tile to tile.
        s_lshr_b32 s42, s26, 4
        s_wait_alu 0xfffe
        s_lshl_b32 s42, s42, 2
        s_load_dword s43, s[40:41], s42
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        // the key block is its sixteen rows and its block keys' rows; the value block its sixteen
        s_mul_i32 s45, s43, 9216
        s_lshl_b32 s43, s43, 13
        s_wait_alu 0xfffe
        v_add_u32 v242, s45, v254
        v_add_u32 v243, s43, v255
        // **The tile, staged once for the group**: this wave's three key and three value
        // operands from memory, each into its slot of the tile's buffer, which every wave
        // then reads as it read the memory
        s_lshl_b32 s54, s48, 5
        s_wait_alu 0xfffe
        v_add_u32 v248, s54, v242
        global_load_dwordx4 v[208:211], v248, s[8:9]
        v_add_u32 v248, s54, v243
        global_load_tr_b128 v[216:219], v248, s[10:11]
        s_lshl_b32 s54, s52, 5
        s_wait_alu 0xfffe
        v_add_u32 v248, s54, v242
        global_load_dwordx4 v[212:215], v248, s[8:9]
        v_add_u32 v248, s54, v243
        global_load_tr_b128 v[220:223], v248, s[10:11]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_lshl_b32 s54, s48, 9
        s_wait_alu 0xfffe
        s_add_u32 s54, s54, s50
        s_wait_alu 0xfffe
        v_add_u32 v248, s54, v244
        ds_store_b128 v248, v[208:211]
        ds_store_b128 v248, v[216:219] offset:8192
        s_lshl_b32 s54, s52, 9
        s_wait_alu 0xfffe
        s_add_u32 s54, s54, s50
        s_wait_alu 0xfffe
        v_add_u32 v248, s54, v244
        ds_store_b128 v248, v[212:215]
        ds_store_b128 v248, v[220:223] offset:8192
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // the tile's buffer, which the key and value reads below address
        v_add_u32 v242, s50, v244
        v_mov_b32 v200, 0
        v_mov_b32 v201, 0
        v_mov_b32 v202, 0
        v_mov_b32 v203, 0
        v_mov_b32 v204, 0
        v_mov_b32 v205, 0
        v_mov_b32 v206, 0
        v_mov_b32 v207, 0
        ds_load_b128 v[208:211], v242 offset:0
        ds_load_b128 v[212:215], v242 offset:512
        ds_load_b128 v[216:219], v242 offset:1024
        ds_load_b128 v[220:223], v242 offset:1536
        ds_load_b128 v[224:227], v242 offset:2048
        ds_load_b128 v[228:231], v242 offset:2560
        ds_load_b128 v[232:235], v242 offset:3072
        ds_load_b128 v[236:239], v242 offset:3584
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[8:11], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[12:15], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[16:19], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[20:23], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[224:227], v[24:27], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[228:231], v[28:31], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[232:235], v[32:35], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[236:239], v[36:39], v[200:207]
        ds_load_b128 v[208:211], v242 offset:4096
        ds_load_b128 v[212:215], v242 offset:4608
        ds_load_b128 v[216:219], v242 offset:5120
        ds_load_b128 v[220:223], v242 offset:5632
        ds_load_b128 v[224:227], v242 offset:6144
        ds_load_b128 v[228:231], v242 offset:6656
        ds_load_b128 v[232:235], v242 offset:7168
        ds_load_b128 v[236:239], v242 offset:7680
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[40:43], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[44:47], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[48:51], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[52:55], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[224:227], v[56:59], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[228:231], v[60:63], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[232:235], v[64:67], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[236:239], v[68:71], v[200:207]
        v_mul_f32 v200, 0x3d800000, v200
        v_mul_f32 v201, 0x3d800000, v201
        v_mul_f32 v202, 0x3d800000, v202
        v_mul_f32 v203, 0x3d800000, v203
        v_mul_f32 v204, 0x3d800000, v204
        v_mul_f32 v205, 0x3d800000, v205
        v_mul_f32 v206, 0x3d800000, v206
        v_mul_f32 v207, 0x3d800000, v207
        // causal bound without a branch: a key past this lane's query is pushed out of range
        v_add_u32 v248, s26, v245
        v_add_u32 v249, 0, v248
        v_cmp_le_u32_e64 s2, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s2, s2, vcc_lo
        v_add_u32 v249, 1, v248
        v_cmp_le_u32_e64 s3, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s3, s3, vcc_lo
        v_add_u32 v249, 2, v248
        v_cmp_le_u32_e64 s12, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s12, s12, vcc_lo
        v_add_u32 v249, 3, v248
        v_cmp_le_u32_e64 s13, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s13, s13, vcc_lo
        v_add_u32 v249, 4, v248
        v_cmp_le_u32_e64 s34, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s34, s34, vcc_lo
        v_add_u32 v249, 5, v248
        v_cmp_le_u32_e64 s35, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s35, s35, vcc_lo
        v_add_u32 v249, 6, v248
        v_cmp_le_u32_e64 s36, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s36, s36, vcc_lo
        v_add_u32 v249, 7, v248
        v_cmp_le_u32_e64 s37, v249, v246
        // and only where the row's mask selects the key's block of four
        v_lshrrev_b32 v6, 2, v249
        v_bfe_u32 v6, v5, v6, 1
        v_cmp_ne_u32_e32 vcc_lo, 0, v6
        s_and_b32 s37, s37, vcc_lo
        s_wait_alu 0xfffe
        v_cndmask_b32_e64 v200, v247, v200, s2
        v_cndmask_b32_e64 v201, v247, v201, s3
        v_cndmask_b32_e64 v202, v247, v202, s12
        v_cndmask_b32_e64 v203, v247, v203, s13
        v_cndmask_b32_e64 v204, v247, v204, s34
        v_cndmask_b32_e64 v205, v247, v205, s35
        v_cndmask_b32_e64 v206, v247, v206, s36
        v_cndmask_b32_e64 v207, v247, v207, s37
        // row maximum: eight registers of this lane, then the other half of the wave
        v_max3_f32 v248, v200, v201, v202
        v_max3_f32 v248, v248, v203, v204
        v_max3_f32 v248, v248, v205, v206
        v_max_f32 v248, v248, v207
        v_permlanex16_b32 v249, v248, s28, s29
        v_max_f32 v248, v248, v249
        v_max_f32 v250, v240, v248
        v_sub_f32 v251, v240, v250
        v_mul_f32 v251, 0x3fb8aa3b, v251
        v_exp_f32 v251, v251
        v_mov_b32 v240, v250
        // every exponential in one run: it pairs with vector arithmetic but not with a
        // matrix instruction
        v_sub_f32 v200, v200, v250
        v_sub_f32 v201, v201, v250
        v_sub_f32 v202, v202, v250
        v_sub_f32 v203, v203, v250
        v_sub_f32 v204, v204, v250
        v_sub_f32 v205, v205, v250
        v_sub_f32 v206, v206, v250
        v_sub_f32 v207, v207, v250
        v_mul_f32 v200, 0x3fb8aa3b, v200
        v_mul_f32 v201, 0x3fb8aa3b, v201
        v_mul_f32 v202, 0x3fb8aa3b, v202
        v_mul_f32 v203, 0x3fb8aa3b, v203
        v_mul_f32 v204, 0x3fb8aa3b, v204
        v_mul_f32 v205, 0x3fb8aa3b, v205
        v_mul_f32 v206, 0x3fb8aa3b, v206
        v_mul_f32 v207, 0x3fb8aa3b, v207
        v_exp_f32 v200, v200
        v_exp_f32 v201, v201
        v_exp_f32 v202, v202
        v_exp_f32 v203, v203
        v_exp_f32 v204, v204
        v_exp_f32 v205, v205
        v_exp_f32 v206, v206
        v_exp_f32 v207, v207
        v_add_f32 v252, v200, v201
        v_add_f32 v252, v252, v202
        v_add_f32 v252, v252, v203
        v_add_f32 v252, v252, v204
        v_add_f32 v252, v252, v205
        v_add_f32 v252, v252, v206
        v_add_f32 v252, v252, v207
        v_permlanex16_b32 v253, v252, s28, s29
        v_add_f32 v252, v252, v253
        v_mul_f32 v241, v241, v251
        v_add_f32 v241, v241, v252
        // the weights become the second product's operand where they already sit; the scratch
        // the key staged through is free by now and holds the conversion
        v_cvt_f16_f32 v208, v200
        v_cvt_f16_f32 v209, v201
        v_cvt_f16_f32 v210, v202
        v_cvt_f16_f32 v211, v203
        v_cvt_f16_f32 v212, v204
        v_cvt_f16_f32 v213, v205
        v_cvt_f16_f32 v214, v206
        v_cvt_f16_f32 v215, v207
        v_pack_b32_f16 v200, v208, v209
        v_pack_b32_f16 v201, v210, v211
        v_pack_b32_f16 v202, v212, v213
        v_pack_b32_f16 v203, v214, v215
        // **The rescale only when a row's maximum moved**: a factor of one leaves every
        // output as it is, so a tile no row of which rose skips the multiplications
        v_cmp_neq_f32_e32 vcc_lo, 1.0, v251
        s_cbranch_vccz .Lunscaled
        v_mul_f32 v72, v72, v251
        v_mul_f32 v73, v73, v251
        v_mul_f32 v74, v74, v251
        v_mul_f32 v75, v75, v251
        v_mul_f32 v76, v76, v251
        v_mul_f32 v77, v77, v251
        v_mul_f32 v78, v78, v251
        v_mul_f32 v79, v79, v251
        v_mul_f32 v80, v80, v251
        v_mul_f32 v81, v81, v251
        v_mul_f32 v82, v82, v251
        v_mul_f32 v83, v83, v251
        v_mul_f32 v84, v84, v251
        v_mul_f32 v85, v85, v251
        v_mul_f32 v86, v86, v251
        v_mul_f32 v87, v87, v251
        v_mul_f32 v88, v88, v251
        v_mul_f32 v89, v89, v251
        v_mul_f32 v90, v90, v251
        v_mul_f32 v91, v91, v251
        v_mul_f32 v92, v92, v251
        v_mul_f32 v93, v93, v251
        v_mul_f32 v94, v94, v251
        v_mul_f32 v95, v95, v251
        v_mul_f32 v96, v96, v251
        v_mul_f32 v97, v97, v251
        v_mul_f32 v98, v98, v251
        v_mul_f32 v99, v99, v251
        v_mul_f32 v100, v100, v251
        v_mul_f32 v101, v101, v251
        v_mul_f32 v102, v102, v251
        v_mul_f32 v103, v103, v251
        v_mul_f32 v104, v104, v251
        v_mul_f32 v105, v105, v251
        v_mul_f32 v106, v106, v251
        v_mul_f32 v107, v107, v251
        v_mul_f32 v108, v108, v251
        v_mul_f32 v109, v109, v251
        v_mul_f32 v110, v110, v251
        v_mul_f32 v111, v111, v251
        v_mul_f32 v112, v112, v251
        v_mul_f32 v113, v113, v251
        v_mul_f32 v114, v114, v251
        v_mul_f32 v115, v115, v251
        v_mul_f32 v116, v116, v251
        v_mul_f32 v117, v117, v251
        v_mul_f32 v118, v118, v251
        v_mul_f32 v119, v119, v251
        v_mul_f32 v120, v120, v251
        v_mul_f32 v121, v121, v251
        v_mul_f32 v122, v122, v251
        v_mul_f32 v123, v123, v251
        v_mul_f32 v124, v124, v251
        v_mul_f32 v125, v125, v251
        v_mul_f32 v126, v126, v251
        v_mul_f32 v127, v127, v251
        v_mul_f32 v128, v128, v251
        v_mul_f32 v129, v129, v251
        v_mul_f32 v130, v130, v251
        v_mul_f32 v131, v131, v251
        v_mul_f32 v132, v132, v251
        v_mul_f32 v133, v133, v251
        v_mul_f32 v134, v134, v251
        v_mul_f32 v135, v135, v251
        v_mul_f32 v136, v136, v251
        v_mul_f32 v137, v137, v251
        v_mul_f32 v138, v138, v251
        v_mul_f32 v139, v139, v251
        v_mul_f32 v140, v140, v251
        v_mul_f32 v141, v141, v251
        v_mul_f32 v142, v142, v251
        v_mul_f32 v143, v143, v251
        v_mul_f32 v144, v144, v251
        v_mul_f32 v145, v145, v251
        v_mul_f32 v146, v146, v251
        v_mul_f32 v147, v147, v251
        v_mul_f32 v148, v148, v251
        v_mul_f32 v149, v149, v251
        v_mul_f32 v150, v150, v251
        v_mul_f32 v151, v151, v251
        v_mul_f32 v152, v152, v251
        v_mul_f32 v153, v153, v251
        v_mul_f32 v154, v154, v251
        v_mul_f32 v155, v155, v251
        v_mul_f32 v156, v156, v251
        v_mul_f32 v157, v157, v251
        v_mul_f32 v158, v158, v251
        v_mul_f32 v159, v159, v251
        v_mul_f32 v160, v160, v251
        v_mul_f32 v161, v161, v251
        v_mul_f32 v162, v162, v251
        v_mul_f32 v163, v163, v251
        v_mul_f32 v164, v164, v251
        v_mul_f32 v165, v165, v251
        v_mul_f32 v166, v166, v251
        v_mul_f32 v167, v167, v251
        v_mul_f32 v168, v168, v251
        v_mul_f32 v169, v169, v251
        v_mul_f32 v170, v170, v251
        v_mul_f32 v171, v171, v251
        v_mul_f32 v172, v172, v251
        v_mul_f32 v173, v173, v251
        v_mul_f32 v174, v174, v251
        v_mul_f32 v175, v175, v251
        v_mul_f32 v176, v176, v251
        v_mul_f32 v177, v177, v251
        v_mul_f32 v178, v178, v251
        v_mul_f32 v179, v179, v251
        v_mul_f32 v180, v180, v251
        v_mul_f32 v181, v181, v251
        v_mul_f32 v182, v182, v251
        v_mul_f32 v183, v183, v251
        v_mul_f32 v184, v184, v251
        v_mul_f32 v185, v185, v251
        v_mul_f32 v186, v186, v251
        v_mul_f32 v187, v187, v251
        v_mul_f32 v188, v188, v251
        v_mul_f32 v189, v189, v251
        v_mul_f32 v190, v190, v251
        v_mul_f32 v191, v191, v251
        v_mul_f32 v192, v192, v251
        v_mul_f32 v193, v193, v251
        v_mul_f32 v194, v194, v251
        v_mul_f32 v195, v195, v251
        v_mul_f32 v196, v196, v251
        v_mul_f32 v197, v197, v251
        v_mul_f32 v198, v198, v251
        v_mul_f32 v199, v199, v251
.Lunscaled:
        ds_load_b128 v[208:211], v242 offset:8192
        ds_load_b128 v[212:215], v242 offset:8704
        ds_load_b128 v[216:219], v242 offset:9216
        ds_load_b128 v[220:223], v242 offset:9728
        ds_load_b128 v[224:227], v242 offset:10240
        ds_load_b128 v[228:231], v242 offset:10752
        ds_load_b128 v[232:235], v242 offset:11264
        ds_load_b128 v[236:239], v242 offset:11776
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[72:79], v[208:211], v[200:203], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[212:215], v[200:203], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[216:219], v[200:203], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[220:223], v[200:203], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[224:227], v[200:203], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[228:231], v[200:203], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[232:235], v[200:203], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[236:239], v[200:203], v[128:135]
        ds_load_b128 v[208:211], v242 offset:12288
        ds_load_b128 v[212:215], v242 offset:12800
        ds_load_b128 v[216:219], v242 offset:13312
        ds_load_b128 v[220:223], v242 offset:13824
        ds_load_b128 v[224:227], v242 offset:14336
        ds_load_b128 v[228:231], v242 offset:14848
        ds_load_b128 v[232:235], v242 offset:15360
        ds_load_b128 v[236:239], v242 offset:15872
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[136:143], v[208:211], v[200:203], v[136:143]
        v_wmma_f32_16x16x16_f16 v[144:151], v[212:215], v[200:203], v[144:151]
        v_wmma_f32_16x16x16_f16 v[152:159], v[216:219], v[200:203], v[152:159]
        v_wmma_f32_16x16x16_f16 v[160:167], v[220:223], v[200:203], v[160:167]
        v_wmma_f32_16x16x16_f16 v[168:175], v[224:227], v[200:203], v[168:175]
        v_wmma_f32_16x16x16_f16 v[176:183], v[228:231], v[200:203], v[176:183]
        v_wmma_f32_16x16x16_f16 v[184:191], v[232:235], v[200:203], v[184:191]
        v_wmma_f32_16x16x16_f16 v[192:199], v[236:239], v[200:203], v[192:199]
        s_xor_b32 s50, s50, 16384
.Lskipped:
        s_add_u32 s26, s26, 16
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
        // the output transposed back by the address rather than by a shuffle
        v_rcp_f32 v248, v241
        v_mul_f32 v72, v72, v248
        v_mul_f32 v73, v73, v248
        v_mul_f32 v74, v74, v248
        v_mul_f32 v75, v75, v248
        v_mul_f32 v76, v76, v248
        v_mul_f32 v77, v77, v248
        v_mul_f32 v78, v78, v248
        v_mul_f32 v79, v79, v248
        v_mul_f32 v80, v80, v248
        v_mul_f32 v81, v81, v248
        v_mul_f32 v82, v82, v248
        v_mul_f32 v83, v83, v248
        v_mul_f32 v84, v84, v248
        v_mul_f32 v85, v85, v248
        v_mul_f32 v86, v86, v248
        v_mul_f32 v87, v87, v248
        v_mul_f32 v88, v88, v248
        v_mul_f32 v89, v89, v248
        v_mul_f32 v90, v90, v248
        v_mul_f32 v91, v91, v248
        v_mul_f32 v92, v92, v248
        v_mul_f32 v93, v93, v248
        v_mul_f32 v94, v94, v248
        v_mul_f32 v95, v95, v248
        v_mul_f32 v96, v96, v248
        v_mul_f32 v97, v97, v248
        v_mul_f32 v98, v98, v248
        v_mul_f32 v99, v99, v248
        v_mul_f32 v100, v100, v248
        v_mul_f32 v101, v101, v248
        v_mul_f32 v102, v102, v248
        v_mul_f32 v103, v103, v248
        v_mul_f32 v104, v104, v248
        v_mul_f32 v105, v105, v248
        v_mul_f32 v106, v106, v248
        v_mul_f32 v107, v107, v248
        v_mul_f32 v108, v108, v248
        v_mul_f32 v109, v109, v248
        v_mul_f32 v110, v110, v248
        v_mul_f32 v111, v111, v248
        v_mul_f32 v112, v112, v248
        v_mul_f32 v113, v113, v248
        v_mul_f32 v114, v114, v248
        v_mul_f32 v115, v115, v248
        v_mul_f32 v116, v116, v248
        v_mul_f32 v117, v117, v248
        v_mul_f32 v118, v118, v248
        v_mul_f32 v119, v119, v248
        v_mul_f32 v120, v120, v248
        v_mul_f32 v121, v121, v248
        v_mul_f32 v122, v122, v248
        v_mul_f32 v123, v123, v248
        v_mul_f32 v124, v124, v248
        v_mul_f32 v125, v125, v248
        v_mul_f32 v126, v126, v248
        v_mul_f32 v127, v127, v248
        v_mul_f32 v128, v128, v248
        v_mul_f32 v129, v129, v248
        v_mul_f32 v130, v130, v248
        v_mul_f32 v131, v131, v248
        v_mul_f32 v132, v132, v248
        v_mul_f32 v133, v133, v248
        v_mul_f32 v134, v134, v248
        v_mul_f32 v135, v135, v248
        v_mul_f32 v136, v136, v248
        v_mul_f32 v137, v137, v248
        v_mul_f32 v138, v138, v248
        v_mul_f32 v139, v139, v248
        v_mul_f32 v140, v140, v248
        v_mul_f32 v141, v141, v248
        v_mul_f32 v142, v142, v248
        v_mul_f32 v143, v143, v248
        v_mul_f32 v144, v144, v248
        v_mul_f32 v145, v145, v248
        v_mul_f32 v146, v146, v248
        v_mul_f32 v147, v147, v248
        v_mul_f32 v148, v148, v248
        v_mul_f32 v149, v149, v248
        v_mul_f32 v150, v150, v248
        v_mul_f32 v151, v151, v248
        v_mul_f32 v152, v152, v248
        v_mul_f32 v153, v153, v248
        v_mul_f32 v154, v154, v248
        v_mul_f32 v155, v155, v248
        v_mul_f32 v156, v156, v248
        v_mul_f32 v157, v157, v248
        v_mul_f32 v158, v158, v248
        v_mul_f32 v159, v159, v248
        v_mul_f32 v160, v160, v248
        v_mul_f32 v161, v161, v248
        v_mul_f32 v162, v162, v248
        v_mul_f32 v163, v163, v248
        v_mul_f32 v164, v164, v248
        v_mul_f32 v165, v165, v248
        v_mul_f32 v166, v166, v248
        v_mul_f32 v167, v167, v248
        v_mul_f32 v168, v168, v248
        v_mul_f32 v169, v169, v248
        v_mul_f32 v170, v170, v248
        v_mul_f32 v171, v171, v248
        v_mul_f32 v172, v172, v248
        v_mul_f32 v173, v173, v248
        v_mul_f32 v174, v174, v248
        v_mul_f32 v175, v175, v248
        v_mul_f32 v176, v176, v248
        v_mul_f32 v177, v177, v248
        v_mul_f32 v178, v178, v248
        v_mul_f32 v179, v179, v248
        v_mul_f32 v180, v180, v248
        v_mul_f32 v181, v181, v248
        v_mul_f32 v182, v182, v248
        v_mul_f32 v183, v183, v248
        v_mul_f32 v184, v184, v248
        v_mul_f32 v185, v185, v248
        v_mul_f32 v186, v186, v248
        v_mul_f32 v187, v187, v248
        v_mul_f32 v188, v188, v248
        v_mul_f32 v189, v189, v248
        v_mul_f32 v190, v190, v248
        v_mul_f32 v191, v191, v248
        v_mul_f32 v192, v192, v248
        v_mul_f32 v193, v193, v248
        v_mul_f32 v194, v194, v248
        v_mul_f32 v195, v195, v248
        v_mul_f32 v196, v196, v248
        v_mul_f32 v197, v197, v248
        v_mul_f32 v198, v198, v248
        v_mul_f32 v199, v199, v248
        // a row past the last token of the chunk is computed and not stored
        v_add_u32 v248, s21, v2
        v_cmp_gt_u32_e32 vcc_lo, s16, v248
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        v_mul_u32_u24 v244, 2048, v248
        v_add_u32 v244, s23, v244
        v_lshlrev_b32 v248, 3, v3
        v_add_u32 v244, v248, v244
        v_lshlrev_b32 v244, 2, v244
        global_store_dwordx4 v244, v[72:75], s[4:5] offset:0
        global_store_dwordx4 v244, v[76:79], s[4:5] offset:16
        global_store_dwordx4 v244, v[80:83], s[4:5] offset:64
        global_store_dwordx4 v244, v[84:87], s[4:5] offset:80
        global_store_dwordx4 v244, v[88:91], s[4:5] offset:128
        global_store_dwordx4 v244, v[92:95], s[4:5] offset:144
        global_store_dwordx4 v244, v[96:99], s[4:5] offset:192
        global_store_dwordx4 v244, v[100:103], s[4:5] offset:208
        global_store_dwordx4 v244, v[104:107], s[4:5] offset:256
        global_store_dwordx4 v244, v[108:111], s[4:5] offset:272
        global_store_dwordx4 v244, v[112:115], s[4:5] offset:320
        global_store_dwordx4 v244, v[116:119], s[4:5] offset:336
        global_store_dwordx4 v244, v[120:123], s[4:5] offset:384
        global_store_dwordx4 v244, v[124:127], s[4:5] offset:400
        global_store_dwordx4 v244, v[128:131], s[4:5] offset:448
        global_store_dwordx4 v244, v[132:135], s[4:5] offset:464
        global_store_dwordx4 v244, v[136:139], s[4:5] offset:512
        global_store_dwordx4 v244, v[140:143], s[4:5] offset:528
        global_store_dwordx4 v244, v[144:147], s[4:5] offset:576
        global_store_dwordx4 v244, v[148:151], s[4:5] offset:592
        global_store_dwordx4 v244, v[152:155], s[4:5] offset:640
        global_store_dwordx4 v244, v[156:159], s[4:5] offset:656
        global_store_dwordx4 v244, v[160:163], s[4:5] offset:704
        global_store_dwordx4 v244, v[164:167], s[4:5] offset:720
        global_store_dwordx4 v244, v[168:171], s[4:5] offset:768
        global_store_dwordx4 v244, v[172:175], s[4:5] offset:784
        global_store_dwordx4 v244, v[176:179], s[4:5] offset:832
        global_store_dwordx4 v244, v[180:183], s[4:5] offset:848
        global_store_dwordx4 v244, v[184:187], s[4:5] offset:896
        global_store_dwordx4 v244, v[188:191], s[4:5] offset:912
        global_store_dwordx4 v244, v[192:195], s[4:5] offset:960
        global_store_dwordx4 v244, v[196:199], s[4:5] offset:976
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
