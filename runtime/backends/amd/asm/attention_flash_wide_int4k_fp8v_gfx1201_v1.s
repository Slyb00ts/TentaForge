// =============================================================================
// File: attention_flash_wide_int4k_fp8v_gfx1201_v1.s
// Description: Project-owned gfx1201 causal grouped-query prompt attention over a head of two hundred and fifty-six elements, a four-bit integer key cache and an eight-bit float value cache. A key tile arrives as nibbles under a block scale and is widened into the operand in registers, with the depth permuted so a lane's hundred and twenty-eight elements are contiguous; the value tile enters v_wmma_f32_16x16x16_fp8_fp8 in the format it is stored in, which narrows the softmax weights with it, and the output store undoes the dimension interleaving that leaves.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj attention_flash_wide_int4k_fp8v_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dword s14, s[0:1], 0x30
        s_load_dword s18, s[0:1], 0x34
        s_load_dword s16, s[0:1], 0x38
        s_load_dwordx2 s[40:41], s[0:1], 0x20
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_and_b32 v2, 15, v1
        v_lshrrev_b32 v3, 4, v1
        // The head count is not a power of two here, so the tile of queries and the head come
        // out of a division rather than a shift and a mask.
        s_mov_b32 s19, ttmp9
        v_mov_b32 v4, s19
        v_cvt_f32_u32 v5, 24
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 24, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 24
        v_mov_b32 v4, 24
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s30, v5
        v_readfirstlane_b32 s20, v6
        s_lshl_b32 s21, s30, 4
        // the key head these query heads share
        v_mov_b32 v4, s20
        v_cvt_f32_u32 v5, 6
        v_rcp_iflag_f32 v5, v5
        s_nop 1
        v_mul_f32 v5, 0x3f7ffffc, v5
        v_cvt_f32_u32 v6, v4
        v_mul_f32 v5, v6, v5
        v_trunc_f32 v5, v5
        v_cvt_u32_f32 v5, v5
        v_mul_lo_u32 v6, 6, v5
        v_sub_u32 v6, v4, v6
        v_cmp_ge_u32 vcc_lo, v6, 6
        v_mov_b32 v4, 6
        s_wait_alu 0xfffd
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_sub_u32 v6, v6, v4
        v_mov_b32 v4, 1
        v_cndmask_b32 v4, 0, v4, vcc_lo
        v_add_u32 v5, v5, v4
        v_readfirstlane_b32 s31, v5
        s_mul_i32 s22, s31, 256
        s_add_u32 s22, s18, s22
        // **Two pools, two units.** The value row is a byte an element, so the element base is
        // already the byte base; the key row is counted in bytes because four bits an element is
        // not a shift of an element index, so the layer's first position is recovered from the
        // element base and multiplied by the packed row instead.
        s_lshr_b32 s34, s18, 10
        s_mul_i32 s35, s34, 576
        s_mul_i32 s36, s31, 128
        s_add_u32 s37, s35, s36
        s_mul_i32 s36, s31, 16
        s_add_u32 s36, s36, 512
        s_add_u32 s38, s35, s36
        s_mul_i32 s23, s20, 256
        // this lane's query, absolute, and the first key its row of the score tile holds
        v_lshlrev_b32 v229, 3, v3
        v_add_u32 v230, s21, v2
        v_add_u32 v230, s14, v230
        v_mov_b32 v231, 0xf149f2ca
        // the identity lane pattern, so the exchange swaps the two halves of the wave
        // rather than broadcasting one lane of them
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // A tile can run past the last token of the chunk. Its rows are held to the last token
        // there is, so nothing they read leaves the buffer, and their answers are not stored.
        s_sub_u32 s17, s16, 1
        v_add_u32 v232, s21, v2
        v_min_u32 v233, s17, v232
        // query operand: loaded as single precision, converted once
        v_mul_u32_u24 v228, 6144, v233
        v_add_u32 v228, s23, v228
        v_lshlrev_b32 v232, 7, v3
        v_add_u32 v228, v232, v228
        v_lshlrev_b32 v228, 2, v228
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:0
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:16
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:32
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:48
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v8, v208, v212
        v_pack_b32_f16 v9, v209, v213
        v_pack_b32_f16 v10, v210, v214
        v_pack_b32_f16 v11, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v12, v216, v220
        v_pack_b32_f16 v13, v217, v221
        v_pack_b32_f16 v14, v218, v222
        v_pack_b32_f16 v15, v219, v223
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:64
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:80
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:96
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:112
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v16, v208, v212
        v_pack_b32_f16 v17, v209, v213
        v_pack_b32_f16 v18, v210, v214
        v_pack_b32_f16 v19, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v20, v216, v220
        v_pack_b32_f16 v21, v217, v221
        v_pack_b32_f16 v22, v218, v222
        v_pack_b32_f16 v23, v219, v223
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:128
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:144
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:160
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:176
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v24, v208, v212
        v_pack_b32_f16 v25, v209, v213
        v_pack_b32_f16 v26, v210, v214
        v_pack_b32_f16 v27, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v28, v216, v220
        v_pack_b32_f16 v29, v217, v221
        v_pack_b32_f16 v30, v218, v222
        v_pack_b32_f16 v31, v219, v223
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:192
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:208
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:224
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:240
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v32, v208, v212
        v_pack_b32_f16 v33, v209, v213
        v_pack_b32_f16 v34, v210, v214
        v_pack_b32_f16 v35, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v36, v216, v220
        v_pack_b32_f16 v37, v217, v221
        v_pack_b32_f16 v38, v218, v222
        v_pack_b32_f16 v39, v219, v223
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:256
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:272
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:288
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:304
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v40, v208, v212
        v_pack_b32_f16 v41, v209, v213
        v_pack_b32_f16 v42, v210, v214
        v_pack_b32_f16 v43, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v44, v216, v220
        v_pack_b32_f16 v45, v217, v221
        v_pack_b32_f16 v46, v218, v222
        v_pack_b32_f16 v47, v219, v223
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:320
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:336
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:352
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:368
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v48, v208, v212
        v_pack_b32_f16 v49, v209, v213
        v_pack_b32_f16 v50, v210, v214
        v_pack_b32_f16 v51, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v52, v216, v220
        v_pack_b32_f16 v53, v217, v221
        v_pack_b32_f16 v54, v218, v222
        v_pack_b32_f16 v55, v219, v223
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:384
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:400
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:416
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:432
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v56, v208, v212
        v_pack_b32_f16 v57, v209, v213
        v_pack_b32_f16 v58, v210, v214
        v_pack_b32_f16 v59, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v60, v216, v220
        v_pack_b32_f16 v61, v217, v221
        v_pack_b32_f16 v62, v218, v222
        v_pack_b32_f16 v63, v219, v223
        global_load_dwordx4 v[208:211], v228, s[6:7] offset:448
        global_load_dwordx4 v[212:215], v228, s[6:7] offset:464
        global_load_dwordx4 v[216:219], v228, s[6:7] offset:480
        global_load_dwordx4 v[220:223], v228, s[6:7] offset:496
        s_wait_loadcnt 0x0
        v_cvt_f16_f32 v208, v208
        v_cvt_f16_f32 v209, v209
        v_cvt_f16_f32 v210, v210
        v_cvt_f16_f32 v211, v211
        v_cvt_f16_f32 v212, v212
        v_cvt_f16_f32 v213, v213
        v_cvt_f16_f32 v214, v214
        v_cvt_f16_f32 v215, v215
        v_pack_b32_f16 v64, v208, v212
        v_pack_b32_f16 v65, v209, v213
        v_pack_b32_f16 v66, v210, v214
        v_pack_b32_f16 v67, v211, v215
        v_cvt_f16_f32 v216, v216
        v_cvt_f16_f32 v217, v217
        v_cvt_f16_f32 v218, v218
        v_cvt_f16_f32 v219, v219
        v_cvt_f16_f32 v220, v220
        v_cvt_f16_f32 v221, v221
        v_cvt_f16_f32 v222, v222
        v_cvt_f16_f32 v223, v223
        v_pack_b32_f16 v68, v216, v220
        v_pack_b32_f16 v69, v217, v221
        v_pack_b32_f16 v70, v218, v222
        v_pack_b32_f16 v71, v219, v223
        // key operand address: key is the lane modulo sixteen, eight dimensions of one position
        v_mul_u32_u24 v245, 576, v2
        v_add_u32 v245, s37, v245
        v_lshlrev_b32 v232, 6, v3
        v_add_u32 v245, v232, v245
        // and the four block scales this lane's hundred and twenty-eight elements stand under
        v_mul_u32_u24 v246, 576, v2
        v_add_u32 v246, s38, v246
        v_lshlrev_b32 v232, 3, v3
        v_add_u32 v246, v232, v246
        v_mov_b32 v241, 0x64006400
        v_mov_b32 v242, 0xe408e408
        // transposed value operand: donor lane D covers position 8*(D/16) + D mod 8
        // and dimension 8*((D/8) mod 2)
        v_lshrrev_b32 v232, 4, v1
        v_lshlrev_b32 v232, 3, v232
        v_and_b32 v233, 7, v1
        v_add_u32 v232, v233, v232
        v_mul_u32_u24 v247, 1024, v232
        v_add_u32 v247, s22, v247
        v_lshrrev_b32 v232, 3, v1
        v_and_b32 v232, 1, v232
        v_lshlrev_b32 v232, 4, v232
        v_add_u32 v247, v232, v247
        // **Eight binades of headroom for the weights**, one instruction a tile below. `e4m3`
        // reaches down to two to the minus ninth, so a weight five and a half binades under the
        // row's maximum would flush to zero five binades earlier than it needs to; subtracting
        // eight natural logarithms of two from the maximum multiplies every weight by two
        // hundred and fifty-six, and the denominator carries the same shift.
        v_mov_b32 v244, 0x40b17218
        v_mov_b32 v224, v231
        v_mov_b32 v225, 0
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
.Lkeytile:
        // **Where this tile is, from the block table**, in the three units this cache is
        // counted in: the packed key row and its scale plane are bytes of a row that is
        // not a power of two, so the block's offset is a multiply; a value is a byte an
        // element, so it is a shift. One entry places all three.
        s_lshr_b32 s42, s26, 4
        s_lshl_b32 s42, s42, 2
        s_load_dword s43, s[40:41], s42
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        s_mul_i32 s44, s43, 9216
        s_wait_alu 0xfffe
        v_add_u32 v226, s44, v245
        v_add_u32 v238, s44, v246
        s_lshl_b32 s45, s43, 14
        s_wait_alu 0xfffe
        v_add_u32 v227, s45, v247
        v_mov_b32 v200, 0
        v_mov_b32 v201, 0
        v_mov_b32 v202, 0
        v_mov_b32 v203, 0
        v_mov_b32 v204, 0
        v_mov_b32 v205, 0
        v_mov_b32 v206, 0
        v_mov_b32 v207, 0
        // a stage's whole share of the key tile, in one load and a quarter of the bytes
        global_load_dwordx4 v[208:211], v226, s[8:9] offset:0
        global_load_ushort v239, v238, s[8:9] offset:0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **The widening, in place.** The four dwords of nibbles sit at the bottom of the
        // operand bank and are consumed from the top down, so the four halves a dword becomes
        // never overwrite a dword that has not been read yet — and a stage is thirty-two
        // elements a lane, which is exactly one block, so it stands under one scale.
        v_perm_b32 v240, v239, v239, 0x01000100
        v_xor_b32 v211, 0x88888888, v211
        v_lshrrev_b32 v223, 12, v211
        v_and_or_b32 v223, v223, 0x000f000f, v241
        v_lshrrev_b32 v222, 8, v211
        v_and_or_b32 v222, v222, 0x000f000f, v241
        v_lshrrev_b32 v221, 4, v211
        v_and_or_b32 v221, v221, 0x000f000f, v241
        v_and_or_b32 v220, v211, 0x000f000f, v241
        v_pk_add_f16 v220, v220, v242
        v_pk_mul_f16 v220, v220, v240
        v_pk_add_f16 v221, v221, v242
        v_pk_mul_f16 v221, v221, v240
        v_pk_add_f16 v222, v222, v242
        v_pk_mul_f16 v222, v222, v240
        v_pk_add_f16 v223, v223, v242
        v_pk_mul_f16 v223, v223, v240
        v_xor_b32 v210, 0x88888888, v210
        v_lshrrev_b32 v219, 12, v210
        v_and_or_b32 v219, v219, 0x000f000f, v241
        v_lshrrev_b32 v218, 8, v210
        v_and_or_b32 v218, v218, 0x000f000f, v241
        v_lshrrev_b32 v217, 4, v210
        v_and_or_b32 v217, v217, 0x000f000f, v241
        v_and_or_b32 v216, v210, 0x000f000f, v241
        v_pk_add_f16 v216, v216, v242
        v_pk_mul_f16 v216, v216, v240
        v_pk_add_f16 v217, v217, v242
        v_pk_mul_f16 v217, v217, v240
        v_pk_add_f16 v218, v218, v242
        v_pk_mul_f16 v218, v218, v240
        v_pk_add_f16 v219, v219, v242
        v_pk_mul_f16 v219, v219, v240
        v_xor_b32 v209, 0x88888888, v209
        v_lshrrev_b32 v215, 12, v209
        v_and_or_b32 v215, v215, 0x000f000f, v241
        v_lshrrev_b32 v214, 8, v209
        v_and_or_b32 v214, v214, 0x000f000f, v241
        v_lshrrev_b32 v213, 4, v209
        v_and_or_b32 v213, v213, 0x000f000f, v241
        v_and_or_b32 v212, v209, 0x000f000f, v241
        v_pk_add_f16 v212, v212, v242
        v_pk_mul_f16 v212, v212, v240
        v_pk_add_f16 v213, v213, v242
        v_pk_mul_f16 v213, v213, v240
        v_pk_add_f16 v214, v214, v242
        v_pk_mul_f16 v214, v214, v240
        v_pk_add_f16 v215, v215, v242
        v_pk_mul_f16 v215, v215, v240
        v_xor_b32 v208, 0x88888888, v208
        v_lshrrev_b32 v211, 12, v208
        v_and_or_b32 v211, v211, 0x000f000f, v241
        v_lshrrev_b32 v210, 8, v208
        v_and_or_b32 v210, v210, 0x000f000f, v241
        v_lshrrev_b32 v209, 4, v208
        v_and_or_b32 v209, v209, 0x000f000f, v241
        v_and_or_b32 v208, v208, 0x000f000f, v241
        v_pk_add_f16 v208, v208, v242
        v_pk_mul_f16 v208, v208, v240
        v_pk_add_f16 v209, v209, v242
        v_pk_mul_f16 v209, v209, v240
        v_pk_add_f16 v210, v210, v242
        v_pk_mul_f16 v210, v210, v240
        v_pk_add_f16 v211, v211, v242
        v_pk_mul_f16 v211, v211, v240
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[8:11], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[12:15], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[16:19], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[20:23], v[200:207]
        // a stage's whole share of the key tile, in one load and a quarter of the bytes
        global_load_dwordx4 v[208:211], v226, s[8:9] offset:16
        global_load_ushort v239, v238, s[8:9] offset:2
        s_wait_loadcnt 0x0
        // **The widening, in place.** The four dwords of nibbles sit at the bottom of the
        // operand bank and are consumed from the top down, so the four halves a dword becomes
        // never overwrite a dword that has not been read yet — and a stage is thirty-two
        // elements a lane, which is exactly one block, so it stands under one scale.
        v_perm_b32 v240, v239, v239, 0x01000100
        v_xor_b32 v211, 0x88888888, v211
        v_lshrrev_b32 v223, 12, v211
        v_and_or_b32 v223, v223, 0x000f000f, v241
        v_lshrrev_b32 v222, 8, v211
        v_and_or_b32 v222, v222, 0x000f000f, v241
        v_lshrrev_b32 v221, 4, v211
        v_and_or_b32 v221, v221, 0x000f000f, v241
        v_and_or_b32 v220, v211, 0x000f000f, v241
        v_pk_add_f16 v220, v220, v242
        v_pk_mul_f16 v220, v220, v240
        v_pk_add_f16 v221, v221, v242
        v_pk_mul_f16 v221, v221, v240
        v_pk_add_f16 v222, v222, v242
        v_pk_mul_f16 v222, v222, v240
        v_pk_add_f16 v223, v223, v242
        v_pk_mul_f16 v223, v223, v240
        v_xor_b32 v210, 0x88888888, v210
        v_lshrrev_b32 v219, 12, v210
        v_and_or_b32 v219, v219, 0x000f000f, v241
        v_lshrrev_b32 v218, 8, v210
        v_and_or_b32 v218, v218, 0x000f000f, v241
        v_lshrrev_b32 v217, 4, v210
        v_and_or_b32 v217, v217, 0x000f000f, v241
        v_and_or_b32 v216, v210, 0x000f000f, v241
        v_pk_add_f16 v216, v216, v242
        v_pk_mul_f16 v216, v216, v240
        v_pk_add_f16 v217, v217, v242
        v_pk_mul_f16 v217, v217, v240
        v_pk_add_f16 v218, v218, v242
        v_pk_mul_f16 v218, v218, v240
        v_pk_add_f16 v219, v219, v242
        v_pk_mul_f16 v219, v219, v240
        v_xor_b32 v209, 0x88888888, v209
        v_lshrrev_b32 v215, 12, v209
        v_and_or_b32 v215, v215, 0x000f000f, v241
        v_lshrrev_b32 v214, 8, v209
        v_and_or_b32 v214, v214, 0x000f000f, v241
        v_lshrrev_b32 v213, 4, v209
        v_and_or_b32 v213, v213, 0x000f000f, v241
        v_and_or_b32 v212, v209, 0x000f000f, v241
        v_pk_add_f16 v212, v212, v242
        v_pk_mul_f16 v212, v212, v240
        v_pk_add_f16 v213, v213, v242
        v_pk_mul_f16 v213, v213, v240
        v_pk_add_f16 v214, v214, v242
        v_pk_mul_f16 v214, v214, v240
        v_pk_add_f16 v215, v215, v242
        v_pk_mul_f16 v215, v215, v240
        v_xor_b32 v208, 0x88888888, v208
        v_lshrrev_b32 v211, 12, v208
        v_and_or_b32 v211, v211, 0x000f000f, v241
        v_lshrrev_b32 v210, 8, v208
        v_and_or_b32 v210, v210, 0x000f000f, v241
        v_lshrrev_b32 v209, 4, v208
        v_and_or_b32 v209, v209, 0x000f000f, v241
        v_and_or_b32 v208, v208, 0x000f000f, v241
        v_pk_add_f16 v208, v208, v242
        v_pk_mul_f16 v208, v208, v240
        v_pk_add_f16 v209, v209, v242
        v_pk_mul_f16 v209, v209, v240
        v_pk_add_f16 v210, v210, v242
        v_pk_mul_f16 v210, v210, v240
        v_pk_add_f16 v211, v211, v242
        v_pk_mul_f16 v211, v211, v240
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[24:27], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[28:31], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[32:35], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[36:39], v[200:207]
        // a stage's whole share of the key tile, in one load and a quarter of the bytes
        global_load_dwordx4 v[208:211], v226, s[8:9] offset:32
        global_load_ushort v239, v238, s[8:9] offset:4
        s_wait_loadcnt 0x0
        // **The widening, in place.** The four dwords of nibbles sit at the bottom of the
        // operand bank and are consumed from the top down, so the four halves a dword becomes
        // never overwrite a dword that has not been read yet — and a stage is thirty-two
        // elements a lane, which is exactly one block, so it stands under one scale.
        v_perm_b32 v240, v239, v239, 0x01000100
        v_xor_b32 v211, 0x88888888, v211
        v_lshrrev_b32 v223, 12, v211
        v_and_or_b32 v223, v223, 0x000f000f, v241
        v_lshrrev_b32 v222, 8, v211
        v_and_or_b32 v222, v222, 0x000f000f, v241
        v_lshrrev_b32 v221, 4, v211
        v_and_or_b32 v221, v221, 0x000f000f, v241
        v_and_or_b32 v220, v211, 0x000f000f, v241
        v_pk_add_f16 v220, v220, v242
        v_pk_mul_f16 v220, v220, v240
        v_pk_add_f16 v221, v221, v242
        v_pk_mul_f16 v221, v221, v240
        v_pk_add_f16 v222, v222, v242
        v_pk_mul_f16 v222, v222, v240
        v_pk_add_f16 v223, v223, v242
        v_pk_mul_f16 v223, v223, v240
        v_xor_b32 v210, 0x88888888, v210
        v_lshrrev_b32 v219, 12, v210
        v_and_or_b32 v219, v219, 0x000f000f, v241
        v_lshrrev_b32 v218, 8, v210
        v_and_or_b32 v218, v218, 0x000f000f, v241
        v_lshrrev_b32 v217, 4, v210
        v_and_or_b32 v217, v217, 0x000f000f, v241
        v_and_or_b32 v216, v210, 0x000f000f, v241
        v_pk_add_f16 v216, v216, v242
        v_pk_mul_f16 v216, v216, v240
        v_pk_add_f16 v217, v217, v242
        v_pk_mul_f16 v217, v217, v240
        v_pk_add_f16 v218, v218, v242
        v_pk_mul_f16 v218, v218, v240
        v_pk_add_f16 v219, v219, v242
        v_pk_mul_f16 v219, v219, v240
        v_xor_b32 v209, 0x88888888, v209
        v_lshrrev_b32 v215, 12, v209
        v_and_or_b32 v215, v215, 0x000f000f, v241
        v_lshrrev_b32 v214, 8, v209
        v_and_or_b32 v214, v214, 0x000f000f, v241
        v_lshrrev_b32 v213, 4, v209
        v_and_or_b32 v213, v213, 0x000f000f, v241
        v_and_or_b32 v212, v209, 0x000f000f, v241
        v_pk_add_f16 v212, v212, v242
        v_pk_mul_f16 v212, v212, v240
        v_pk_add_f16 v213, v213, v242
        v_pk_mul_f16 v213, v213, v240
        v_pk_add_f16 v214, v214, v242
        v_pk_mul_f16 v214, v214, v240
        v_pk_add_f16 v215, v215, v242
        v_pk_mul_f16 v215, v215, v240
        v_xor_b32 v208, 0x88888888, v208
        v_lshrrev_b32 v211, 12, v208
        v_and_or_b32 v211, v211, 0x000f000f, v241
        v_lshrrev_b32 v210, 8, v208
        v_and_or_b32 v210, v210, 0x000f000f, v241
        v_lshrrev_b32 v209, 4, v208
        v_and_or_b32 v209, v209, 0x000f000f, v241
        v_and_or_b32 v208, v208, 0x000f000f, v241
        v_pk_add_f16 v208, v208, v242
        v_pk_mul_f16 v208, v208, v240
        v_pk_add_f16 v209, v209, v242
        v_pk_mul_f16 v209, v209, v240
        v_pk_add_f16 v210, v210, v242
        v_pk_mul_f16 v210, v210, v240
        v_pk_add_f16 v211, v211, v242
        v_pk_mul_f16 v211, v211, v240
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[40:43], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[44:47], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[48:51], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[52:55], v[200:207]
        // a stage's whole share of the key tile, in one load and a quarter of the bytes
        global_load_dwordx4 v[208:211], v226, s[8:9] offset:48
        global_load_ushort v239, v238, s[8:9] offset:6
        s_wait_loadcnt 0x0
        // **The widening, in place.** The four dwords of nibbles sit at the bottom of the
        // operand bank and are consumed from the top down, so the four halves a dword becomes
        // never overwrite a dword that has not been read yet — and a stage is thirty-two
        // elements a lane, which is exactly one block, so it stands under one scale.
        v_perm_b32 v240, v239, v239, 0x01000100
        v_xor_b32 v211, 0x88888888, v211
        v_lshrrev_b32 v223, 12, v211
        v_and_or_b32 v223, v223, 0x000f000f, v241
        v_lshrrev_b32 v222, 8, v211
        v_and_or_b32 v222, v222, 0x000f000f, v241
        v_lshrrev_b32 v221, 4, v211
        v_and_or_b32 v221, v221, 0x000f000f, v241
        v_and_or_b32 v220, v211, 0x000f000f, v241
        v_pk_add_f16 v220, v220, v242
        v_pk_mul_f16 v220, v220, v240
        v_pk_add_f16 v221, v221, v242
        v_pk_mul_f16 v221, v221, v240
        v_pk_add_f16 v222, v222, v242
        v_pk_mul_f16 v222, v222, v240
        v_pk_add_f16 v223, v223, v242
        v_pk_mul_f16 v223, v223, v240
        v_xor_b32 v210, 0x88888888, v210
        v_lshrrev_b32 v219, 12, v210
        v_and_or_b32 v219, v219, 0x000f000f, v241
        v_lshrrev_b32 v218, 8, v210
        v_and_or_b32 v218, v218, 0x000f000f, v241
        v_lshrrev_b32 v217, 4, v210
        v_and_or_b32 v217, v217, 0x000f000f, v241
        v_and_or_b32 v216, v210, 0x000f000f, v241
        v_pk_add_f16 v216, v216, v242
        v_pk_mul_f16 v216, v216, v240
        v_pk_add_f16 v217, v217, v242
        v_pk_mul_f16 v217, v217, v240
        v_pk_add_f16 v218, v218, v242
        v_pk_mul_f16 v218, v218, v240
        v_pk_add_f16 v219, v219, v242
        v_pk_mul_f16 v219, v219, v240
        v_xor_b32 v209, 0x88888888, v209
        v_lshrrev_b32 v215, 12, v209
        v_and_or_b32 v215, v215, 0x000f000f, v241
        v_lshrrev_b32 v214, 8, v209
        v_and_or_b32 v214, v214, 0x000f000f, v241
        v_lshrrev_b32 v213, 4, v209
        v_and_or_b32 v213, v213, 0x000f000f, v241
        v_and_or_b32 v212, v209, 0x000f000f, v241
        v_pk_add_f16 v212, v212, v242
        v_pk_mul_f16 v212, v212, v240
        v_pk_add_f16 v213, v213, v242
        v_pk_mul_f16 v213, v213, v240
        v_pk_add_f16 v214, v214, v242
        v_pk_mul_f16 v214, v214, v240
        v_pk_add_f16 v215, v215, v242
        v_pk_mul_f16 v215, v215, v240
        v_xor_b32 v208, 0x88888888, v208
        v_lshrrev_b32 v211, 12, v208
        v_and_or_b32 v211, v211, 0x000f000f, v241
        v_lshrrev_b32 v210, 8, v208
        v_and_or_b32 v210, v210, 0x000f000f, v241
        v_lshrrev_b32 v209, 4, v208
        v_and_or_b32 v209, v209, 0x000f000f, v241
        v_and_or_b32 v208, v208, 0x000f000f, v241
        v_pk_add_f16 v208, v208, v242
        v_pk_mul_f16 v208, v208, v240
        v_pk_add_f16 v209, v209, v242
        v_pk_mul_f16 v209, v209, v240
        v_pk_add_f16 v210, v210, v242
        v_pk_mul_f16 v210, v210, v240
        v_pk_add_f16 v211, v211, v242
        v_pk_mul_f16 v211, v211, v240
        v_wmma_f32_16x16x16_f16 v[200:207], v[208:211], v[56:59], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[212:215], v[60:63], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[216:219], v[64:67], v[200:207]
        v_wmma_f32_16x16x16_f16 v[200:207], v[220:223], v[68:71], v[200:207]
        v_mul_f32 v200, 0x3d800000, v200
        v_mul_f32 v201, 0x3d800000, v201
        v_mul_f32 v202, 0x3d800000, v202
        v_mul_f32 v203, 0x3d800000, v203
        v_mul_f32 v204, 0x3d800000, v204
        v_mul_f32 v205, 0x3d800000, v205
        v_mul_f32 v206, 0x3d800000, v206
        v_mul_f32 v207, 0x3d800000, v207
        // causal bound without a branch: a key past this lane's query is pushed out of range
        v_add_u32 v232, s26, v229
        v_add_u32 v233, 0, v232
        v_cmp_le_u32_e64 s2, v233, v230
        v_add_u32 v233, 1, v232
        v_cmp_le_u32_e64 s3, v233, v230
        v_add_u32 v233, 2, v232
        v_cmp_le_u32_e64 s12, v233, v230
        v_add_u32 v233, 3, v232
        v_cmp_le_u32_e64 s13, v233, v230
        v_add_u32 v233, 4, v232
        v_cmp_le_u32_e64 s46, v233, v230
        v_add_u32 v233, 5, v232
        v_cmp_le_u32_e64 s47, v233, v230
        v_add_u32 v233, 6, v232
        v_cmp_le_u32_e64 s48, v233, v230
        v_add_u32 v233, 7, v232
        v_cmp_le_u32_e64 s49, v233, v230
        s_wait_alu 0xf1ff
        v_cndmask_b32_e64 v200, v231, v200, s2
        v_cndmask_b32_e64 v201, v231, v201, s3
        v_cndmask_b32_e64 v202, v231, v202, s12
        v_cndmask_b32_e64 v203, v231, v203, s13
        v_cndmask_b32_e64 v204, v231, v204, s46
        v_cndmask_b32_e64 v205, v231, v205, s47
        v_cndmask_b32_e64 v206, v231, v206, s48
        v_cndmask_b32_e64 v207, v231, v207, s49
        // row maximum: eight registers of this lane, then the other half of the wave
        v_max3_f32 v232, v200, v201, v202
        v_max3_f32 v232, v232, v203, v204
        v_max3_f32 v232, v232, v205, v206
        v_max_f32 v232, v232, v207
        v_permlanex16_b32 v233, v232, s28, s29
        v_max_f32 v232, v232, v233
        v_max_f32 v234, v224, v232
        v_sub_f32 v235, v224, v234
        v_mul_f32 v235, 0x3fb8aa3b, v235
        v_exp_f32 v235, v235
        v_mov_b32 v224, v234
        // every exponential in one run: it pairs with vector arithmetic but not with a
        // matrix instruction
        v_sub_f32 v243, v234, v244
        v_sub_f32 v200, v200, v243
        v_sub_f32 v201, v201, v243
        v_sub_f32 v202, v202, v243
        v_sub_f32 v203, v203, v243
        v_sub_f32 v204, v204, v243
        v_sub_f32 v205, v205, v243
        v_sub_f32 v206, v206, v243
        v_sub_f32 v207, v207, v243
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
        v_add_f32 v236, v200, v201
        v_add_f32 v236, v236, v202
        v_add_f32 v236, v236, v203
        v_add_f32 v236, v236, v204
        v_add_f32 v236, v236, v205
        v_add_f32 v236, v236, v206
        v_add_f32 v236, v236, v207
        v_permlanex16_b32 v237, v236, s28, s29
        v_add_f32 v236, v236, v237
        v_mul_f32 v225, v225, v235
        v_add_f32 v225, v225, v236
        // the weights become the second product's operand where they already sit; the scratch
        // the key staged through is free by now and holds the conversion
        // **Eight bits on both sides, because the instruction takes no other pairing.** A weight
        // is `exp(s - max)` and lies in `(0, 1]`, so it is shifted eight binades before it
        // narrows; the denominator is summed from the same shifted weights.
        v_cvt_pk_fp8_f32 v200, v200, v201
        v_cvt_pk_fp8_f32 v200, v202, v203 op_sel:[0,0,1]
        v_cvt_pk_fp8_f32 v201, v204, v205
        v_cvt_pk_fp8_f32 v201, v206, v207 op_sel:[0,0,1]
        v_mul_f32 v72, v72, v235
        v_mul_f32 v73, v73, v235
        v_mul_f32 v74, v74, v235
        v_mul_f32 v75, v75, v235
        v_mul_f32 v76, v76, v235
        v_mul_f32 v77, v77, v235
        v_mul_f32 v78, v78, v235
        v_mul_f32 v79, v79, v235
        v_mul_f32 v80, v80, v235
        v_mul_f32 v81, v81, v235
        v_mul_f32 v82, v82, v235
        v_mul_f32 v83, v83, v235
        v_mul_f32 v84, v84, v235
        v_mul_f32 v85, v85, v235
        v_mul_f32 v86, v86, v235
        v_mul_f32 v87, v87, v235
        v_mul_f32 v88, v88, v235
        v_mul_f32 v89, v89, v235
        v_mul_f32 v90, v90, v235
        v_mul_f32 v91, v91, v235
        v_mul_f32 v92, v92, v235
        v_mul_f32 v93, v93, v235
        v_mul_f32 v94, v94, v235
        v_mul_f32 v95, v95, v235
        v_mul_f32 v96, v96, v235
        v_mul_f32 v97, v97, v235
        v_mul_f32 v98, v98, v235
        v_mul_f32 v99, v99, v235
        v_mul_f32 v100, v100, v235
        v_mul_f32 v101, v101, v235
        v_mul_f32 v102, v102, v235
        v_mul_f32 v103, v103, v235
        v_mul_f32 v104, v104, v235
        v_mul_f32 v105, v105, v235
        v_mul_f32 v106, v106, v235
        v_mul_f32 v107, v107, v235
        v_mul_f32 v108, v108, v235
        v_mul_f32 v109, v109, v235
        v_mul_f32 v110, v110, v235
        v_mul_f32 v111, v111, v235
        v_mul_f32 v112, v112, v235
        v_mul_f32 v113, v113, v235
        v_mul_f32 v114, v114, v235
        v_mul_f32 v115, v115, v235
        v_mul_f32 v116, v116, v235
        v_mul_f32 v117, v117, v235
        v_mul_f32 v118, v118, v235
        v_mul_f32 v119, v119, v235
        v_mul_f32 v120, v120, v235
        v_mul_f32 v121, v121, v235
        v_mul_f32 v122, v122, v235
        v_mul_f32 v123, v123, v235
        v_mul_f32 v124, v124, v235
        v_mul_f32 v125, v125, v235
        v_mul_f32 v126, v126, v235
        v_mul_f32 v127, v127, v235
        v_mul_f32 v128, v128, v235
        v_mul_f32 v129, v129, v235
        v_mul_f32 v130, v130, v235
        v_mul_f32 v131, v131, v235
        v_mul_f32 v132, v132, v235
        v_mul_f32 v133, v133, v235
        v_mul_f32 v134, v134, v235
        v_mul_f32 v135, v135, v235
        v_mul_f32 v136, v136, v235
        v_mul_f32 v137, v137, v235
        v_mul_f32 v138, v138, v235
        v_mul_f32 v139, v139, v235
        v_mul_f32 v140, v140, v235
        v_mul_f32 v141, v141, v235
        v_mul_f32 v142, v142, v235
        v_mul_f32 v143, v143, v235
        v_mul_f32 v144, v144, v235
        v_mul_f32 v145, v145, v235
        v_mul_f32 v146, v146, v235
        v_mul_f32 v147, v147, v235
        v_mul_f32 v148, v148, v235
        v_mul_f32 v149, v149, v235
        v_mul_f32 v150, v150, v235
        v_mul_f32 v151, v151, v235
        v_mul_f32 v152, v152, v235
        v_mul_f32 v153, v153, v235
        v_mul_f32 v154, v154, v235
        v_mul_f32 v155, v155, v235
        v_mul_f32 v156, v156, v235
        v_mul_f32 v157, v157, v235
        v_mul_f32 v158, v158, v235
        v_mul_f32 v159, v159, v235
        v_mul_f32 v160, v160, v235
        v_mul_f32 v161, v161, v235
        v_mul_f32 v162, v162, v235
        v_mul_f32 v163, v163, v235
        v_mul_f32 v164, v164, v235
        v_mul_f32 v165, v165, v235
        v_mul_f32 v166, v166, v235
        v_mul_f32 v167, v167, v235
        v_mul_f32 v168, v168, v235
        v_mul_f32 v169, v169, v235
        v_mul_f32 v170, v170, v235
        v_mul_f32 v171, v171, v235
        v_mul_f32 v172, v172, v235
        v_mul_f32 v173, v173, v235
        v_mul_f32 v174, v174, v235
        v_mul_f32 v175, v175, v235
        v_mul_f32 v176, v176, v235
        v_mul_f32 v177, v177, v235
        v_mul_f32 v178, v178, v235
        v_mul_f32 v179, v179, v235
        v_mul_f32 v180, v180, v235
        v_mul_f32 v181, v181, v235
        v_mul_f32 v182, v182, v235
        v_mul_f32 v183, v183, v235
        v_mul_f32 v184, v184, v235
        v_mul_f32 v185, v185, v235
        v_mul_f32 v186, v186, v235
        v_mul_f32 v187, v187, v235
        v_mul_f32 v188, v188, v235
        v_mul_f32 v189, v189, v235
        v_mul_f32 v190, v190, v235
        v_mul_f32 v191, v191, v235
        v_mul_f32 v192, v192, v235
        v_mul_f32 v193, v193, v235
        v_mul_f32 v194, v194, v235
        v_mul_f32 v195, v195, v235
        v_mul_f32 v196, v196, v235
        v_mul_f32 v197, v197, v235
        v_mul_f32 v198, v198, v235
        v_mul_f32 v199, v199, v235
        // **One unit is two dimensions of one position**, so a load covers two dimension
        // tiles and one `v_perm_b32` an output register separates the even bytes from the
        // odd; the dimension axis then comes out interleaved for the store to undo.
        global_load_tr_b128 v[208:211], v227, s[10:11] offset:0
        global_load_tr_b128 v[212:215], v227, s[10:11] offset:32
        s_wait_loadcnt 0x0
        v_perm_b32 v216, v209, v208, 0x06040200
        v_perm_b32 v217, v211, v210, 0x06040200
        v_perm_b32 v218, v209, v208, 0x07050301
        v_perm_b32 v219, v211, v210, 0x07050301
        v_perm_b32 v220, v213, v212, 0x06040200
        v_perm_b32 v221, v215, v214, 0x06040200
        v_perm_b32 v222, v213, v212, 0x07050301
        v_perm_b32 v223, v215, v214, 0x07050301
        v_wmma_f32_16x16x16_fp8_fp8 v[72:79], v[216:217], v[200:201], v[72:79]
        v_wmma_f32_16x16x16_fp8_fp8 v[80:87], v[218:219], v[200:201], v[80:87]
        v_wmma_f32_16x16x16_fp8_fp8 v[88:95], v[220:221], v[200:201], v[88:95]
        v_wmma_f32_16x16x16_fp8_fp8 v[96:103], v[222:223], v[200:201], v[96:103]
        // **One unit is two dimensions of one position**, so a load covers two dimension
        // tiles and one `v_perm_b32` an output register separates the even bytes from the
        // odd; the dimension axis then comes out interleaved for the store to undo.
        global_load_tr_b128 v[208:211], v227, s[10:11] offset:64
        global_load_tr_b128 v[212:215], v227, s[10:11] offset:96
        s_wait_loadcnt 0x0
        v_perm_b32 v216, v209, v208, 0x06040200
        v_perm_b32 v217, v211, v210, 0x06040200
        v_perm_b32 v218, v209, v208, 0x07050301
        v_perm_b32 v219, v211, v210, 0x07050301
        v_perm_b32 v220, v213, v212, 0x06040200
        v_perm_b32 v221, v215, v214, 0x06040200
        v_perm_b32 v222, v213, v212, 0x07050301
        v_perm_b32 v223, v215, v214, 0x07050301
        v_wmma_f32_16x16x16_fp8_fp8 v[104:111], v[216:217], v[200:201], v[104:111]
        v_wmma_f32_16x16x16_fp8_fp8 v[112:119], v[218:219], v[200:201], v[112:119]
        v_wmma_f32_16x16x16_fp8_fp8 v[120:127], v[220:221], v[200:201], v[120:127]
        v_wmma_f32_16x16x16_fp8_fp8 v[128:135], v[222:223], v[200:201], v[128:135]
        // **One unit is two dimensions of one position**, so a load covers two dimension
        // tiles and one `v_perm_b32` an output register separates the even bytes from the
        // odd; the dimension axis then comes out interleaved for the store to undo.
        global_load_tr_b128 v[208:211], v227, s[10:11] offset:128
        global_load_tr_b128 v[212:215], v227, s[10:11] offset:160
        s_wait_loadcnt 0x0
        v_perm_b32 v216, v209, v208, 0x06040200
        v_perm_b32 v217, v211, v210, 0x06040200
        v_perm_b32 v218, v209, v208, 0x07050301
        v_perm_b32 v219, v211, v210, 0x07050301
        v_perm_b32 v220, v213, v212, 0x06040200
        v_perm_b32 v221, v215, v214, 0x06040200
        v_perm_b32 v222, v213, v212, 0x07050301
        v_perm_b32 v223, v215, v214, 0x07050301
        v_wmma_f32_16x16x16_fp8_fp8 v[136:143], v[216:217], v[200:201], v[136:143]
        v_wmma_f32_16x16x16_fp8_fp8 v[144:151], v[218:219], v[200:201], v[144:151]
        v_wmma_f32_16x16x16_fp8_fp8 v[152:159], v[220:221], v[200:201], v[152:159]
        v_wmma_f32_16x16x16_fp8_fp8 v[160:167], v[222:223], v[200:201], v[160:167]
        // **One unit is two dimensions of one position**, so a load covers two dimension
        // tiles and one `v_perm_b32` an output register separates the even bytes from the
        // odd; the dimension axis then comes out interleaved for the store to undo.
        global_load_tr_b128 v[208:211], v227, s[10:11] offset:192
        global_load_tr_b128 v[212:215], v227, s[10:11] offset:224
        s_wait_loadcnt 0x0
        v_perm_b32 v216, v209, v208, 0x06040200
        v_perm_b32 v217, v211, v210, 0x06040200
        v_perm_b32 v218, v209, v208, 0x07050301
        v_perm_b32 v219, v211, v210, 0x07050301
        v_perm_b32 v220, v213, v212, 0x06040200
        v_perm_b32 v221, v215, v214, 0x06040200
        v_perm_b32 v222, v213, v212, 0x07050301
        v_perm_b32 v223, v215, v214, 0x07050301
        v_wmma_f32_16x16x16_fp8_fp8 v[168:175], v[216:217], v[200:201], v[168:175]
        v_wmma_f32_16x16x16_fp8_fp8 v[176:183], v[218:219], v[200:201], v[176:183]
        v_wmma_f32_16x16x16_fp8_fp8 v[184:191], v[220:221], v[200:201], v[184:191]
        v_wmma_f32_16x16x16_fp8_fp8 v[192:199], v[222:223], v[200:201], v[192:199]
        s_add_u32 s26, s26, 16
        s_add_u32 s27, s27, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s27, s25
        s_cbranch_scc1 .Lkeytile
        // the output transposed back by the address rather than by a shuffle
        v_rcp_f32 v232, v225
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
        v_mul_f32 v168, v168, v232
        v_mul_f32 v169, v169, v232
        v_mul_f32 v170, v170, v232
        v_mul_f32 v171, v171, v232
        v_mul_f32 v172, v172, v232
        v_mul_f32 v173, v173, v232
        v_mul_f32 v174, v174, v232
        v_mul_f32 v175, v175, v232
        v_mul_f32 v176, v176, v232
        v_mul_f32 v177, v177, v232
        v_mul_f32 v178, v178, v232
        v_mul_f32 v179, v179, v232
        v_mul_f32 v180, v180, v232
        v_mul_f32 v181, v181, v232
        v_mul_f32 v182, v182, v232
        v_mul_f32 v183, v183, v232
        v_mul_f32 v184, v184, v232
        v_mul_f32 v185, v185, v232
        v_mul_f32 v186, v186, v232
        v_mul_f32 v187, v187, v232
        v_mul_f32 v188, v188, v232
        v_mul_f32 v189, v189, v232
        v_mul_f32 v190, v190, v232
        v_mul_f32 v191, v191, v232
        v_mul_f32 v192, v192, v232
        v_mul_f32 v193, v193, v232
        v_mul_f32 v194, v194, v232
        v_mul_f32 v195, v195, v232
        v_mul_f32 v196, v196, v232
        v_mul_f32 v197, v197, v232
        v_mul_f32 v198, v198, v232
        v_mul_f32 v199, v199, v232
        // a row past the last token of the chunk is computed and not stored
        v_add_u32 v232, s21, v2
        v_cmp_gt_u32_e32 vcc_lo, s16, v232
        s_and_saveexec_b32 s33, vcc_lo
        s_cbranch_execz .Ldone
        v_mul_u32_u24 v228, 6144, v232
        v_add_u32 v228, s23, v228
        v_lshlrev_b32 v232, 4, v3
        v_add_u32 v228, v232, v228
        v_lshlrev_b32 v228, 2, v228
        // **The interleaving of the dimension axis is undone here and costs nothing.** A tile's
        // accumulator holds every second dimension, so a register is stored by itself rather
        // than four at a time — once for the whole wave, outside the tile loop.
        global_store_dword v228, v72, s[4:5] offset:0
        global_store_dword v228, v73, s[4:5] offset:8
        global_store_dword v228, v74, s[4:5] offset:16
        global_store_dword v228, v75, s[4:5] offset:24
        global_store_dword v228, v76, s[4:5] offset:32
        global_store_dword v228, v77, s[4:5] offset:40
        global_store_dword v228, v78, s[4:5] offset:48
        global_store_dword v228, v79, s[4:5] offset:56
        global_store_dword v228, v80, s[4:5] offset:4
        global_store_dword v228, v81, s[4:5] offset:12
        global_store_dword v228, v82, s[4:5] offset:20
        global_store_dword v228, v83, s[4:5] offset:28
        global_store_dword v228, v84, s[4:5] offset:36
        global_store_dword v228, v85, s[4:5] offset:44
        global_store_dword v228, v86, s[4:5] offset:52
        global_store_dword v228, v87, s[4:5] offset:60
        global_store_dword v228, v88, s[4:5] offset:128
        global_store_dword v228, v89, s[4:5] offset:136
        global_store_dword v228, v90, s[4:5] offset:144
        global_store_dword v228, v91, s[4:5] offset:152
        global_store_dword v228, v92, s[4:5] offset:160
        global_store_dword v228, v93, s[4:5] offset:168
        global_store_dword v228, v94, s[4:5] offset:176
        global_store_dword v228, v95, s[4:5] offset:184
        global_store_dword v228, v96, s[4:5] offset:132
        global_store_dword v228, v97, s[4:5] offset:140
        global_store_dword v228, v98, s[4:5] offset:148
        global_store_dword v228, v99, s[4:5] offset:156
        global_store_dword v228, v100, s[4:5] offset:164
        global_store_dword v228, v101, s[4:5] offset:172
        global_store_dword v228, v102, s[4:5] offset:180
        global_store_dword v228, v103, s[4:5] offset:188
        global_store_dword v228, v104, s[4:5] offset:256
        global_store_dword v228, v105, s[4:5] offset:264
        global_store_dword v228, v106, s[4:5] offset:272
        global_store_dword v228, v107, s[4:5] offset:280
        global_store_dword v228, v108, s[4:5] offset:288
        global_store_dword v228, v109, s[4:5] offset:296
        global_store_dword v228, v110, s[4:5] offset:304
        global_store_dword v228, v111, s[4:5] offset:312
        global_store_dword v228, v112, s[4:5] offset:260
        global_store_dword v228, v113, s[4:5] offset:268
        global_store_dword v228, v114, s[4:5] offset:276
        global_store_dword v228, v115, s[4:5] offset:284
        global_store_dword v228, v116, s[4:5] offset:292
        global_store_dword v228, v117, s[4:5] offset:300
        global_store_dword v228, v118, s[4:5] offset:308
        global_store_dword v228, v119, s[4:5] offset:316
        global_store_dword v228, v120, s[4:5] offset:384
        global_store_dword v228, v121, s[4:5] offset:392
        global_store_dword v228, v122, s[4:5] offset:400
        global_store_dword v228, v123, s[4:5] offset:408
        global_store_dword v228, v124, s[4:5] offset:416
        global_store_dword v228, v125, s[4:5] offset:424
        global_store_dword v228, v126, s[4:5] offset:432
        global_store_dword v228, v127, s[4:5] offset:440
        global_store_dword v228, v128, s[4:5] offset:388
        global_store_dword v228, v129, s[4:5] offset:396
        global_store_dword v228, v130, s[4:5] offset:404
        global_store_dword v228, v131, s[4:5] offset:412
        global_store_dword v228, v132, s[4:5] offset:420
        global_store_dword v228, v133, s[4:5] offset:428
        global_store_dword v228, v134, s[4:5] offset:436
        global_store_dword v228, v135, s[4:5] offset:444
        global_store_dword v228, v136, s[4:5] offset:512
        global_store_dword v228, v137, s[4:5] offset:520
        global_store_dword v228, v138, s[4:5] offset:528
        global_store_dword v228, v139, s[4:5] offset:536
        global_store_dword v228, v140, s[4:5] offset:544
        global_store_dword v228, v141, s[4:5] offset:552
        global_store_dword v228, v142, s[4:5] offset:560
        global_store_dword v228, v143, s[4:5] offset:568
        global_store_dword v228, v144, s[4:5] offset:516
        global_store_dword v228, v145, s[4:5] offset:524
        global_store_dword v228, v146, s[4:5] offset:532
        global_store_dword v228, v147, s[4:5] offset:540
        global_store_dword v228, v148, s[4:5] offset:548
        global_store_dword v228, v149, s[4:5] offset:556
        global_store_dword v228, v150, s[4:5] offset:564
        global_store_dword v228, v151, s[4:5] offset:572
        global_store_dword v228, v152, s[4:5] offset:640
        global_store_dword v228, v153, s[4:5] offset:648
        global_store_dword v228, v154, s[4:5] offset:656
        global_store_dword v228, v155, s[4:5] offset:664
        global_store_dword v228, v156, s[4:5] offset:672
        global_store_dword v228, v157, s[4:5] offset:680
        global_store_dword v228, v158, s[4:5] offset:688
        global_store_dword v228, v159, s[4:5] offset:696
        global_store_dword v228, v160, s[4:5] offset:644
        global_store_dword v228, v161, s[4:5] offset:652
        global_store_dword v228, v162, s[4:5] offset:660
        global_store_dword v228, v163, s[4:5] offset:668
        global_store_dword v228, v164, s[4:5] offset:676
        global_store_dword v228, v165, s[4:5] offset:684
        global_store_dword v228, v166, s[4:5] offset:692
        global_store_dword v228, v167, s[4:5] offset:700
        global_store_dword v228, v168, s[4:5] offset:768
        global_store_dword v228, v169, s[4:5] offset:776
        global_store_dword v228, v170, s[4:5] offset:784
        global_store_dword v228, v171, s[4:5] offset:792
        global_store_dword v228, v172, s[4:5] offset:800
        global_store_dword v228, v173, s[4:5] offset:808
        global_store_dword v228, v174, s[4:5] offset:816
        global_store_dword v228, v175, s[4:5] offset:824
        global_store_dword v228, v176, s[4:5] offset:772
        global_store_dword v228, v177, s[4:5] offset:780
        global_store_dword v228, v178, s[4:5] offset:788
        global_store_dword v228, v179, s[4:5] offset:796
        global_store_dword v228, v180, s[4:5] offset:804
        global_store_dword v228, v181, s[4:5] offset:812
        global_store_dword v228, v182, s[4:5] offset:820
        global_store_dword v228, v183, s[4:5] offset:828
        global_store_dword v228, v184, s[4:5] offset:896
        global_store_dword v228, v185, s[4:5] offset:904
        global_store_dword v228, v186, s[4:5] offset:912
        global_store_dword v228, v187, s[4:5] offset:920
        global_store_dword v228, v188, s[4:5] offset:928
        global_store_dword v228, v189, s[4:5] offset:936
        global_store_dword v228, v190, s[4:5] offset:944
        global_store_dword v228, v191, s[4:5] offset:952
        global_store_dword v228, v192, s[4:5] offset:900
        global_store_dword v228, v193, s[4:5] offset:908
        global_store_dword v228, v194, s[4:5] offset:916
        global_store_dword v228, v195, s[4:5] offset:924
        global_store_dword v228, v196, s[4:5] offset:932
        global_store_dword v228, v197, s[4:5] offset:940
        global_store_dword v228, v198, s[4:5] offset:948
        global_store_dword v228, v199, s[4:5] offset:956
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Ldone:
        s_mov_b32 exec_lo, s33
        s_endpgm
