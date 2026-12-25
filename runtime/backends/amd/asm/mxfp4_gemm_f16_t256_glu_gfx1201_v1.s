// =============================================================================
// File: mxfp4_gemm_f16_t256_glu_gfx1201_v1.s
// Description: gfx1201 MXFP4 gate and up products of a prompt pass on half-precision WMMA with the gated activation and its MXFP4 quantization as the epilogue: four waves multiply thirty-two features of the gate and the same thirty-two of the up projection over four sixty-four-token spans, each group of sixteen contraction values unpacked once and shared through the group segment, and every value then goes through SiluHalfMx's instructions in registers into the lane-major half-precision tile the down product reads.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_gemm_f16_t256_glu_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] tile, s[6:7] gate weights, s[8:9] activations, s10 steps, s11 features,
        // s12/s13 token-tile shift and mask, s24 the code scale, s25 the row-group shift,
        // s[30:31] up weights
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_load_dwordx2 s[30:31], s[0:1], 0x80
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 8
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 136
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 136, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        s_mul_i32 s20, s10, 8192
        // the magnitude field and the sign bit of both halves of a register
        s_mov_b32 s22, 0x0e000e00
        s_mov_b32 s23, 0x80008000
        // the first step's bases
        s_mov_b64 s[40:41], s[6:7]
        s_mov_b64 s[44:45], s[8:9]
        s_mov_b64 s[52:53], s[30:31]
        // every wave the same features; wave w the w-th sixty-four tokens of the group's
        v_mov_b32 v242, s17
        v_mul_u32_u24 v243, 64, v2
        v_add_u32 v243, s19, v243
        // this lane's half of every group: sixty-four bytes a half, after the scales; and
        // the wave's own group of each exchange, four bytes a group
        v_lshlrev_b32 v245, 6, v4
        v_lshlrev_b32 v247, 2, v2
        v_add_u32 v245, v247, v245
        // row tile 0: features 0..15 of the gate
        v_add_u32 v244, v242, v3
        v_lshrrev_b32 v246, s25, v244
        v_mul_lo_u32 v230, s18, v246
        v_and_b32 v246, s27, v244
        v_mul_u32_u24 v246, 136, v246
        v_add_u32 v230, v246, v230
        v_add_u32 v234, v245, v230
        // row tile 1: features 16..31 of the gate
        v_add_u32 v244, v242, v3
        v_add_u32 v244, 16, v244
        v_lshrrev_b32 v246, s25, v244
        v_mul_lo_u32 v231, s18, v246
        v_and_b32 v246, s27, v244
        v_mul_u32_u24 v246, 136, v246
        v_add_u32 v231, v246, v231
        v_add_u32 v235, v245, v231
        // row tile 2: features 0..15 of the up projection
        v_add_u32 v244, v242, v3
        v_lshrrev_b32 v246, s25, v244
        v_mul_lo_u32 v232, s18, v246
        v_and_b32 v246, s27, v244
        v_mul_u32_u24 v246, 136, v246
        v_add_u32 v232, v246, v232
        v_add_u32 v236, v245, v232
        // row tile 3: features 16..31 of the up projection
        v_add_u32 v244, v242, v3
        v_add_u32 v244, 16, v244
        v_lshrrev_b32 v246, s25, v244
        v_mul_lo_u32 v233, s18, v246
        v_and_b32 v246, s27, v244
        v_mul_u32_u24 v246, 136, v246
        v_add_u32 v233, v246, v233
        v_add_u32 v237, v245, v233
        // The activation tile is stored lane-major, as for the wide product.
        v_lshlrev_b32 v246, 4, v1
        v_lshrrev_b32 v247, 4, v243
        v_add_u32 v244, 0, v247
        v_mul_lo_u32 v238, s20, v244
        v_add_u32 v238, v246, v238
        v_add_u32 v244, 1, v247
        v_mul_lo_u32 v239, s20, v244
        v_add_u32 v239, v246, v239
        v_add_u32 v244, 2, v247
        v_mul_lo_u32 v240, s20, v244
        v_add_u32 v240, v246, v240
        v_add_u32 v244, 3, v247
        v_mul_lo_u32 v241, s20, v244
        v_add_u32 v241, v246, v241
        // Group segment addresses: a lane's sixteen bytes of an operand; the store adds the
        // wave's group of the exchange. The block of a wave's group is 2q + w / 2, whose
        // byte in the scale dword is 2q mod 4 + w / 2.
        v_lshlrev_b32 v249, 4, v1
        v_mul_u32_u24 v248, 2048, v2
        v_add_u32 v248, v249, v248
        v_lshrrev_b32 v250, 1, v2
        v_lshlrev_b32 v250, 3, v250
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
        // the first step's scales, its first two exchanges' codes and its first two groups
        global_load_dwordx2 v[208:209], v230, s[40:41]
        global_load_dwordx2 v[210:211], v231, s[40:41]
        global_load_dwordx2 v[212:213], v232, s[52:53]
        global_load_dwordx2 v[214:215], v233, s[52:53]
        global_load_dword v200, v234, s[40:41] offset:8
        global_load_dword v201, v235, s[40:41] offset:8
        global_load_dword v202, v236, s[52:53] offset:8
        global_load_dword v203, v237, s[52:53] offset:8
        global_load_dword v204, v234, s[40:41] offset:24
        global_load_dword v205, v235, s[40:41] offset:24
        global_load_dword v206, v236, s[52:53] offset:24
        global_load_dword v207, v237, s[52:53] offset:24
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:0
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:0
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:0
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:0
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:512
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:512
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:512
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:512
        s_wait_loadcnt 0x8
        // the first exchange's operands
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v208
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v200
        v_lshlrev_b32 v221, 12, v200
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v200
        v_lshlrev_b32 v223, 4, v200
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v200
        v_lshlrev_b32 v225, 8, v200
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v200
        v_and_b32 v227, s23, v200
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:0
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v210
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v201
        v_lshlrev_b32 v221, 12, v201
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v201
        v_lshlrev_b32 v223, 4, v201
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v201
        v_lshlrev_b32 v225, 8, v201
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v201
        v_and_b32 v227, s23, v201
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:512
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v212
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v202
        v_lshlrev_b32 v221, 12, v202
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v202
        v_lshlrev_b32 v223, 4, v202
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v202
        v_lshlrev_b32 v225, 8, v202
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v202
        v_and_b32 v227, s23, v202
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:1024
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v214
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v203
        v_lshlrev_b32 v221, 12, v203
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v203
        v_lshlrev_b32 v223, 4, v203
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v203
        v_lshlrev_b32 v225, 8, v203
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v203
        v_and_b32 v227, s23, v203
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:1536
        s_mov_b32 s21, 0
.Lsuperblock:
        // the next step's bases, or this step's again at the last: its loads stay inside
        s_wait_alu 0xfffe
        s_add_u32 s48, s21, 1
        s_cmp_lt_u32 s48, s10
        s_cselect_b32 s49, s26, 0
        s_cselect_b32 s50, 0x2000, 0
        s_add_u32 s42, s40, s49
        s_addc_u32 s43, s41, 0
        s_add_u32 s54, s52, s49
        s_addc_u32 s55, s53, 0
        s_add_u32 s46, s44, s50
        s_addc_u32 s47, s45, 0
        // exchange 0: groups 0..3
        // every wave's operands of this exchange are in the segment, and every wave is
        // done with the last one, whose half of the segment the next unpack writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[168:171], v249 offset:0
        ds_load_b128 v[172:175], v249 offset:512
        ds_load_b128 v[176:179], v249 offset:1024
        ds_load_b128 v[180:183], v249 offset:1536
        // the next exchange's operands, while this one's are read
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v208
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v204
        v_lshlrev_b32 v221, 12, v204
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v204
        v_lshlrev_b32 v223, 4, v204
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v204
        v_lshlrev_b32 v225, 8, v204
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v204
        v_and_b32 v227, s23, v204
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:8192
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v210
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v205
        v_lshlrev_b32 v221, 12, v205
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v205
        v_lshlrev_b32 v223, 4, v205
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v205
        v_lshlrev_b32 v225, 8, v205
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v205
        v_and_b32 v227, s23, v205
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:8704
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v212
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v206
        v_lshlrev_b32 v221, 12, v206
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v206
        v_lshlrev_b32 v223, 4, v206
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v206
        v_lshlrev_b32 v225, 8, v206
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v206
        v_and_b32 v227, s23, v206
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:9216
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v214
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v207
        v_lshlrev_b32 v221, 12, v207
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v207
        v_lshlrev_b32 v223, 4, v207
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v207
        v_lshlrev_b32 v225, 8, v207
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v207
        v_and_b32 v227, s23, v207
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:9728
        global_load_dword v200, v234, s[40:41] offset:40
        global_load_dword v201, v235, s[40:41] offset:40
        global_load_dword v202, v236, s[52:53] offset:40
        global_load_dword v203, v237, s[52:53] offset:40
        ds_load_b128 v[184:187], v249 offset:2048
        ds_load_b128 v[188:191], v249 offset:2560
        ds_load_b128 v[192:195], v249 offset:3072
        ds_load_b128 v[196:199], v249 offset:3584
        s_wait_loadcnt 0x8
        s_wait_dscnt 0x8
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:1024
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:1024
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:1024
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:1024
        ds_load_b128 v[168:171], v249 offset:4096
        ds_load_b128 v[172:175], v249 offset:4608
        ds_load_b128 v[176:179], v249 offset:5120
        ds_load_b128 v[180:183], v249 offset:5632
        s_wait_loadcnt 0x8
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:1536
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:1536
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:1536
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:1536
        ds_load_b128 v[184:187], v249 offset:6144
        ds_load_b128 v[188:191], v249 offset:6656
        ds_load_b128 v[192:195], v249 offset:7168
        ds_load_b128 v[196:199], v249 offset:7680
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:2048
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:2048
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:2048
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:2048
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:2560
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:2560
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:2560
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:2560
        // exchange 1: groups 4..7
        // every wave's operands of this exchange are in the segment, and every wave is
        // done with the last one, whose half of the segment the next unpack writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[168:171], v249 offset:8192
        ds_load_b128 v[172:175], v249 offset:8704
        ds_load_b128 v[176:179], v249 offset:9216
        ds_load_b128 v[180:183], v249 offset:9728
        // the next exchange's operands, while this one's are read
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v209
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v200
        v_lshlrev_b32 v221, 12, v200
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v200
        v_lshlrev_b32 v223, 4, v200
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v200
        v_lshlrev_b32 v225, 8, v200
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v200
        v_and_b32 v227, s23, v200
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:0
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v211
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v201
        v_lshlrev_b32 v221, 12, v201
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v201
        v_lshlrev_b32 v223, 4, v201
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v201
        v_lshlrev_b32 v225, 8, v201
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v201
        v_and_b32 v227, s23, v201
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:512
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v213
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v202
        v_lshlrev_b32 v221, 12, v202
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v202
        v_lshlrev_b32 v223, 4, v202
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v202
        v_lshlrev_b32 v225, 8, v202
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v202
        v_and_b32 v227, s23, v202
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:1024
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v215
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v203
        v_lshlrev_b32 v221, 12, v203
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v203
        v_lshlrev_b32 v223, 4, v203
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v203
        v_lshlrev_b32 v225, 8, v203
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v203
        v_and_b32 v227, s23, v203
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:1536
        global_load_dword v204, v234, s[40:41] offset:56
        global_load_dword v205, v235, s[40:41] offset:56
        global_load_dword v206, v236, s[52:53] offset:56
        global_load_dword v207, v237, s[52:53] offset:56
        ds_load_b128 v[184:187], v249 offset:10240
        ds_load_b128 v[188:191], v249 offset:10752
        ds_load_b128 v[192:195], v249 offset:11264
        ds_load_b128 v[196:199], v249 offset:11776
        s_wait_loadcnt 0x8
        s_wait_dscnt 0x8
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:3072
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:3072
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:3072
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:3072
        ds_load_b128 v[168:171], v249 offset:12288
        ds_load_b128 v[172:175], v249 offset:12800
        ds_load_b128 v[176:179], v249 offset:13312
        ds_load_b128 v[180:183], v249 offset:13824
        s_wait_loadcnt 0x8
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:3584
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:3584
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:3584
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:3584
        ds_load_b128 v[184:187], v249 offset:14336
        ds_load_b128 v[188:191], v249 offset:14848
        ds_load_b128 v[192:195], v249 offset:15360
        ds_load_b128 v[196:199], v249 offset:15872
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:4096
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:4096
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:4096
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:4096
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:4608
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:4608
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:4608
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:4608
        // exchange 2: groups 8..11
        // every wave's operands of this exchange are in the segment, and every wave is
        // done with the last one, whose half of the segment the next unpack writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[168:171], v249 offset:0
        ds_load_b128 v[172:175], v249 offset:512
        ds_load_b128 v[176:179], v249 offset:1024
        ds_load_b128 v[180:183], v249 offset:1536
        // the next exchange's operands, while this one's are read
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v209
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v204
        v_lshlrev_b32 v221, 12, v204
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v204
        v_lshlrev_b32 v223, 4, v204
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v204
        v_lshlrev_b32 v225, 8, v204
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v204
        v_and_b32 v227, s23, v204
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:8192
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v211
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v205
        v_lshlrev_b32 v221, 12, v205
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v205
        v_lshlrev_b32 v223, 4, v205
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v205
        v_lshlrev_b32 v225, 8, v205
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v205
        v_and_b32 v227, s23, v205
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:8704
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v213
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v206
        v_lshlrev_b32 v221, 12, v206
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v206
        v_lshlrev_b32 v223, 4, v206
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v206
        v_lshlrev_b32 v225, 8, v206
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v206
        v_and_b32 v227, s23, v206
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:9216
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v215
        v_bfe_u32 v229, v229, 16, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v207
        v_lshlrev_b32 v221, 12, v207
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v207
        v_lshlrev_b32 v223, 4, v207
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v207
        v_lshlrev_b32 v225, 8, v207
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v207
        v_and_b32 v227, s23, v207
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:9728
        // the next step's scales, the step's own all read
        global_load_dwordx2 v[208:209], v230, s[42:43]
        global_load_dwordx2 v[210:211], v231, s[42:43]
        global_load_dwordx2 v[212:213], v232, s[54:55]
        global_load_dwordx2 v[214:215], v233, s[54:55]
        global_load_dword v200, v234, s[42:43] offset:8
        global_load_dword v201, v235, s[42:43] offset:8
        global_load_dword v202, v236, s[54:55] offset:8
        global_load_dword v203, v237, s[54:55] offset:8
        ds_load_b128 v[184:187], v249 offset:2048
        ds_load_b128 v[188:191], v249 offset:2560
        ds_load_b128 v[192:195], v249 offset:3072
        ds_load_b128 v[196:199], v249 offset:3584
        s_wait_loadcnt 0xc
        s_wait_dscnt 0x8
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:5120
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:5120
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:5120
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:5120
        ds_load_b128 v[168:171], v249 offset:4096
        ds_load_b128 v[172:175], v249 offset:4608
        ds_load_b128 v[176:179], v249 offset:5120
        ds_load_b128 v[180:183], v249 offset:5632
        s_wait_loadcnt 0xc
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:5632
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:5632
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:5632
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:5632
        ds_load_b128 v[184:187], v249 offset:6144
        ds_load_b128 v[188:191], v249 offset:6656
        ds_load_b128 v[192:195], v249 offset:7168
        ds_load_b128 v[196:199], v249 offset:7680
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:6144
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:6144
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:6144
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:6144
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:6656
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:6656
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:6656
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:6656
        // exchange 3: groups 12..15
        // every wave's operands of this exchange are in the segment, and every wave is
        // done with the last one, whose half of the segment the next unpack writes
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        ds_load_b128 v[168:171], v249 offset:8192
        ds_load_b128 v[172:175], v249 offset:8704
        ds_load_b128 v[176:179], v249 offset:9216
        ds_load_b128 v[180:183], v249 offset:9728
        // the next exchange's operands, while this one's are read
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v208
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v200
        v_lshlrev_b32 v221, 12, v200
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v200
        v_lshlrev_b32 v223, 4, v200
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v200
        v_lshlrev_b32 v225, 8, v200
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v200
        v_and_b32 v227, s23, v200
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:0
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v210
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v201
        v_lshlrev_b32 v221, 12, v201
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v201
        v_lshlrev_b32 v223, 4, v201
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v201
        v_lshlrev_b32 v225, 8, v201
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v201
        v_and_b32 v227, s23, v201
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:512
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v212
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v202
        v_lshlrev_b32 v221, 12, v202
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v202
        v_lshlrev_b32 v223, 4, v202
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v202
        v_lshlrev_b32 v225, 8, v202
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v202
        v_and_b32 v227, s23, v202
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:1024
        // the wave's group's block scale, 2^(e-127) times 2^14 in half precision
        v_lshrrev_b32 v229, v250, v214
        v_bfe_u32 v229, v229, 0, 8
        v_lshlrev_b32 v229, 23, v229
        v_mul_f32 v229, s24, v229
        v_cvt_f16_f32 v228, v229
        v_lshlrev_b32 v220, 9, v203
        v_lshlrev_b32 v221, 12, v203
        v_and_b32 v221, s23, v221
        v_and_or_b32 v216, v220, s22, v221
        v_lshlrev_b32 v222, 1, v203
        v_lshlrev_b32 v223, 4, v203
        v_and_b32 v223, s23, v223
        v_and_or_b32 v217, v222, s22, v223
        v_lshlrev_b32 v224, 5, v203
        v_lshlrev_b32 v225, 8, v203
        v_and_b32 v225, s23, v225
        v_and_or_b32 v218, v224, s22, v225
        v_lshrrev_b32 v226, 3, v203
        v_and_b32 v227, s23, v203
        v_and_or_b32 v219, v226, s22, v227
        v_pk_mul_f16 v216, v216, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v217, v217, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v218, v218, v228 op_sel_hi:[1,0]
        v_pk_mul_f16 v219, v219, v228 op_sel_hi:[1,0]
        ds_store_b128 v248, v[216:219] offset:1536
        global_load_dword v204, v234, s[42:43] offset:24
        global_load_dword v205, v235, s[42:43] offset:24
        global_load_dword v206, v236, s[54:55] offset:24
        global_load_dword v207, v237, s[54:55] offset:24
        ds_load_b128 v[184:187], v249 offset:10240
        ds_load_b128 v[188:191], v249 offset:10752
        ds_load_b128 v[192:195], v249 offset:11264
        ds_load_b128 v[196:199], v249 offset:11776
        s_wait_loadcnt 0x8
        s_wait_dscnt 0x8
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[44:45] offset:7168
        global_load_dwordx4 v[140:143], v239, s[44:45] offset:7168
        global_load_dwordx4 v[144:147], v240, s[44:45] offset:7168
        global_load_dwordx4 v[148:151], v241, s[44:45] offset:7168
        ds_load_b128 v[168:171], v249 offset:12288
        ds_load_b128 v[172:175], v249 offset:12800
        ds_load_b128 v[176:179], v249 offset:13312
        ds_load_b128 v[180:183], v249 offset:13824
        s_wait_loadcnt 0x8
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[44:45] offset:7680
        global_load_dwordx4 v[156:159], v239, s[44:45] offset:7680
        global_load_dwordx4 v[160:163], v240, s[44:45] offset:7680
        global_load_dwordx4 v[164:167], v241, s[44:45] offset:7680
        ds_load_b128 v[184:187], v249 offset:14336
        ds_load_b128 v[188:191], v249 offset:14848
        ds_load_b128 v[192:195], v249 offset:15360
        ds_load_b128 v[196:199], v249 offset:15872
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x4
        v_wmma_f32_16x16x16_f16 v[8:15], v[168:171], v[136:139], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[168:171], v[140:143], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[168:171], v[144:147], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[168:171], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[172:175], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[172:175], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[172:175], v[144:147], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[172:175], v[148:151], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[176:179], v[136:139], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[176:179], v[140:143], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[176:179], v[144:147], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[176:179], v[148:151], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[180:183], v[136:139], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[180:183], v[140:143], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[180:183], v[144:147], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[180:183], v[148:151], v[128:135]
        global_load_dwordx4 v[136:139], v238, s[46:47] offset:0
        global_load_dwordx4 v[140:143], v239, s[46:47] offset:0
        global_load_dwordx4 v[144:147], v240, s[46:47] offset:0
        global_load_dwordx4 v[148:151], v241, s[46:47] offset:0
        s_wait_loadcnt 0x4
        s_wait_dscnt 0x0
        v_wmma_f32_16x16x16_f16 v[8:15], v[184:187], v[152:155], v[8:15]
        v_wmma_f32_16x16x16_f16 v[16:23], v[184:187], v[156:159], v[16:23]
        v_wmma_f32_16x16x16_f16 v[24:31], v[184:187], v[160:163], v[24:31]
        v_wmma_f32_16x16x16_f16 v[32:39], v[184:187], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[188:191], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[188:191], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[188:191], v[160:163], v[56:63]
        v_wmma_f32_16x16x16_f16 v[64:71], v[188:191], v[164:167], v[64:71]
        v_wmma_f32_16x16x16_f16 v[72:79], v[192:195], v[152:155], v[72:79]
        v_wmma_f32_16x16x16_f16 v[80:87], v[192:195], v[156:159], v[80:87]
        v_wmma_f32_16x16x16_f16 v[88:95], v[192:195], v[160:163], v[88:95]
        v_wmma_f32_16x16x16_f16 v[96:103], v[192:195], v[164:167], v[96:103]
        v_wmma_f32_16x16x16_f16 v[104:111], v[196:199], v[152:155], v[104:111]
        v_wmma_f32_16x16x16_f16 v[112:119], v[196:199], v[156:159], v[112:119]
        v_wmma_f32_16x16x16_f16 v[120:127], v[196:199], v[160:163], v[120:127]
        v_wmma_f32_16x16x16_f16 v[128:135], v[196:199], v[164:167], v[128:135]
        global_load_dwordx4 v[152:155], v238, s[46:47] offset:512
        global_load_dwordx4 v[156:159], v239, s[46:47] offset:512
        global_load_dwordx4 v[160:163], v240, s[46:47] offset:512
        global_load_dwordx4 v[164:167], v241, s[46:47] offset:512
        s_mov_b64 s[40:41], s[42:43]
        s_mov_b64 s[44:45], s[46:47]
        s_mov_b64 s[52:53], s[54:55]
        s_add_u32 s21, s21, 1
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the loads the last step issued for a step that is not there
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // **The gated activation of every value, then its block quantization**, token tile
        // by token tile: v[x] the gate value of feature 8h + i of row tile r (x = 16 r' + i
        // over the two gate tiles), its up value beside it, the tile's halves at the end.
        s_mov_b32 s21, 0x80000000
        s_mov_b32 s56, 0x76543210
        s_mov_b32 s57, 0xfedcba98
        // the lane's slot in the tile: 16 (t mod 16) + 256 h past its group of features
        v_lshlrev_b32 v244, 4, v3
        v_lshlrev_b32 v245, 8, v4
        v_add_u32 v244, v244, v245
        // and the group's two sets of sixteen features: (feature / 16) * 512
        v_lshlrev_b32 v245, 5, v242
        v_add_u32 v244, v244, v245
        // the bytes of one group of sixteen tokens: features * 32
        s_lshl_b32 s58, s11, 5
        // token tile 0
        v_mul_f32 v152, v8, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v136, v8, v72
        v_mul_f32 v136, v136, v152
        v_mul_f32 v152, v9, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v137, v9, v73
        v_mul_f32 v137, v137, v152
        v_mul_f32 v152, v10, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v138, v10, v74
        v_mul_f32 v138, v138, v152
        v_mul_f32 v152, v11, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v139, v11, v75
        v_mul_f32 v139, v139, v152
        v_mul_f32 v152, v12, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v140, v12, v76
        v_mul_f32 v140, v140, v152
        v_mul_f32 v152, v13, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v141, v13, v77
        v_mul_f32 v141, v141, v152
        v_mul_f32 v152, v14, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v142, v14, v78
        v_mul_f32 v142, v142, v152
        v_mul_f32 v152, v15, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v143, v15, v79
        v_mul_f32 v143, v143, v152
        v_mul_f32 v152, v40, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v144, v40, v104
        v_mul_f32 v144, v144, v152
        v_mul_f32 v152, v41, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v145, v41, v105
        v_mul_f32 v145, v145, v152
        v_mul_f32 v152, v42, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v146, v42, v106
        v_mul_f32 v146, v146, v152
        v_mul_f32 v152, v43, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v147, v43, v107
        v_mul_f32 v147, v147, v152
        v_mul_f32 v152, v44, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v148, v44, v108
        v_mul_f32 v148, v148, v152
        v_mul_f32 v152, v45, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v149, v45, v109
        v_mul_f32 v149, v149, v152
        v_mul_f32 v152, v46, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v150, v46, v110
        v_mul_f32 v150, v150, v152
        v_mul_f32 v152, v47, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v151, v47, v111
        v_mul_f32 v151, v151, v152
        // the conversion's narrowing, and the half widened back, exactly
        v_cvt_f16_f32 v152, v136
        v_cvt_f32_f16 v136, v152
        v_cvt_f16_f32 v152, v137
        v_cvt_f32_f16 v137, v152
        v_cvt_f16_f32 v152, v138
        v_cvt_f32_f16 v138, v152
        v_cvt_f16_f32 v152, v139
        v_cvt_f32_f16 v139, v152
        v_cvt_f16_f32 v152, v140
        v_cvt_f32_f16 v140, v152
        v_cvt_f16_f32 v152, v141
        v_cvt_f32_f16 v141, v152
        v_cvt_f16_f32 v152, v142
        v_cvt_f32_f16 v142, v152
        v_cvt_f16_f32 v152, v143
        v_cvt_f32_f16 v143, v152
        v_cvt_f16_f32 v152, v144
        v_cvt_f32_f16 v144, v152
        v_cvt_f16_f32 v152, v145
        v_cvt_f32_f16 v145, v152
        v_cvt_f16_f32 v152, v146
        v_cvt_f32_f16 v146, v152
        v_cvt_f16_f32 v152, v147
        v_cvt_f32_f16 v147, v152
        v_cvt_f16_f32 v152, v148
        v_cvt_f32_f16 v148, v152
        v_cvt_f16_f32 v152, v149
        v_cvt_f32_f16 v149, v152
        v_cvt_f16_f32 v152, v150
        v_cvt_f32_f16 v150, v152
        v_cvt_f16_f32 v152, v151
        v_cvt_f32_f16 v151, v152
        // amax over the block: this lane's sixteen, then the other half's lane
        v_mov_b32 v153, 0
        v_maximum_f32 v153, |v136|, v153
        v_maximum_f32 v153, |v137|, v153
        v_maximum_f32 v153, |v138|, v153
        v_maximum_f32 v153, |v139|, v153
        v_maximum_f32 v153, |v140|, v153
        v_maximum_f32 v153, |v141|, v153
        v_maximum_f32 v153, |v142|, v153
        v_maximum_f32 v153, |v143|, v153
        v_maximum_f32 v153, |v144|, v153
        v_maximum_f32 v153, |v145|, v153
        v_maximum_f32 v153, |v146|, v153
        v_maximum_f32 v153, |v147|, v153
        v_maximum_f32 v153, |v148|, v153
        v_maximum_f32 v153, |v149|, v153
        v_maximum_f32 v153, |v150|, v153
        v_maximum_f32 v153, |v151|, v153
        v_permlanex16_b32 v154, v153, s56, s57
        v_maximum_f32 v153, v153, v154
        v_add_u32 v153, 0x200000, v153
        v_bfe_u32 v153, v153, 23, 8
        v_subrev_nc_u32 v153, 129, v153
        v_max_i32 v153, 0xffffff81, v153
        v_add_u32 v155, 127, v153
        v_lshlrev_b32 v155, 23, v155
        v_sub_nc_u32 v156, 127, v153
        v_lshlrev_b32 v156, 23, v156
        v_mul_f32 v157, v156, |v136|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        s_wait_alu 0xfffe
        v_and_b32 v161, s21, v136
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v136, v160, v161
        v_mul_f32 v157, v156, |v137|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v137
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v137, v160, v161
        v_mul_f32 v157, v156, |v138|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v138
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v138, v160, v161
        v_mul_f32 v157, v156, |v139|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v139
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v139, v160, v161
        v_mul_f32 v157, v156, |v140|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v140
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v140, v160, v161
        v_mul_f32 v157, v156, |v141|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v141
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v141, v160, v161
        v_mul_f32 v157, v156, |v142|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v142
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v142, v160, v161
        v_mul_f32 v157, v156, |v143|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v143
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v143, v160, v161
        v_mul_f32 v157, v156, |v144|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v144
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v144, v160, v161
        v_mul_f32 v157, v156, |v145|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v145
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v145, v160, v161
        v_mul_f32 v157, v156, |v146|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v146
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v146, v160, v161
        v_mul_f32 v157, v156, |v147|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v147
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v147, v160, v161
        v_mul_f32 v157, v156, |v148|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v148
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v148, v160, v161
        v_mul_f32 v157, v156, |v149|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v149
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v149, v160, v161
        v_mul_f32 v157, v156, |v150|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v150
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v150, v160, v161
        v_mul_f32 v157, v156, |v151|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v151
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v151, v160, v161
        // narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7
        v_cvt_pk_rtz_f16_f32 v162, v136, v138
        v_cvt_pk_rtz_f16_f32 v163, v137, v139
        v_cvt_pk_rtz_f16_f32 v164, v140, v142
        v_cvt_pk_rtz_f16_f32 v165, v141, v143
        v_cvt_pk_rtz_f16_f32 v166, v144, v146
        v_cvt_pk_rtz_f16_f32 v167, v145, v147
        v_cvt_pk_rtz_f16_f32 v168, v148, v150
        v_cvt_pk_rtz_f16_f32 v169, v149, v151
        // the token tile's group of sixteen tokens: (tbase / 16 + tile) * features * 32
        v_lshrrev_b32 v170, 4, v243
        v_mul_lo_u32 v170, s58, v170
        v_add_u32 v170, v244, v170
        global_store_dwordx4 v170, v[162:165], s[4:5]
        global_store_dwordx4 v170, v[166:169], s[4:5] offset:512
        // token tile 1
        v_mul_f32 v152, v16, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v136, v16, v80
        v_mul_f32 v136, v136, v152
        v_mul_f32 v152, v17, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v137, v17, v81
        v_mul_f32 v137, v137, v152
        v_mul_f32 v152, v18, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v138, v18, v82
        v_mul_f32 v138, v138, v152
        v_mul_f32 v152, v19, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v139, v19, v83
        v_mul_f32 v139, v139, v152
        v_mul_f32 v152, v20, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v140, v20, v84
        v_mul_f32 v140, v140, v152
        v_mul_f32 v152, v21, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v141, v21, v85
        v_mul_f32 v141, v141, v152
        v_mul_f32 v152, v22, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v142, v22, v86
        v_mul_f32 v142, v142, v152
        v_mul_f32 v152, v23, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v143, v23, v87
        v_mul_f32 v143, v143, v152
        v_mul_f32 v152, v48, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v144, v48, v112
        v_mul_f32 v144, v144, v152
        v_mul_f32 v152, v49, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v145, v49, v113
        v_mul_f32 v145, v145, v152
        v_mul_f32 v152, v50, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v146, v50, v114
        v_mul_f32 v146, v146, v152
        v_mul_f32 v152, v51, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v147, v51, v115
        v_mul_f32 v147, v147, v152
        v_mul_f32 v152, v52, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v148, v52, v116
        v_mul_f32 v148, v148, v152
        v_mul_f32 v152, v53, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v149, v53, v117
        v_mul_f32 v149, v149, v152
        v_mul_f32 v152, v54, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v150, v54, v118
        v_mul_f32 v150, v150, v152
        v_mul_f32 v152, v55, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v151, v55, v119
        v_mul_f32 v151, v151, v152
        // the conversion's narrowing, and the half widened back, exactly
        v_cvt_f16_f32 v152, v136
        v_cvt_f32_f16 v136, v152
        v_cvt_f16_f32 v152, v137
        v_cvt_f32_f16 v137, v152
        v_cvt_f16_f32 v152, v138
        v_cvt_f32_f16 v138, v152
        v_cvt_f16_f32 v152, v139
        v_cvt_f32_f16 v139, v152
        v_cvt_f16_f32 v152, v140
        v_cvt_f32_f16 v140, v152
        v_cvt_f16_f32 v152, v141
        v_cvt_f32_f16 v141, v152
        v_cvt_f16_f32 v152, v142
        v_cvt_f32_f16 v142, v152
        v_cvt_f16_f32 v152, v143
        v_cvt_f32_f16 v143, v152
        v_cvt_f16_f32 v152, v144
        v_cvt_f32_f16 v144, v152
        v_cvt_f16_f32 v152, v145
        v_cvt_f32_f16 v145, v152
        v_cvt_f16_f32 v152, v146
        v_cvt_f32_f16 v146, v152
        v_cvt_f16_f32 v152, v147
        v_cvt_f32_f16 v147, v152
        v_cvt_f16_f32 v152, v148
        v_cvt_f32_f16 v148, v152
        v_cvt_f16_f32 v152, v149
        v_cvt_f32_f16 v149, v152
        v_cvt_f16_f32 v152, v150
        v_cvt_f32_f16 v150, v152
        v_cvt_f16_f32 v152, v151
        v_cvt_f32_f16 v151, v152
        // amax over the block: this lane's sixteen, then the other half's lane
        v_mov_b32 v153, 0
        v_maximum_f32 v153, |v136|, v153
        v_maximum_f32 v153, |v137|, v153
        v_maximum_f32 v153, |v138|, v153
        v_maximum_f32 v153, |v139|, v153
        v_maximum_f32 v153, |v140|, v153
        v_maximum_f32 v153, |v141|, v153
        v_maximum_f32 v153, |v142|, v153
        v_maximum_f32 v153, |v143|, v153
        v_maximum_f32 v153, |v144|, v153
        v_maximum_f32 v153, |v145|, v153
        v_maximum_f32 v153, |v146|, v153
        v_maximum_f32 v153, |v147|, v153
        v_maximum_f32 v153, |v148|, v153
        v_maximum_f32 v153, |v149|, v153
        v_maximum_f32 v153, |v150|, v153
        v_maximum_f32 v153, |v151|, v153
        v_permlanex16_b32 v154, v153, s56, s57
        v_maximum_f32 v153, v153, v154
        v_add_u32 v153, 0x200000, v153
        v_bfe_u32 v153, v153, 23, 8
        v_subrev_nc_u32 v153, 129, v153
        v_max_i32 v153, 0xffffff81, v153
        v_add_u32 v155, 127, v153
        v_lshlrev_b32 v155, 23, v155
        v_sub_nc_u32 v156, 127, v153
        v_lshlrev_b32 v156, 23, v156
        v_mul_f32 v157, v156, |v136|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v136
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v136, v160, v161
        v_mul_f32 v157, v156, |v137|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v137
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v137, v160, v161
        v_mul_f32 v157, v156, |v138|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v138
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v138, v160, v161
        v_mul_f32 v157, v156, |v139|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v139
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v139, v160, v161
        v_mul_f32 v157, v156, |v140|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v140
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v140, v160, v161
        v_mul_f32 v157, v156, |v141|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v141
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v141, v160, v161
        v_mul_f32 v157, v156, |v142|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v142
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v142, v160, v161
        v_mul_f32 v157, v156, |v143|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v143
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v143, v160, v161
        v_mul_f32 v157, v156, |v144|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v144
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v144, v160, v161
        v_mul_f32 v157, v156, |v145|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v145
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v145, v160, v161
        v_mul_f32 v157, v156, |v146|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v146
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v146, v160, v161
        v_mul_f32 v157, v156, |v147|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v147
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v147, v160, v161
        v_mul_f32 v157, v156, |v148|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v148
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v148, v160, v161
        v_mul_f32 v157, v156, |v149|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v149
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v149, v160, v161
        v_mul_f32 v157, v156, |v150|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v150
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v150, v160, v161
        v_mul_f32 v157, v156, |v151|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v151
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v151, v160, v161
        // narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7
        v_cvt_pk_rtz_f16_f32 v162, v136, v138
        v_cvt_pk_rtz_f16_f32 v163, v137, v139
        v_cvt_pk_rtz_f16_f32 v164, v140, v142
        v_cvt_pk_rtz_f16_f32 v165, v141, v143
        v_cvt_pk_rtz_f16_f32 v166, v144, v146
        v_cvt_pk_rtz_f16_f32 v167, v145, v147
        v_cvt_pk_rtz_f16_f32 v168, v148, v150
        v_cvt_pk_rtz_f16_f32 v169, v149, v151
        // the token tile's group of sixteen tokens: (tbase / 16 + tile) * features * 32
        v_lshrrev_b32 v170, 4, v243
        v_add_u32 v170, 1, v170
        v_mul_lo_u32 v170, s58, v170
        v_add_u32 v170, v244, v170
        global_store_dwordx4 v170, v[162:165], s[4:5]
        global_store_dwordx4 v170, v[166:169], s[4:5] offset:512
        // token tile 2
        v_mul_f32 v152, v24, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v136, v24, v88
        v_mul_f32 v136, v136, v152
        v_mul_f32 v152, v25, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v137, v25, v89
        v_mul_f32 v137, v137, v152
        v_mul_f32 v152, v26, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v138, v26, v90
        v_mul_f32 v138, v138, v152
        v_mul_f32 v152, v27, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v139, v27, v91
        v_mul_f32 v139, v139, v152
        v_mul_f32 v152, v28, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v140, v28, v92
        v_mul_f32 v140, v140, v152
        v_mul_f32 v152, v29, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v141, v29, v93
        v_mul_f32 v141, v141, v152
        v_mul_f32 v152, v30, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v142, v30, v94
        v_mul_f32 v142, v142, v152
        v_mul_f32 v152, v31, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v143, v31, v95
        v_mul_f32 v143, v143, v152
        v_mul_f32 v152, v56, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v144, v56, v120
        v_mul_f32 v144, v144, v152
        v_mul_f32 v152, v57, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v145, v57, v121
        v_mul_f32 v145, v145, v152
        v_mul_f32 v152, v58, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v146, v58, v122
        v_mul_f32 v146, v146, v152
        v_mul_f32 v152, v59, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v147, v59, v123
        v_mul_f32 v147, v147, v152
        v_mul_f32 v152, v60, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v148, v60, v124
        v_mul_f32 v148, v148, v152
        v_mul_f32 v152, v61, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v149, v61, v125
        v_mul_f32 v149, v149, v152
        v_mul_f32 v152, v62, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v150, v62, v126
        v_mul_f32 v150, v150, v152
        v_mul_f32 v152, v63, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v151, v63, v127
        v_mul_f32 v151, v151, v152
        // the conversion's narrowing, and the half widened back, exactly
        v_cvt_f16_f32 v152, v136
        v_cvt_f32_f16 v136, v152
        v_cvt_f16_f32 v152, v137
        v_cvt_f32_f16 v137, v152
        v_cvt_f16_f32 v152, v138
        v_cvt_f32_f16 v138, v152
        v_cvt_f16_f32 v152, v139
        v_cvt_f32_f16 v139, v152
        v_cvt_f16_f32 v152, v140
        v_cvt_f32_f16 v140, v152
        v_cvt_f16_f32 v152, v141
        v_cvt_f32_f16 v141, v152
        v_cvt_f16_f32 v152, v142
        v_cvt_f32_f16 v142, v152
        v_cvt_f16_f32 v152, v143
        v_cvt_f32_f16 v143, v152
        v_cvt_f16_f32 v152, v144
        v_cvt_f32_f16 v144, v152
        v_cvt_f16_f32 v152, v145
        v_cvt_f32_f16 v145, v152
        v_cvt_f16_f32 v152, v146
        v_cvt_f32_f16 v146, v152
        v_cvt_f16_f32 v152, v147
        v_cvt_f32_f16 v147, v152
        v_cvt_f16_f32 v152, v148
        v_cvt_f32_f16 v148, v152
        v_cvt_f16_f32 v152, v149
        v_cvt_f32_f16 v149, v152
        v_cvt_f16_f32 v152, v150
        v_cvt_f32_f16 v150, v152
        v_cvt_f16_f32 v152, v151
        v_cvt_f32_f16 v151, v152
        // amax over the block: this lane's sixteen, then the other half's lane
        v_mov_b32 v153, 0
        v_maximum_f32 v153, |v136|, v153
        v_maximum_f32 v153, |v137|, v153
        v_maximum_f32 v153, |v138|, v153
        v_maximum_f32 v153, |v139|, v153
        v_maximum_f32 v153, |v140|, v153
        v_maximum_f32 v153, |v141|, v153
        v_maximum_f32 v153, |v142|, v153
        v_maximum_f32 v153, |v143|, v153
        v_maximum_f32 v153, |v144|, v153
        v_maximum_f32 v153, |v145|, v153
        v_maximum_f32 v153, |v146|, v153
        v_maximum_f32 v153, |v147|, v153
        v_maximum_f32 v153, |v148|, v153
        v_maximum_f32 v153, |v149|, v153
        v_maximum_f32 v153, |v150|, v153
        v_maximum_f32 v153, |v151|, v153
        v_permlanex16_b32 v154, v153, s56, s57
        v_maximum_f32 v153, v153, v154
        v_add_u32 v153, 0x200000, v153
        v_bfe_u32 v153, v153, 23, 8
        v_subrev_nc_u32 v153, 129, v153
        v_max_i32 v153, 0xffffff81, v153
        v_add_u32 v155, 127, v153
        v_lshlrev_b32 v155, 23, v155
        v_sub_nc_u32 v156, 127, v153
        v_lshlrev_b32 v156, 23, v156
        v_mul_f32 v157, v156, |v136|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v136
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v136, v160, v161
        v_mul_f32 v157, v156, |v137|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v137
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v137, v160, v161
        v_mul_f32 v157, v156, |v138|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v138
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v138, v160, v161
        v_mul_f32 v157, v156, |v139|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v139
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v139, v160, v161
        v_mul_f32 v157, v156, |v140|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v140
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v140, v160, v161
        v_mul_f32 v157, v156, |v141|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v141
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v141, v160, v161
        v_mul_f32 v157, v156, |v142|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v142
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v142, v160, v161
        v_mul_f32 v157, v156, |v143|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v143
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v143, v160, v161
        v_mul_f32 v157, v156, |v144|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v144
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v144, v160, v161
        v_mul_f32 v157, v156, |v145|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v145
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v145, v160, v161
        v_mul_f32 v157, v156, |v146|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v146
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v146, v160, v161
        v_mul_f32 v157, v156, |v147|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v147
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v147, v160, v161
        v_mul_f32 v157, v156, |v148|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v148
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v148, v160, v161
        v_mul_f32 v157, v156, |v149|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v149
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v149, v160, v161
        v_mul_f32 v157, v156, |v150|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v150
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v150, v160, v161
        v_mul_f32 v157, v156, |v151|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v151
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v151, v160, v161
        // narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7
        v_cvt_pk_rtz_f16_f32 v162, v136, v138
        v_cvt_pk_rtz_f16_f32 v163, v137, v139
        v_cvt_pk_rtz_f16_f32 v164, v140, v142
        v_cvt_pk_rtz_f16_f32 v165, v141, v143
        v_cvt_pk_rtz_f16_f32 v166, v144, v146
        v_cvt_pk_rtz_f16_f32 v167, v145, v147
        v_cvt_pk_rtz_f16_f32 v168, v148, v150
        v_cvt_pk_rtz_f16_f32 v169, v149, v151
        // the token tile's group of sixteen tokens: (tbase / 16 + tile) * features * 32
        v_lshrrev_b32 v170, 4, v243
        v_add_u32 v170, 2, v170
        v_mul_lo_u32 v170, s58, v170
        v_add_u32 v170, v244, v170
        global_store_dwordx4 v170, v[162:165], s[4:5]
        global_store_dwordx4 v170, v[166:169], s[4:5] offset:512
        // token tile 3
        v_mul_f32 v152, v32, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v136, v32, v96
        v_mul_f32 v136, v136, v152
        v_mul_f32 v152, v33, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v137, v33, v97
        v_mul_f32 v137, v137, v152
        v_mul_f32 v152, v34, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v138, v34, v98
        v_mul_f32 v138, v138, v152
        v_mul_f32 v152, v35, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v139, v35, v99
        v_mul_f32 v139, v139, v152
        v_mul_f32 v152, v36, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v140, v36, v100
        v_mul_f32 v140, v140, v152
        v_mul_f32 v152, v37, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v141, v37, v101
        v_mul_f32 v141, v141, v152
        v_mul_f32 v152, v38, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v142, v38, v102
        v_mul_f32 v142, v142, v152
        v_mul_f32 v152, v39, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v143, v39, v103
        v_mul_f32 v143, v143, v152
        v_mul_f32 v152, v64, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v144, v64, v128
        v_mul_f32 v144, v144, v152
        v_mul_f32 v152, v65, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v145, v65, v129
        v_mul_f32 v145, v145, v152
        v_mul_f32 v152, v66, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v146, v66, v130
        v_mul_f32 v146, v146, v152
        v_mul_f32 v152, v67, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v147, v67, v131
        v_mul_f32 v147, v147, v152
        v_mul_f32 v152, v68, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v148, v68, v132
        v_mul_f32 v148, v148, v152
        v_mul_f32 v152, v69, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v149, v69, v133
        v_mul_f32 v149, v149, v152
        v_mul_f32 v152, v70, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v150, v70, v134
        v_mul_f32 v150, v150, v152
        v_mul_f32 v152, v71, 0xbfb8aa3b
        v_exp_f32 v152, v152
        v_add_f32 v152, 1.0, v152
        v_rcp_f32 v152, v152
        v_mul_f32 v151, v71, v135
        v_mul_f32 v151, v151, v152
        // the conversion's narrowing, and the half widened back, exactly
        v_cvt_f16_f32 v152, v136
        v_cvt_f32_f16 v136, v152
        v_cvt_f16_f32 v152, v137
        v_cvt_f32_f16 v137, v152
        v_cvt_f16_f32 v152, v138
        v_cvt_f32_f16 v138, v152
        v_cvt_f16_f32 v152, v139
        v_cvt_f32_f16 v139, v152
        v_cvt_f16_f32 v152, v140
        v_cvt_f32_f16 v140, v152
        v_cvt_f16_f32 v152, v141
        v_cvt_f32_f16 v141, v152
        v_cvt_f16_f32 v152, v142
        v_cvt_f32_f16 v142, v152
        v_cvt_f16_f32 v152, v143
        v_cvt_f32_f16 v143, v152
        v_cvt_f16_f32 v152, v144
        v_cvt_f32_f16 v144, v152
        v_cvt_f16_f32 v152, v145
        v_cvt_f32_f16 v145, v152
        v_cvt_f16_f32 v152, v146
        v_cvt_f32_f16 v146, v152
        v_cvt_f16_f32 v152, v147
        v_cvt_f32_f16 v147, v152
        v_cvt_f16_f32 v152, v148
        v_cvt_f32_f16 v148, v152
        v_cvt_f16_f32 v152, v149
        v_cvt_f32_f16 v149, v152
        v_cvt_f16_f32 v152, v150
        v_cvt_f32_f16 v150, v152
        v_cvt_f16_f32 v152, v151
        v_cvt_f32_f16 v151, v152
        // amax over the block: this lane's sixteen, then the other half's lane
        v_mov_b32 v153, 0
        v_maximum_f32 v153, |v136|, v153
        v_maximum_f32 v153, |v137|, v153
        v_maximum_f32 v153, |v138|, v153
        v_maximum_f32 v153, |v139|, v153
        v_maximum_f32 v153, |v140|, v153
        v_maximum_f32 v153, |v141|, v153
        v_maximum_f32 v153, |v142|, v153
        v_maximum_f32 v153, |v143|, v153
        v_maximum_f32 v153, |v144|, v153
        v_maximum_f32 v153, |v145|, v153
        v_maximum_f32 v153, |v146|, v153
        v_maximum_f32 v153, |v147|, v153
        v_maximum_f32 v153, |v148|, v153
        v_maximum_f32 v153, |v149|, v153
        v_maximum_f32 v153, |v150|, v153
        v_maximum_f32 v153, |v151|, v153
        v_permlanex16_b32 v154, v153, s56, s57
        v_maximum_f32 v153, v153, v154
        v_add_u32 v153, 0x200000, v153
        v_bfe_u32 v153, v153, 23, 8
        v_subrev_nc_u32 v153, 129, v153
        v_max_i32 v153, 0xffffff81, v153
        v_add_u32 v155, 127, v153
        v_lshlrev_b32 v155, 23, v155
        v_sub_nc_u32 v156, 127, v153
        v_lshlrev_b32 v156, 23, v156
        v_mul_f32 v157, v156, |v136|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v136
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v136, v160, v161
        v_mul_f32 v157, v156, |v137|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v137
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v137, v160, v161
        v_mul_f32 v157, v156, |v138|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v138
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v138, v160, v161
        v_mul_f32 v157, v156, |v139|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v139
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v139, v160, v161
        v_mul_f32 v157, v156, |v140|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v140
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v140, v160, v161
        v_mul_f32 v157, v156, |v141|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v141
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v141, v160, v161
        v_mul_f32 v157, v156, |v142|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v142
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v142, v160, v161
        v_mul_f32 v157, v156, |v143|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v143
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v143, v160, v161
        v_mul_f32 v157, v156, |v144|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v144
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v144, v160, v161
        v_mul_f32 v157, v156, |v145|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v145
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v145, v160, v161
        v_mul_f32 v157, v156, |v146|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v146
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v146, v160, v161
        v_mul_f32 v157, v156, |v147|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v147
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v147, v160, v161
        v_mul_f32 v157, v156, |v148|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v148
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v148, v160, v161
        v_mul_f32 v157, v156, |v149|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v149
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v149, v160, v161
        v_mul_f32 v157, v156, |v150|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v150
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v150, v160, v161
        v_mul_f32 v157, v156, |v151|
        v_add_f32 v158, v157, v157
        v_rndne_f32 v158, v158
        v_mul_f32 v158, 0.5, v158
        v_rndne_f32 v159, v157
        v_mul_f32 v160, 0.5, v157
        v_rndne_f32 v160, v160
        v_add_f32 v160, v160, v160
        v_minimum_f32 v160, 0x40c00000, v160
        v_cmp_gt_f32 vcc_lo, 4.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v159, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v157
        s_wait_alu 0xfffd
        v_cndmask_b32 v160, v160, v158, vcc_lo
        v_mul_f32 v160, v155, v160
        v_and_b32 v161, s21, v151
        v_cmp_neq_f32 vcc_lo, 0, v160
        s_wait_alu 0xfffd
        v_cndmask_b32 v161, 0, v161, vcc_lo
        v_or_b32 v151, v160, v161
        // narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7
        v_cvt_pk_rtz_f16_f32 v162, v136, v138
        v_cvt_pk_rtz_f16_f32 v163, v137, v139
        v_cvt_pk_rtz_f16_f32 v164, v140, v142
        v_cvt_pk_rtz_f16_f32 v165, v141, v143
        v_cvt_pk_rtz_f16_f32 v166, v144, v146
        v_cvt_pk_rtz_f16_f32 v167, v145, v147
        v_cvt_pk_rtz_f16_f32 v168, v148, v150
        v_cvt_pk_rtz_f16_f32 v169, v149, v151
        // the token tile's group of sixteen tokens: (tbase / 16 + tile) * features * 32
        v_lshrrev_b32 v170, 4, v243
        v_add_u32 v170, 3, v170
        v_mul_lo_u32 v170, s58, v170
        v_add_u32 v170, v244, v170
        global_store_dwordx4 v170, v[162:165], s[4:5]
        global_store_dwordx4 v170, v[166:169], s[4:5] offset:512
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
