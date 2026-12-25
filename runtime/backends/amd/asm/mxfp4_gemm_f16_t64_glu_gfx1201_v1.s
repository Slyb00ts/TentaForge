// =============================================================================
// File: mxfp4_gemm_f16_t64_glu_gfx1201_v1.s
// Description: gfx1201 MXFP4 gate and up products of a verify pass or decode batch of up to 64 rows on half-precision WMMA, each weight tile streamed once for every token, with the gated activation and its dynamic MXFP4 quantization as the epilogue: thirty-two features a workgroup, two waves of gate rows and two of up rows, every accumulator met in the group segment and each token tile's blocks formed by SiluHalfMx's instructions.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_gemm_f16_t64_glu_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        // the up projection's weights (GLU_T16_UP_ARGUMENT)
        s_load_dwordx2 s[44:45], s[0:1], 0x40
        s_wait_kmcnt 0x0
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 6
        // A shift of zero is row-major and anything else is a group stride with an offset
        // inside it, exactly as for the other resident products.
        s_mul_i32 s18, s10, 136
        s_lshl_b32 s18, s18, s25
        s_lshl_b32 s26, 136, s25
        s_lshl_b32 s27, 1, s25
        s_add_i32 s27, s27, -1
        // the last step of a row, which every later one is clamped to
        s_add_i32 s28, s10, -1
        // the magnitude field and the sign bit of both halves of a register
        s_mov_b32 s22, 0x0e000e00
        s_mov_b32 s23, 0x80008000
        // each token tile's activations: the lane-major tile at its own stride, one scalar
        // base a tile, so a group's loads share one address register
        s_mul_i32 s20, s10, 8192
        s_lshr_b32 s29, s19, 4
        s_mul_i32 s29, s29, s20
        s_add_u32 s60, s8, s29
        s_addc_u32 s61, s9, 0
        s_lshr_b32 s29, s19, 4
        s_add_u32 s29, s29, 1
        s_mul_i32 s29, s29, s20
        s_add_u32 s62, s8, s29
        s_addc_u32 s63, s9, 0
        s_lshr_b32 s29, s19, 4
        s_add_u32 s29, s29, 2
        s_mul_i32 s29, s29, s20
        s_add_u32 s64, s8, s29
        s_addc_u32 s65, s9, 0
        s_lshr_b32 s29, s19, 4
        s_add_u32 s29, s29, 3
        s_mul_i32 s29, s29, s20
        s_add_u32 s66, s8, s29
        s_addc_u32 s67, s9, 0
        // waves two and three walk the up projection's rows, the same rows of it
        v_readfirstlane_b32 s46, v2
        s_cmp_ge_u32 s46, 2
        s_cselect_b64 s[6:7], s[44:45], s[6:7]
        v_and_b32 v201, 1, v2
        v_mul_u32_u24 v199, 16, v201
        v_add_u32 v199, s17, v199
        v_mov_b32 v200, s19
        // this lane's row's step zero, and its half of every group's codes after the scales
        v_lshlrev_b32 v202, 6, v4
        v_add_u32 v201, v199, v3
        v_lshrrev_b32 v203, s25, v201
        v_mul_lo_u32 v196, s18, v203
        v_and_b32 v203, s27, v201
        v_mul_u32_u24 v203, 136, v203
        v_add_u32 v196, v203, v196
        v_add_u32 v197, v202, v196
        // sixteen bytes a lane in each 512-byte matrix step of a token tile
        v_lshlrev_b32 v198, 4, v1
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
        // the prologue: W(0), then the activations of the first groups the ring holds
        s_mov_b32 s21, 0
        s_mov_b32 s31, 0
        s_min_u32 s29, s31, s28
        s_mul_i32 s29, s29, s26
        v_add_u32 v205, s29, v196
        v_add_u32 v206, s29, v197
        global_load_dwordx2 v[96:97], v205, s[6:7]
        global_load_dwordx4 v[98:101], v206, s[6:7] offset:8
        global_load_dwordx4 v[102:105], v206, s[6:7] offset:24
        global_load_dwordx4 v[106:109], v206, s[6:7] offset:40
        global_load_dwordx4 v[110:113], v206, s[6:7] offset:56
        s_mov_b32 s30, 0
        s_min_u32 s30, s30, s28
        s_lshl_b32 s30, s30, 13
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:0
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:0
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:0
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:0
        s_mov_b32 s30, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:512
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:512
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:512
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:512
        s_mov_b32 s30, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:1024
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:1024
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:1024
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:1024
.Lsteps:
        // step s21 + 0, group 0: ask for the group 3 ahead and the next step's weights, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:1536
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:1536
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:1536
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:1536
        s_add_u32 s31, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v205, s29, v196
        v_add_u32 v206, s29, v197
        global_load_dwordx2 v[114:115], v205, s[6:7]
        global_load_dwordx4 v[116:119], v206, s[6:7] offset:8
        global_load_dwordx4 v[120:123], v206, s[6:7] offset:24
        global_load_dwordx4 v[124:127], v206, s[6:7] offset:40
        global_load_dwordx4 v[128:131], v206, s[6:7] offset:56
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_0
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v16, v96, 0, 8
        v_bfe_u32 v17, v96, 8, 8
        v_bfe_u32 v18, v96, 16, 8
        v_bfe_u32 v19, v96, 24, 8
        v_bfe_u32 v20, v97, 0, 8
        v_bfe_u32 v21, v97, 8, 8
        v_bfe_u32 v22, v97, 16, 8
        v_bfe_u32 v23, v97, 24, 8
        v_lshlrev_b32 v16, 23, v16
        v_lshlrev_b32 v17, 23, v17
        v_lshlrev_b32 v18, 23, v18
        v_lshlrev_b32 v19, 23, v19
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_mul_f32 v16, s24, v16
        v_mul_f32 v17, s24, v17
        v_mul_f32 v18, s24, v18
        v_mul_f32 v19, s24, v19
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v17, v17
        v_cvt_f16_f32 v18, v18
        v_cvt_f16_f32 v19, v19
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_lshlrev_b32 v24, 9, v98
        v_lshlrev_b32 v26, 1, v98
        v_lshlrev_b32 v28, 5, v98
        v_lshrrev_b32 v30, 3, v98
        v_lshlrev_b32 v25, 12, v98
        v_lshlrev_b32 v27, 4, v98
        v_lshlrev_b32 v29, 8, v98
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v98
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v16 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v99
        v_lshlrev_b32 v26, 1, v99
        v_lshlrev_b32 v28, 5, v99
        v_lshrrev_b32 v30, 3, v99
        v_lshlrev_b32 v25, 12, v99
        v_lshlrev_b32 v27, 4, v99
        v_lshlrev_b32 v29, 8, v99
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v99
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v16 op_sel_hi:[1,0]
.Lskip0_0:
        // step s21 + 0, group 1: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:2048
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:2048
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:2048
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:2048
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_1
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v100
        v_lshlrev_b32 v26, 1, v100
        v_lshlrev_b32 v28, 5, v100
        v_lshrrev_b32 v30, 3, v100
        v_lshlrev_b32 v25, 12, v100
        v_lshlrev_b32 v27, 4, v100
        v_lshlrev_b32 v29, 8, v100
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v100
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v17 op_sel_hi:[1,0]
.Lskip0_1:
        // step s21 + 0, group 2: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:2560
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:2560
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:2560
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:2560
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_2
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v101
        v_lshlrev_b32 v26, 1, v101
        v_lshlrev_b32 v28, 5, v101
        v_lshrrev_b32 v30, 3, v101
        v_lshlrev_b32 v25, 12, v101
        v_lshlrev_b32 v27, 4, v101
        v_lshlrev_b32 v29, 8, v101
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v101
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v17 op_sel_hi:[1,0]
.Lskip0_2:
        // step s21 + 0, group 3: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:3072
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:3072
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:3072
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:3072
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_3
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v102
        v_lshlrev_b32 v26, 1, v102
        v_lshlrev_b32 v28, 5, v102
        v_lshrrev_b32 v30, 3, v102
        v_lshlrev_b32 v25, 12, v102
        v_lshlrev_b32 v27, 4, v102
        v_lshlrev_b32 v29, 8, v102
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v102
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v18 op_sel_hi:[1,0]
.Lskip0_3:
        // step s21 + 0, group 4: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:3584
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:3584
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:3584
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:3584
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_4
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v103
        v_lshlrev_b32 v26, 1, v103
        v_lshlrev_b32 v28, 5, v103
        v_lshrrev_b32 v30, 3, v103
        v_lshlrev_b32 v25, 12, v103
        v_lshlrev_b32 v27, 4, v103
        v_lshlrev_b32 v29, 8, v103
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v103
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v18 op_sel_hi:[1,0]
.Lskip0_4:
        // step s21 + 0, group 5: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:4096
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:4096
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:4096
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:4096
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_5
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v104
        v_lshlrev_b32 v26, 1, v104
        v_lshlrev_b32 v28, 5, v104
        v_lshrrev_b32 v30, 3, v104
        v_lshlrev_b32 v25, 12, v104
        v_lshlrev_b32 v27, 4, v104
        v_lshlrev_b32 v29, 8, v104
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v104
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v19 op_sel_hi:[1,0]
.Lskip0_5:
        // step s21 + 0, group 6: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:4608
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:4608
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:4608
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:4608
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_6
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v105
        v_lshlrev_b32 v26, 1, v105
        v_lshlrev_b32 v28, 5, v105
        v_lshrrev_b32 v30, 3, v105
        v_lshlrev_b32 v25, 12, v105
        v_lshlrev_b32 v27, 4, v105
        v_lshlrev_b32 v29, 8, v105
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v105
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v19 op_sel_hi:[1,0]
.Lskip0_6:
        // step s21 + 0, group 7: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:5120
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:5120
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:5120
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:5120
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_7
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v106
        v_lshlrev_b32 v26, 1, v106
        v_lshlrev_b32 v28, 5, v106
        v_lshrrev_b32 v30, 3, v106
        v_lshlrev_b32 v25, 12, v106
        v_lshlrev_b32 v27, 4, v106
        v_lshlrev_b32 v29, 8, v106
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v106
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
.Lskip0_7:
        // step s21 + 0, group 8: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:5632
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:5632
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:5632
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:5632
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_8
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v107
        v_lshlrev_b32 v26, 1, v107
        v_lshlrev_b32 v28, 5, v107
        v_lshrrev_b32 v30, 3, v107
        v_lshlrev_b32 v25, 12, v107
        v_lshlrev_b32 v27, 4, v107
        v_lshlrev_b32 v29, 8, v107
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v107
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v20 op_sel_hi:[1,0]
.Lskip0_8:
        // step s21 + 0, group 9: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:6144
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:6144
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:6144
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:6144
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_9
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v108
        v_lshlrev_b32 v26, 1, v108
        v_lshlrev_b32 v28, 5, v108
        v_lshrrev_b32 v30, 3, v108
        v_lshlrev_b32 v25, 12, v108
        v_lshlrev_b32 v27, 4, v108
        v_lshlrev_b32 v29, 8, v108
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v108
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
.Lskip0_9:
        // step s21 + 0, group 10: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:6656
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:6656
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:6656
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:6656
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_10
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v109
        v_lshlrev_b32 v26, 1, v109
        v_lshlrev_b32 v28, 5, v109
        v_lshrrev_b32 v30, 3, v109
        v_lshlrev_b32 v25, 12, v109
        v_lshlrev_b32 v27, 4, v109
        v_lshlrev_b32 v29, 8, v109
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v109
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v21 op_sel_hi:[1,0]
.Lskip0_10:
        // step s21 + 0, group 11: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:7168
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:7168
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:7168
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:7168
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_11
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v110
        v_lshlrev_b32 v26, 1, v110
        v_lshlrev_b32 v28, 5, v110
        v_lshrrev_b32 v30, 3, v110
        v_lshlrev_b32 v25, 12, v110
        v_lshlrev_b32 v27, 4, v110
        v_lshlrev_b32 v29, 8, v110
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v110
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
.Lskip0_11:
        // step s21 + 0, group 12: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:7680
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:7680
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:7680
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:7680
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_12
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v111
        v_lshlrev_b32 v26, 1, v111
        v_lshlrev_b32 v28, 5, v111
        v_lshrrev_b32 v30, 3, v111
        v_lshlrev_b32 v25, 12, v111
        v_lshlrev_b32 v27, 4, v111
        v_lshlrev_b32 v29, 8, v111
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v111
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v22 op_sel_hi:[1,0]
.Lskip0_12:
        // step s21 + 0, group 13: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:0
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:0
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:0
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:0
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_13
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v112
        v_lshlrev_b32 v26, 1, v112
        v_lshlrev_b32 v28, 5, v112
        v_lshrrev_b32 v30, 3, v112
        v_lshlrev_b32 v25, 12, v112
        v_lshlrev_b32 v27, 4, v112
        v_lshlrev_b32 v29, 8, v112
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v112
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
.Lskip0_13:
        // step s21 + 0, group 14: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:512
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:512
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:512
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:512
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_14
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v113
        v_lshlrev_b32 v26, 1, v113
        v_lshlrev_b32 v28, 5, v113
        v_lshrrev_b32 v30, 3, v113
        v_lshlrev_b32 v25, 12, v113
        v_lshlrev_b32 v27, 4, v113
        v_lshlrev_b32 v29, 8, v113
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v113
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v23 op_sel_hi:[1,0]
.Lskip0_14:
        // step s21 + 0, group 15: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:1024
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:1024
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:1024
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:1024
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_15
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
.Lskip0_15:
        // step s21 + 1, group 0: ask for the group 3 ahead and the next step's weights, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:1536
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:1536
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:1536
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:1536
        s_add_u32 s31, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v205, s29, v196
        v_add_u32 v206, s29, v197
        global_load_dwordx2 v[96:97], v205, s[6:7]
        global_load_dwordx4 v[98:101], v206, s[6:7] offset:8
        global_load_dwordx4 v[102:105], v206, s[6:7] offset:24
        global_load_dwordx4 v[106:109], v206, s[6:7] offset:40
        global_load_dwordx4 v[110:113], v206, s[6:7] offset:56
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_0
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v16, v114, 0, 8
        v_bfe_u32 v17, v114, 8, 8
        v_bfe_u32 v18, v114, 16, 8
        v_bfe_u32 v19, v114, 24, 8
        v_bfe_u32 v20, v115, 0, 8
        v_bfe_u32 v21, v115, 8, 8
        v_bfe_u32 v22, v115, 16, 8
        v_bfe_u32 v23, v115, 24, 8
        v_lshlrev_b32 v16, 23, v16
        v_lshlrev_b32 v17, 23, v17
        v_lshlrev_b32 v18, 23, v18
        v_lshlrev_b32 v19, 23, v19
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_mul_f32 v16, s24, v16
        v_mul_f32 v17, s24, v17
        v_mul_f32 v18, s24, v18
        v_mul_f32 v19, s24, v19
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_cvt_f16_f32 v16, v16
        v_cvt_f16_f32 v17, v17
        v_cvt_f16_f32 v18, v18
        v_cvt_f16_f32 v19, v19
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_lshlrev_b32 v24, 9, v116
        v_lshlrev_b32 v26, 1, v116
        v_lshlrev_b32 v28, 5, v116
        v_lshrrev_b32 v30, 3, v116
        v_lshlrev_b32 v25, 12, v116
        v_lshlrev_b32 v27, 4, v116
        v_lshlrev_b32 v29, 8, v116
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v116
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v16 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v117
        v_lshlrev_b32 v26, 1, v117
        v_lshlrev_b32 v28, 5, v117
        v_lshrrev_b32 v30, 3, v117
        v_lshlrev_b32 v25, 12, v117
        v_lshlrev_b32 v27, 4, v117
        v_lshlrev_b32 v29, 8, v117
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v117
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v16 op_sel_hi:[1,0]
.Lskip1_0:
        // step s21 + 1, group 1: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:2048
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:2048
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:2048
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:2048
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_1
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v118
        v_lshlrev_b32 v26, 1, v118
        v_lshlrev_b32 v28, 5, v118
        v_lshrrev_b32 v30, 3, v118
        v_lshlrev_b32 v25, 12, v118
        v_lshlrev_b32 v27, 4, v118
        v_lshlrev_b32 v29, 8, v118
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v118
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v17 op_sel_hi:[1,0]
.Lskip1_1:
        // step s21 + 1, group 2: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:2560
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:2560
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:2560
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:2560
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_2
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v119
        v_lshlrev_b32 v26, 1, v119
        v_lshlrev_b32 v28, 5, v119
        v_lshrrev_b32 v30, 3, v119
        v_lshlrev_b32 v25, 12, v119
        v_lshlrev_b32 v27, 4, v119
        v_lshlrev_b32 v29, 8, v119
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v119
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v17 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v17 op_sel_hi:[1,0]
.Lskip1_2:
        // step s21 + 1, group 3: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:3072
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:3072
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:3072
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:3072
        s_wait_loadcnt 0x11
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_3
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v120
        v_lshlrev_b32 v26, 1, v120
        v_lshlrev_b32 v28, 5, v120
        v_lshrrev_b32 v30, 3, v120
        v_lshlrev_b32 v25, 12, v120
        v_lshlrev_b32 v27, 4, v120
        v_lshlrev_b32 v29, 8, v120
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v120
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v18 op_sel_hi:[1,0]
.Lskip1_3:
        // step s21 + 1, group 4: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:3584
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:3584
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:3584
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:3584
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_4
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v121
        v_lshlrev_b32 v26, 1, v121
        v_lshlrev_b32 v28, 5, v121
        v_lshrrev_b32 v30, 3, v121
        v_lshlrev_b32 v25, 12, v121
        v_lshlrev_b32 v27, 4, v121
        v_lshlrev_b32 v29, 8, v121
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v121
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v18 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v18 op_sel_hi:[1,0]
.Lskip1_4:
        // step s21 + 1, group 5: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:4096
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:4096
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:4096
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:4096
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_5
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v122
        v_lshlrev_b32 v26, 1, v122
        v_lshlrev_b32 v28, 5, v122
        v_lshrrev_b32 v30, 3, v122
        v_lshlrev_b32 v25, 12, v122
        v_lshlrev_b32 v27, 4, v122
        v_lshlrev_b32 v29, 8, v122
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v122
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v19 op_sel_hi:[1,0]
.Lskip1_5:
        // step s21 + 1, group 6: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:4608
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:4608
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:4608
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:4608
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_6
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v123
        v_lshlrev_b32 v26, 1, v123
        v_lshlrev_b32 v28, 5, v123
        v_lshrrev_b32 v30, 3, v123
        v_lshlrev_b32 v25, 12, v123
        v_lshlrev_b32 v27, 4, v123
        v_lshlrev_b32 v29, 8, v123
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v123
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v19 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v19 op_sel_hi:[1,0]
.Lskip1_6:
        // step s21 + 1, group 7: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:5120
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:5120
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:5120
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:5120
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_7
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v124
        v_lshlrev_b32 v26, 1, v124
        v_lshlrev_b32 v28, 5, v124
        v_lshrrev_b32 v30, 3, v124
        v_lshlrev_b32 v25, 12, v124
        v_lshlrev_b32 v27, 4, v124
        v_lshlrev_b32 v29, 8, v124
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v124
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
.Lskip1_7:
        // step s21 + 1, group 8: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:5632
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:5632
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:5632
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:5632
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_8
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v125
        v_lshlrev_b32 v26, 1, v125
        v_lshlrev_b32 v28, 5, v125
        v_lshrrev_b32 v30, 3, v125
        v_lshlrev_b32 v25, 12, v125
        v_lshlrev_b32 v27, 4, v125
        v_lshlrev_b32 v29, 8, v125
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v125
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v20 op_sel_hi:[1,0]
.Lskip1_8:
        // step s21 + 1, group 9: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:6144
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:6144
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:6144
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:6144
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_9
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v126
        v_lshlrev_b32 v26, 1, v126
        v_lshlrev_b32 v28, 5, v126
        v_lshrrev_b32 v30, 3, v126
        v_lshlrev_b32 v25, 12, v126
        v_lshlrev_b32 v27, 4, v126
        v_lshlrev_b32 v29, 8, v126
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v126
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
.Lskip1_9:
        // step s21 + 1, group 10: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:6656
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:6656
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:6656
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:6656
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_10
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v127
        v_lshlrev_b32 v26, 1, v127
        v_lshlrev_b32 v28, 5, v127
        v_lshrrev_b32 v30, 3, v127
        v_lshlrev_b32 v25, 12, v127
        v_lshlrev_b32 v27, 4, v127
        v_lshlrev_b32 v29, 8, v127
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v127
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v21 op_sel_hi:[1,0]
.Lskip1_10:
        // step s21 + 1, group 11: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:7168
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:7168
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:7168
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:7168
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_11
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
        v_lshlrev_b32 v24, 9, v128
        v_lshlrev_b32 v26, 1, v128
        v_lshlrev_b32 v28, 5, v128
        v_lshrrev_b32 v30, 3, v128
        v_lshlrev_b32 v25, 12, v128
        v_lshlrev_b32 v27, 4, v128
        v_lshlrev_b32 v29, 8, v128
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v128
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
.Lskip1_11:
        // step s21 + 1, group 12: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[180:183], v207, s[60:61] offset:7680
        global_load_dwordx4 v[184:187], v207, s[62:63] offset:7680
        global_load_dwordx4 v[188:191], v207, s[64:65] offset:7680
        global_load_dwordx4 v[192:195], v207, s[66:67] offset:7680
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_12
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[132:135], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[136:139], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[140:143], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[144:147], v[56:63]
        v_lshlrev_b32 v24, 9, v129
        v_lshlrev_b32 v26, 1, v129
        v_lshlrev_b32 v28, 5, v129
        v_lshrrev_b32 v30, 3, v129
        v_lshlrev_b32 v25, 12, v129
        v_lshlrev_b32 v27, 4, v129
        v_lshlrev_b32 v29, 8, v129
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v129
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v22 op_sel_hi:[1,0]
.Lskip1_12:
        // step s21 + 1, group 13: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[132:135], v207, s[60:61] offset:0
        global_load_dwordx4 v[136:139], v207, s[62:63] offset:0
        global_load_dwordx4 v[140:143], v207, s[64:65] offset:0
        global_load_dwordx4 v[144:147], v207, s[66:67] offset:0
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_13
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[148:151], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[152:155], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[156:159], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[160:163], v[56:63]
        v_lshlrev_b32 v24, 9, v130
        v_lshlrev_b32 v26, 1, v130
        v_lshlrev_b32 v28, 5, v130
        v_lshrrev_b32 v30, 3, v130
        v_lshlrev_b32 v25, 12, v130
        v_lshlrev_b32 v27, 4, v130
        v_lshlrev_b32 v29, 8, v130
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v130
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
.Lskip1_13:
        // step s21 + 1, group 14: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[148:151], v207, s[60:61] offset:512
        global_load_dwordx4 v[152:155], v207, s[62:63] offset:512
        global_load_dwordx4 v[156:159], v207, s[64:65] offset:512
        global_load_dwordx4 v[160:163], v207, s[66:67] offset:512
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_14
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[164:167], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[168:171], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[8:11], v[172:175], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[8:11], v[176:179], v[56:63]
        v_lshlrev_b32 v24, 9, v131
        v_lshlrev_b32 v26, 1, v131
        v_lshlrev_b32 v28, 5, v131
        v_lshrrev_b32 v30, 3, v131
        v_lshlrev_b32 v25, 12, v131
        v_lshlrev_b32 v27, 4, v131
        v_lshlrev_b32 v29, 8, v131
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v131
        v_and_or_b32 v12, v24, s22, v25
        v_and_or_b32 v13, v26, s22, v27
        v_and_or_b32 v14, v28, s22, v29
        v_and_or_b32 v15, v30, s22, v31
        v_pk_mul_f16 v12, v12, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v13, v13, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v14, v14, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v15, v15, v23 op_sel_hi:[1,0]
.Lskip1_14:
        // step s21 + 1, group 15: ask for the group 3 ahead, then wait for this one
        s_add_u32 s30, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v207, s30, v198
        global_load_dwordx4 v[164:167], v207, s[60:61] offset:1024
        global_load_dwordx4 v[168:171], v207, s[62:63] offset:1024
        global_load_dwordx4 v[172:175], v207, s[64:65] offset:1024
        global_load_dwordx4 v[176:179], v207, s[66:67] offset:1024
        s_wait_loadcnt 0xc
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_15
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[180:183], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[184:187], v[40:47]
        v_wmma_f32_16x16x16_f16 v[48:55], v[12:15], v[188:191], v[48:55]
        v_wmma_f32_16x16x16_f16 v[56:63], v[12:15], v[192:195], v[56:63]
.Lskip1_15:
        s_add_u32 s21, s21, 2
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsteps
        // the loads still out past the last step are clamped re-reads; let them land
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // each wave's accumulators, a lane's eight rows of its token, into the segment
        v_lshlrev_b32 v9, 5, v1
        v_lshlrev_b32 v26, 10, v2
        v_add_u32 v9, v26, v9
        ds_store_b128 v9, v[32:35] offset:0
        ds_store_b128 v9, v[36:39] offset:16
        ds_store_b128 v9, v[40:43] offset:4096
        ds_store_b128 v9, v[44:47] offset:4112
        ds_store_b128 v9, v[48:51] offset:8192
        ds_store_b128 v9, v[52:55] offset:8208
        ds_store_b128 v9, v[56:59] offset:12288
        ds_store_b128 v9, v[60:63] offset:12304
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // wave j forms token tile j's blocks; waves 4 and up are done
        v_readfirstlane_b32 s46, v2
        s_cmp_ge_u32 s46, 4
        s_cbranch_scc1 .Lgluend
        // the tile's group of sixteen tokens in the down product's tile: its index times the
        // bytes of a group, features * 32
        s_mul_i32 s47, s15, 4
        s_add_u32 s47, s47, s46
        s_mul_i32 s47, s47, s11
        s_lshl_b32 s47, s47, 5
        // this lane's sixteen gate rows and sixteen up rows of its token: rows 0-7 of its
        // half's tile from the token's lane, rows 8-15 from the lane sixteen above
        s_mul_i32 s48, s46, 4096
        v_lshlrev_b32 v9, 10, v4
        v_lshlrev_b32 v26, 5, v3
        v_add_u32 v9, v26, v9
        v_add_u32 v9, s48, v9
        ds_load_b128 v[10:13], v9 offset:0
        ds_load_b128 v[14:17], v9 offset:16
        ds_load_b128 v[18:21], v9 offset:512
        ds_load_b128 v[22:25], v9 offset:528
        ds_load_b128 v[36:39], v9 offset:2048
        ds_load_b128 v[40:43], v9 offset:2064
        ds_load_b128 v[44:47], v9 offset:2560
        ds_load_b128 v[48:51], v9 offset:2576
        s_wait_dscnt 0x0
        // SiluHalfMx's constants: minus log2 e, one, the sign mask, the identity lanes
        s_mov_b32 s10, 0xbfb8aa3b
        s_mov_b32 s11, 1.0
        s_mov_b32 s21, 0x80000000
        s_mov_b32 s40, 0x76543210
        s_mov_b32 s41, 0xfedcba98
        // SiluHalf's activation, value by value in its own order: the gate's logistic
        // as exp, add one, reciprocal, then gate times up times it
        v_mul_f32 v26, v10, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v10, v10, v36
        v_mul_f32 v10, v10, v26
        v_mul_f32 v26, v11, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v11, v11, v37
        v_mul_f32 v11, v11, v26
        v_mul_f32 v26, v12, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v12, v12, v38
        v_mul_f32 v12, v12, v26
        v_mul_f32 v26, v13, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v13, v13, v39
        v_mul_f32 v13, v13, v26
        v_mul_f32 v26, v14, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v14, v14, v40
        v_mul_f32 v14, v14, v26
        v_mul_f32 v26, v15, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v15, v15, v41
        v_mul_f32 v15, v15, v26
        v_mul_f32 v26, v16, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v16, v16, v42
        v_mul_f32 v16, v16, v26
        v_mul_f32 v26, v17, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v17, v17, v43
        v_mul_f32 v17, v17, v26
        v_mul_f32 v26, v18, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v18, v18, v44
        v_mul_f32 v18, v18, v26
        v_mul_f32 v26, v19, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v19, v19, v45
        v_mul_f32 v19, v19, v26
        v_mul_f32 v26, v20, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v20, v20, v46
        v_mul_f32 v20, v20, v26
        v_mul_f32 v26, v21, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v21, v21, v47
        v_mul_f32 v21, v21, v26
        v_mul_f32 v26, v22, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v22, v22, v48
        v_mul_f32 v22, v22, v26
        v_mul_f32 v26, v23, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v23, v23, v49
        v_mul_f32 v23, v23, v26
        v_mul_f32 v26, v24, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v24, v24, v50
        v_mul_f32 v24, v24, v26
        v_mul_f32 v26, v25, s10
        v_exp_f32 v26, v26
        v_add_f32 v26, s11, v26
        v_rcp_f32 v26, v26
        v_mul_f32 v25, v25, v51
        v_mul_f32 v25, v25, v26
        // the conversion's narrowing, and the half widened back, exactly
        v_cvt_f16_f32 v26, v10
        v_cvt_f32_f16 v10, v26
        v_cvt_f16_f32 v26, v11
        v_cvt_f32_f16 v11, v26
        v_cvt_f16_f32 v26, v12
        v_cvt_f32_f16 v12, v26
        v_cvt_f16_f32 v26, v13
        v_cvt_f32_f16 v13, v26
        v_cvt_f16_f32 v26, v14
        v_cvt_f32_f16 v14, v26
        v_cvt_f16_f32 v26, v15
        v_cvt_f32_f16 v15, v26
        v_cvt_f16_f32 v26, v16
        v_cvt_f32_f16 v16, v26
        v_cvt_f16_f32 v26, v17
        v_cvt_f32_f16 v17, v26
        v_cvt_f16_f32 v26, v18
        v_cvt_f32_f16 v18, v26
        v_cvt_f16_f32 v26, v19
        v_cvt_f32_f16 v19, v26
        v_cvt_f16_f32 v26, v20
        v_cvt_f32_f16 v20, v26
        v_cvt_f16_f32 v26, v21
        v_cvt_f32_f16 v21, v26
        v_cvt_f16_f32 v26, v22
        v_cvt_f32_f16 v22, v26
        v_cvt_f16_f32 v26, v23
        v_cvt_f32_f16 v23, v26
        v_cvt_f16_f32 v26, v24
        v_cvt_f32_f16 v24, v26
        v_cvt_f16_f32 v26, v25
        v_cvt_f32_f16 v25, v26
        // amax over the block: this lane's sixteen, then the other half's lane
        v_mov_b32 v60, 0
        v_maximum_f32 v60, |v10|, v60
        v_maximum_f32 v60, |v11|, v60
        v_maximum_f32 v60, |v12|, v60
        v_maximum_f32 v60, |v13|, v60
        v_maximum_f32 v60, |v14|, v60
        v_maximum_f32 v60, |v15|, v60
        v_maximum_f32 v60, |v16|, v60
        v_maximum_f32 v60, |v17|, v60
        v_maximum_f32 v60, |v18|, v60
        v_maximum_f32 v60, |v19|, v60
        v_maximum_f32 v60, |v20|, v60
        v_maximum_f32 v60, |v21|, v60
        v_maximum_f32 v60, |v22|, v60
        v_maximum_f32 v60, |v23|, v60
        v_maximum_f32 v60, |v24|, v60
        v_maximum_f32 v60, |v25|, v60
        v_permlanex16_b32 v27, v60, s40, s41
        v_maximum_f32 v60, v60, v27
        v_add_u32 v60, 0x200000, v60
        v_bfe_u32 v60, v60, 23, 8
        v_subrev_nc_u32 v60, 129, v60
        v_max_i32 v60, 0xffffff81, v60
        v_add_u32 v61, 127, v60
        v_lshlrev_b32 v61, 23, v61
        v_sub_nc_u32 v62, 127, v60
        v_lshlrev_b32 v62, 23, v62
        v_mul_f32 v63, v62, |v10|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v10
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v10, v66, v67
        v_mul_f32 v63, v62, |v11|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v11
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v11, v66, v67
        v_mul_f32 v63, v62, |v12|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v12
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v12, v66, v67
        v_mul_f32 v63, v62, |v13|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v13
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v13, v66, v67
        v_mul_f32 v63, v62, |v14|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v14
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v14, v66, v67
        v_mul_f32 v63, v62, |v15|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v15
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v15, v66, v67
        v_mul_f32 v63, v62, |v16|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v16
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v16, v66, v67
        v_mul_f32 v63, v62, |v17|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v17
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v17, v66, v67
        v_mul_f32 v63, v62, |v18|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v18
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v18, v66, v67
        v_mul_f32 v63, v62, |v19|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v19
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v19, v66, v67
        v_mul_f32 v63, v62, |v20|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v20
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v20, v66, v67
        v_mul_f32 v63, v62, |v21|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v21
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v21, v66, v67
        v_mul_f32 v63, v62, |v22|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v22
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v22, v66, v67
        v_mul_f32 v63, v62, |v23|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v23
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v23, v66, v67
        v_mul_f32 v63, v62, |v24|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v24
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v24, v66, v67
        v_mul_f32 v63, v62, |v25|
        v_add_f32 v64, v63, v63
        v_rndne_f32 v64, v64
        v_mul_f32 v64, 0.5, v64
        v_rndne_f32 v65, v63
        v_mul_f32 v66, 0.5, v63
        v_rndne_f32 v66, v66
        v_add_f32 v66, v66, v66
        v_minimum_f32 v66, 0x40c00000, v66
        v_cmp_gt_f32 vcc_lo, 4.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v65, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v63
        s_wait_alu 0xfffd
        v_cndmask_b32 v66, v66, v64, vcc_lo
        v_mul_f32 v66, v61, v66
        v_and_b32 v67, s21, v25
        v_cmp_neq_f32 vcc_lo, 0, v66
        s_wait_alu 0xfffd
        v_cndmask_b32 v67, 0, v67, vcc_lo
        v_or_b32 v25, v66, v67
        // narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7
        v_cvt_pk_rtz_f16_f32 v28, v10, v12
        v_cvt_pk_rtz_f16_f32 v29, v11, v13
        v_cvt_pk_rtz_f16_f32 v30, v14, v16
        v_cvt_pk_rtz_f16_f32 v31, v15, v17
        v_cvt_pk_rtz_f16_f32 v32, v18, v20
        v_cvt_pk_rtz_f16_f32 v33, v19, v21
        v_cvt_pk_rtz_f16_f32 v34, v22, v24
        v_cvt_pk_rtz_f16_f32 v35, v23, v25
        // the block's place in the tile: its half's first column over sixteen times 512,
        // plus sixteen bytes a token
        v_lshlrev_b32 v9, 4, v4
        v_add_u32 v9, s17, v9
        v_lshrrev_b32 v9, 4, v9
        v_lshlrev_b32 v9, 9, v9
        v_lshlrev_b32 v26, 4, v3
        v_add_u32 v9, v26, v9
        v_add_u32 v9, s47, v9
        global_store_dwordx4 v9, v[28:31], s[4:5]
        global_store_dwordx4 v9, v[32:35], s[4:5] offset:256
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
.Lgluend:
        s_endpgm
