// =============================================================================
// File: mxfp4_gemm_f16_t16_glu_gfx1201_v1.s
// Description: gfx1201 MXFP4 gate and up products over one sixteen-token tile on half-precision WMMA, software-pipelined as the sixteen-token tile is, with the gated activation and its dynamic MXFP4 quantization as the epilogue: thirty-two features a workgroup, the four accumulators met in the group segment and the block formed by SiluHalfMx's instructions.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_gemm_f16_t16_glu_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_load_dword s32, s[0:1], 0x68
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_load_dword s38, s[0:1], 0x30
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
        s_lshl_b32 s19, s15, 4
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
        // waves two and three walk the up projection's rows, the same rows of it
        v_readfirstlane_b32 s46, v2
        s_cmp_ge_u32 s46, 2
        s_cselect_b64 s[6:7], s[44:45], s[6:7]
        v_and_b32 v42, 1, v2
        v_mul_u32_u24 v40, 16, v42
        v_add_u32 v40, s17, v40
        v_lshrrev_b32 v41, 2, v2
        v_mul_u32_u24 v41, 16, v41
        v_add_u32 v41, s19, v41
        // this lane's row's step zero, and its half of every group's codes after the scales
        v_lshlrev_b32 v43, 6, v4
        v_add_u32 v42, v40, v3
        v_lshrrev_b32 v44, s25, v42
        v_mul_lo_u32 v37, s18, v44
        v_and_b32 v44, s27, v42
        v_mul_u32_u24 v44, 136, v44
        v_add_u32 v37, v44, v37
        v_add_u32 v38, v43, v37
        // The lane-major tile: sixteen bytes a lane in each 512-byte matrix step, the
        // tile row of this wave's sixteen tokens at its own stride.
        s_mul_i32 s20, s10, 8192
        v_lshlrev_b32 v44, 4, v1
        v_lshrrev_b32 v45, 4, v41
        v_mul_lo_u32 v39, s20, v45
        v_add_u32 v39, v39, v44
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0
        v_mov_b32 v14, 0
        v_mov_b32 v15, 0
        v_mov_b32 v16, 0
        v_mov_b32 v17, 0
        v_mov_b32 v18, 0
        v_mov_b32 v19, 0
        // the prologue: W(0), W(1), A(0), W(2), in the order the loop's waits count on
        s_mov_b32 s21, 0
        s_mov_b32 s31, 1
        s_wait_alu 0xfffe
        s_min_u32 s29, s21, s28
        s_mul_i32 s29, s29, s26
        v_add_u32 v46, s29, v37
        v_add_u32 v47, s29, v38
        global_load_dwordx2 v[52:53], v46, s[6:7]
        global_load_dwordx4 v[54:57], v47, s[6:7] offset:8
        global_load_dwordx4 v[58:61], v47, s[6:7] offset:24
        global_load_dwordx4 v[62:65], v47, s[6:7] offset:40
        global_load_dwordx4 v[66:69], v47, s[6:7] offset:56
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v46, s29, v37
        v_add_u32 v47, s29, v38
        global_load_dwordx2 v[70:71], v46, s[6:7]
        global_load_dwordx4 v[72:75], v47, s[6:7] offset:8
        global_load_dwordx4 v[76:79], v47, s[6:7] offset:24
        global_load_dwordx4 v[80:83], v47, s[6:7] offset:40
        global_load_dwordx4 v[84:87], v47, s[6:7] offset:56
        s_min_u32 s30, s21, s28
        s_lshl_b32 s30, s30, 13
        v_add_u32 v48, s30, v39
        global_load_dwordx4 v[124:127], v48, s[8:9] offset:0
        global_load_dwordx4 v[128:131], v48, s[8:9] offset:512
        global_load_dwordx4 v[132:135], v48, s[8:9] offset:1024
        global_load_dwordx4 v[136:139], v48, s[8:9] offset:1536
        global_load_dwordx4 v[140:143], v48, s[8:9] offset:2048
        global_load_dwordx4 v[144:147], v48, s[8:9] offset:2560
        global_load_dwordx4 v[148:151], v48, s[8:9] offset:3072
        global_load_dwordx4 v[152:155], v48, s[8:9] offset:3584
        global_load_dwordx4 v[156:159], v48, s[8:9] offset:4096
        global_load_dwordx4 v[160:163], v48, s[8:9] offset:4608
        global_load_dwordx4 v[164:167], v48, s[8:9] offset:5120
        global_load_dwordx4 v[168:171], v48, s[8:9] offset:5632
        global_load_dwordx4 v[172:175], v48, s[8:9] offset:6144
        global_load_dwordx4 v[176:179], v48, s[8:9] offset:6656
        global_load_dwordx4 v[180:183], v48, s[8:9] offset:7168
        global_load_dwordx4 v[184:187], v48, s[8:9] offset:7680
        s_mov_b32 s31, 2
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v46, s29, v37
        v_add_u32 v47, s29, v38
        global_load_dwordx2 v[88:89], v46, s[6:7]
        global_load_dwordx4 v[90:93], v47, s[6:7] offset:8
        global_load_dwordx4 v[94:97], v47, s[6:7] offset:24
        global_load_dwordx4 v[98:101], v47, s[6:7] offset:40
        global_load_dwordx4 v[102:105], v47, s[6:7] offset:56
.Lsuperblock:
        // step t = s21 + 0: ask for A(t + 1) and W(t + 3), then wait for A(t) and W(t)
        s_add_u32 s31, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s31, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v48, s30, v39
        global_load_dwordx4 v[188:191], v48, s[8:9] offset:0
        global_load_dwordx4 v[192:195], v48, s[8:9] offset:512
        global_load_dwordx4 v[196:199], v48, s[8:9] offset:1024
        global_load_dwordx4 v[200:203], v48, s[8:9] offset:1536
        global_load_dwordx4 v[204:207], v48, s[8:9] offset:2048
        global_load_dwordx4 v[208:211], v48, s[8:9] offset:2560
        global_load_dwordx4 v[212:215], v48, s[8:9] offset:3072
        global_load_dwordx4 v[216:219], v48, s[8:9] offset:3584
        global_load_dwordx4 v[220:223], v48, s[8:9] offset:4096
        global_load_dwordx4 v[224:227], v48, s[8:9] offset:4608
        global_load_dwordx4 v[228:231], v48, s[8:9] offset:5120
        global_load_dwordx4 v[232:235], v48, s[8:9] offset:5632
        global_load_dwordx4 v[236:239], v48, s[8:9] offset:6144
        global_load_dwordx4 v[240:243], v48, s[8:9] offset:6656
        global_load_dwordx4 v[244:247], v48, s[8:9] offset:7168
        global_load_dwordx4 v[248:251], v48, s[8:9] offset:7680
        s_add_u32 s31, s21, 3
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v46, s29, v37
        v_add_u32 v47, s29, v38
        global_load_dwordx2 v[106:107], v46, s[6:7]
        global_load_dwordx4 v[108:111], v47, s[6:7] offset:8
        global_load_dwordx4 v[112:115], v47, s[6:7] offset:24
        global_load_dwordx4 v[116:119], v47, s[6:7] offset:40
        global_load_dwordx4 v[120:123], v47, s[6:7] offset:56
        s_wait_loadcnt 0x1a
        // a step past the row's last is not summed; a piece of a cut sum ends at a step
        s_add_u32 s31, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s31, s10
        s_cbranch_scc1 .Lstep_end0
.Lstep_body0:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v20, v52, 0, 8
        v_bfe_u32 v21, v52, 8, 8
        v_bfe_u32 v22, v52, 16, 8
        v_bfe_u32 v23, v52, 24, 8
        v_bfe_u32 v24, v53, 0, 8
        v_bfe_u32 v25, v53, 8, 8
        v_bfe_u32 v26, v53, 16, 8
        v_bfe_u32 v27, v53, 24, 8
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_lshlrev_b32 v24, 23, v24
        v_lshlrev_b32 v25, 23, v25
        v_lshlrev_b32 v26, 23, v26
        v_lshlrev_b32 v27, 23, v27
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_mul_f32 v24, s24, v24
        v_mul_f32 v25, s24, v25
        v_mul_f32 v26, s24, v26
        v_mul_f32 v27, s24, v27
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_cvt_f16_f32 v24, v24
        v_cvt_f16_f32 v25, v25
        v_cvt_f16_f32 v26, v26
        v_cvt_f16_f32 v27, v27
        v_lshlrev_b32 v28, 9, v54
        v_lshlrev_b32 v30, 1, v54
        v_lshlrev_b32 v32, 5, v54
        v_lshrrev_b32 v34, 3, v54
        v_lshlrev_b32 v29, 12, v54
        v_lshlrev_b32 v31, 4, v54
        v_lshlrev_b32 v33, 8, v54
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v54
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[124:127], v[12:19]
        v_lshlrev_b32 v28, 9, v55
        v_lshlrev_b32 v30, 1, v55
        v_lshlrev_b32 v32, 5, v55
        v_lshrrev_b32 v34, 3, v55
        v_lshlrev_b32 v29, 12, v55
        v_lshlrev_b32 v31, 4, v55
        v_lshlrev_b32 v33, 8, v55
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v55
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[128:131], v[12:19]
        v_lshlrev_b32 v28, 9, v56
        v_lshlrev_b32 v30, 1, v56
        v_lshlrev_b32 v32, 5, v56
        v_lshrrev_b32 v34, 3, v56
        v_lshlrev_b32 v29, 12, v56
        v_lshlrev_b32 v31, 4, v56
        v_lshlrev_b32 v33, 8, v56
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v56
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[132:135], v[12:19]
        v_lshlrev_b32 v28, 9, v57
        v_lshlrev_b32 v30, 1, v57
        v_lshlrev_b32 v32, 5, v57
        v_lshrrev_b32 v34, 3, v57
        v_lshlrev_b32 v29, 12, v57
        v_lshlrev_b32 v31, 4, v57
        v_lshlrev_b32 v33, 8, v57
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v57
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[136:139], v[12:19]
        v_lshlrev_b32 v28, 9, v58
        v_lshlrev_b32 v30, 1, v58
        v_lshlrev_b32 v32, 5, v58
        v_lshrrev_b32 v34, 3, v58
        v_lshlrev_b32 v29, 12, v58
        v_lshlrev_b32 v31, 4, v58
        v_lshlrev_b32 v33, 8, v58
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v58
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[140:143], v[12:19]
        v_lshlrev_b32 v28, 9, v59
        v_lshlrev_b32 v30, 1, v59
        v_lshlrev_b32 v32, 5, v59
        v_lshrrev_b32 v34, 3, v59
        v_lshlrev_b32 v29, 12, v59
        v_lshlrev_b32 v31, 4, v59
        v_lshlrev_b32 v33, 8, v59
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v59
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[144:147], v[12:19]
        v_lshlrev_b32 v28, 9, v60
        v_lshlrev_b32 v30, 1, v60
        v_lshlrev_b32 v32, 5, v60
        v_lshrrev_b32 v34, 3, v60
        v_lshlrev_b32 v29, 12, v60
        v_lshlrev_b32 v31, 4, v60
        v_lshlrev_b32 v33, 8, v60
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v60
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[148:151], v[12:19]
        v_lshlrev_b32 v28, 9, v61
        v_lshlrev_b32 v30, 1, v61
        v_lshlrev_b32 v32, 5, v61
        v_lshrrev_b32 v34, 3, v61
        v_lshlrev_b32 v29, 12, v61
        v_lshlrev_b32 v31, 4, v61
        v_lshlrev_b32 v33, 8, v61
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v61
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[152:155], v[12:19]
        v_lshlrev_b32 v28, 9, v62
        v_lshlrev_b32 v30, 1, v62
        v_lshlrev_b32 v32, 5, v62
        v_lshrrev_b32 v34, 3, v62
        v_lshlrev_b32 v29, 12, v62
        v_lshlrev_b32 v31, 4, v62
        v_lshlrev_b32 v33, 8, v62
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v62
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[156:159], v[12:19]
        v_lshlrev_b32 v28, 9, v63
        v_lshlrev_b32 v30, 1, v63
        v_lshlrev_b32 v32, 5, v63
        v_lshrrev_b32 v34, 3, v63
        v_lshlrev_b32 v29, 12, v63
        v_lshlrev_b32 v31, 4, v63
        v_lshlrev_b32 v33, 8, v63
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v63
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[160:163], v[12:19]
        v_lshlrev_b32 v28, 9, v64
        v_lshlrev_b32 v30, 1, v64
        v_lshlrev_b32 v32, 5, v64
        v_lshrrev_b32 v34, 3, v64
        v_lshlrev_b32 v29, 12, v64
        v_lshlrev_b32 v31, 4, v64
        v_lshlrev_b32 v33, 8, v64
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v64
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[164:167], v[12:19]
        v_lshlrev_b32 v28, 9, v65
        v_lshlrev_b32 v30, 1, v65
        v_lshlrev_b32 v32, 5, v65
        v_lshrrev_b32 v34, 3, v65
        v_lshlrev_b32 v29, 12, v65
        v_lshlrev_b32 v31, 4, v65
        v_lshlrev_b32 v33, 8, v65
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v65
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[168:171], v[12:19]
        v_lshlrev_b32 v28, 9, v66
        v_lshlrev_b32 v30, 1, v66
        v_lshlrev_b32 v32, 5, v66
        v_lshrrev_b32 v34, 3, v66
        v_lshlrev_b32 v29, 12, v66
        v_lshlrev_b32 v31, 4, v66
        v_lshlrev_b32 v33, 8, v66
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v66
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[172:175], v[12:19]
        v_lshlrev_b32 v28, 9, v67
        v_lshlrev_b32 v30, 1, v67
        v_lshlrev_b32 v32, 5, v67
        v_lshrrev_b32 v34, 3, v67
        v_lshlrev_b32 v29, 12, v67
        v_lshlrev_b32 v31, 4, v67
        v_lshlrev_b32 v33, 8, v67
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v67
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[176:179], v[12:19]
        v_lshlrev_b32 v28, 9, v68
        v_lshlrev_b32 v30, 1, v68
        v_lshlrev_b32 v32, 5, v68
        v_lshrrev_b32 v34, 3, v68
        v_lshlrev_b32 v29, 12, v68
        v_lshlrev_b32 v31, 4, v68
        v_lshlrev_b32 v33, 8, v68
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v68
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[180:183], v[12:19]
        v_lshlrev_b32 v28, 9, v69
        v_lshlrev_b32 v30, 1, v69
        v_lshlrev_b32 v32, 5, v69
        v_lshrrev_b32 v34, 3, v69
        v_lshlrev_b32 v29, 12, v69
        v_lshlrev_b32 v31, 4, v69
        v_lshlrev_b32 v33, 8, v69
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v69
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[184:187], v[12:19]
.Lstep_end0:
        // step t = s21 + 1: ask for A(t + 1) and W(t + 3), then wait for A(t) and W(t)
        s_add_u32 s31, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s30, s31, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v48, s30, v39
        global_load_dwordx4 v[124:127], v48, s[8:9] offset:0
        global_load_dwordx4 v[128:131], v48, s[8:9] offset:512
        global_load_dwordx4 v[132:135], v48, s[8:9] offset:1024
        global_load_dwordx4 v[136:139], v48, s[8:9] offset:1536
        global_load_dwordx4 v[140:143], v48, s[8:9] offset:2048
        global_load_dwordx4 v[144:147], v48, s[8:9] offset:2560
        global_load_dwordx4 v[148:151], v48, s[8:9] offset:3072
        global_load_dwordx4 v[152:155], v48, s[8:9] offset:3584
        global_load_dwordx4 v[156:159], v48, s[8:9] offset:4096
        global_load_dwordx4 v[160:163], v48, s[8:9] offset:4608
        global_load_dwordx4 v[164:167], v48, s[8:9] offset:5120
        global_load_dwordx4 v[168:171], v48, s[8:9] offset:5632
        global_load_dwordx4 v[172:175], v48, s[8:9] offset:6144
        global_load_dwordx4 v[176:179], v48, s[8:9] offset:6656
        global_load_dwordx4 v[180:183], v48, s[8:9] offset:7168
        global_load_dwordx4 v[184:187], v48, s[8:9] offset:7680
        s_add_u32 s31, s21, 4
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v46, s29, v37
        v_add_u32 v47, s29, v38
        global_load_dwordx2 v[52:53], v46, s[6:7]
        global_load_dwordx4 v[54:57], v47, s[6:7] offset:8
        global_load_dwordx4 v[58:61], v47, s[6:7] offset:24
        global_load_dwordx4 v[62:65], v47, s[6:7] offset:40
        global_load_dwordx4 v[66:69], v47, s[6:7] offset:56
        s_wait_loadcnt 0x1a
        // a step past the row's last is not summed; a piece of a cut sum ends at a step
        s_add_u32 s31, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s31, s10
        s_cbranch_scc1 .Lstep_end1
.Lstep_body1:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v20, v70, 0, 8
        v_bfe_u32 v21, v70, 8, 8
        v_bfe_u32 v22, v70, 16, 8
        v_bfe_u32 v23, v70, 24, 8
        v_bfe_u32 v24, v71, 0, 8
        v_bfe_u32 v25, v71, 8, 8
        v_bfe_u32 v26, v71, 16, 8
        v_bfe_u32 v27, v71, 24, 8
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_lshlrev_b32 v24, 23, v24
        v_lshlrev_b32 v25, 23, v25
        v_lshlrev_b32 v26, 23, v26
        v_lshlrev_b32 v27, 23, v27
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_mul_f32 v24, s24, v24
        v_mul_f32 v25, s24, v25
        v_mul_f32 v26, s24, v26
        v_mul_f32 v27, s24, v27
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_cvt_f16_f32 v24, v24
        v_cvt_f16_f32 v25, v25
        v_cvt_f16_f32 v26, v26
        v_cvt_f16_f32 v27, v27
        v_lshlrev_b32 v28, 9, v72
        v_lshlrev_b32 v30, 1, v72
        v_lshlrev_b32 v32, 5, v72
        v_lshrrev_b32 v34, 3, v72
        v_lshlrev_b32 v29, 12, v72
        v_lshlrev_b32 v31, 4, v72
        v_lshlrev_b32 v33, 8, v72
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v72
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[188:191], v[12:19]
        v_lshlrev_b32 v28, 9, v73
        v_lshlrev_b32 v30, 1, v73
        v_lshlrev_b32 v32, 5, v73
        v_lshrrev_b32 v34, 3, v73
        v_lshlrev_b32 v29, 12, v73
        v_lshlrev_b32 v31, 4, v73
        v_lshlrev_b32 v33, 8, v73
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v73
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[192:195], v[12:19]
        v_lshlrev_b32 v28, 9, v74
        v_lshlrev_b32 v30, 1, v74
        v_lshlrev_b32 v32, 5, v74
        v_lshrrev_b32 v34, 3, v74
        v_lshlrev_b32 v29, 12, v74
        v_lshlrev_b32 v31, 4, v74
        v_lshlrev_b32 v33, 8, v74
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v74
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[196:199], v[12:19]
        v_lshlrev_b32 v28, 9, v75
        v_lshlrev_b32 v30, 1, v75
        v_lshlrev_b32 v32, 5, v75
        v_lshrrev_b32 v34, 3, v75
        v_lshlrev_b32 v29, 12, v75
        v_lshlrev_b32 v31, 4, v75
        v_lshlrev_b32 v33, 8, v75
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v75
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[200:203], v[12:19]
        v_lshlrev_b32 v28, 9, v76
        v_lshlrev_b32 v30, 1, v76
        v_lshlrev_b32 v32, 5, v76
        v_lshrrev_b32 v34, 3, v76
        v_lshlrev_b32 v29, 12, v76
        v_lshlrev_b32 v31, 4, v76
        v_lshlrev_b32 v33, 8, v76
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v76
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[204:207], v[12:19]
        v_lshlrev_b32 v28, 9, v77
        v_lshlrev_b32 v30, 1, v77
        v_lshlrev_b32 v32, 5, v77
        v_lshrrev_b32 v34, 3, v77
        v_lshlrev_b32 v29, 12, v77
        v_lshlrev_b32 v31, 4, v77
        v_lshlrev_b32 v33, 8, v77
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v77
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[208:211], v[12:19]
        v_lshlrev_b32 v28, 9, v78
        v_lshlrev_b32 v30, 1, v78
        v_lshlrev_b32 v32, 5, v78
        v_lshrrev_b32 v34, 3, v78
        v_lshlrev_b32 v29, 12, v78
        v_lshlrev_b32 v31, 4, v78
        v_lshlrev_b32 v33, 8, v78
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v78
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[212:215], v[12:19]
        v_lshlrev_b32 v28, 9, v79
        v_lshlrev_b32 v30, 1, v79
        v_lshlrev_b32 v32, 5, v79
        v_lshrrev_b32 v34, 3, v79
        v_lshlrev_b32 v29, 12, v79
        v_lshlrev_b32 v31, 4, v79
        v_lshlrev_b32 v33, 8, v79
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v79
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[216:219], v[12:19]
        v_lshlrev_b32 v28, 9, v80
        v_lshlrev_b32 v30, 1, v80
        v_lshlrev_b32 v32, 5, v80
        v_lshrrev_b32 v34, 3, v80
        v_lshlrev_b32 v29, 12, v80
        v_lshlrev_b32 v31, 4, v80
        v_lshlrev_b32 v33, 8, v80
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v80
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[220:223], v[12:19]
        v_lshlrev_b32 v28, 9, v81
        v_lshlrev_b32 v30, 1, v81
        v_lshlrev_b32 v32, 5, v81
        v_lshrrev_b32 v34, 3, v81
        v_lshlrev_b32 v29, 12, v81
        v_lshlrev_b32 v31, 4, v81
        v_lshlrev_b32 v33, 8, v81
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v81
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[224:227], v[12:19]
        v_lshlrev_b32 v28, 9, v82
        v_lshlrev_b32 v30, 1, v82
        v_lshlrev_b32 v32, 5, v82
        v_lshrrev_b32 v34, 3, v82
        v_lshlrev_b32 v29, 12, v82
        v_lshlrev_b32 v31, 4, v82
        v_lshlrev_b32 v33, 8, v82
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v82
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[228:231], v[12:19]
        v_lshlrev_b32 v28, 9, v83
        v_lshlrev_b32 v30, 1, v83
        v_lshlrev_b32 v32, 5, v83
        v_lshrrev_b32 v34, 3, v83
        v_lshlrev_b32 v29, 12, v83
        v_lshlrev_b32 v31, 4, v83
        v_lshlrev_b32 v33, 8, v83
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v83
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[232:235], v[12:19]
        v_lshlrev_b32 v28, 9, v84
        v_lshlrev_b32 v30, 1, v84
        v_lshlrev_b32 v32, 5, v84
        v_lshrrev_b32 v34, 3, v84
        v_lshlrev_b32 v29, 12, v84
        v_lshlrev_b32 v31, 4, v84
        v_lshlrev_b32 v33, 8, v84
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v84
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[236:239], v[12:19]
        v_lshlrev_b32 v28, 9, v85
        v_lshlrev_b32 v30, 1, v85
        v_lshlrev_b32 v32, 5, v85
        v_lshrrev_b32 v34, 3, v85
        v_lshlrev_b32 v29, 12, v85
        v_lshlrev_b32 v31, 4, v85
        v_lshlrev_b32 v33, 8, v85
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v85
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[240:243], v[12:19]
        v_lshlrev_b32 v28, 9, v86
        v_lshlrev_b32 v30, 1, v86
        v_lshlrev_b32 v32, 5, v86
        v_lshrrev_b32 v34, 3, v86
        v_lshlrev_b32 v29, 12, v86
        v_lshlrev_b32 v31, 4, v86
        v_lshlrev_b32 v33, 8, v86
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v86
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[244:247], v[12:19]
        v_lshlrev_b32 v28, 9, v87
        v_lshlrev_b32 v30, 1, v87
        v_lshlrev_b32 v32, 5, v87
        v_lshrrev_b32 v34, 3, v87
        v_lshlrev_b32 v29, 12, v87
        v_lshlrev_b32 v31, 4, v87
        v_lshlrev_b32 v33, 8, v87
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v87
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[248:251], v[12:19]
.Lstep_end1:
        // step t = s21 + 2: ask for A(t + 1) and W(t + 3), then wait for A(t) and W(t)
        s_add_u32 s31, s21, 3
        s_wait_alu 0xfffe
        s_min_u32 s30, s31, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v48, s30, v39
        global_load_dwordx4 v[188:191], v48, s[8:9] offset:0
        global_load_dwordx4 v[192:195], v48, s[8:9] offset:512
        global_load_dwordx4 v[196:199], v48, s[8:9] offset:1024
        global_load_dwordx4 v[200:203], v48, s[8:9] offset:1536
        global_load_dwordx4 v[204:207], v48, s[8:9] offset:2048
        global_load_dwordx4 v[208:211], v48, s[8:9] offset:2560
        global_load_dwordx4 v[212:215], v48, s[8:9] offset:3072
        global_load_dwordx4 v[216:219], v48, s[8:9] offset:3584
        global_load_dwordx4 v[220:223], v48, s[8:9] offset:4096
        global_load_dwordx4 v[224:227], v48, s[8:9] offset:4608
        global_load_dwordx4 v[228:231], v48, s[8:9] offset:5120
        global_load_dwordx4 v[232:235], v48, s[8:9] offset:5632
        global_load_dwordx4 v[236:239], v48, s[8:9] offset:6144
        global_load_dwordx4 v[240:243], v48, s[8:9] offset:6656
        global_load_dwordx4 v[244:247], v48, s[8:9] offset:7168
        global_load_dwordx4 v[248:251], v48, s[8:9] offset:7680
        s_add_u32 s31, s21, 5
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v46, s29, v37
        v_add_u32 v47, s29, v38
        global_load_dwordx2 v[70:71], v46, s[6:7]
        global_load_dwordx4 v[72:75], v47, s[6:7] offset:8
        global_load_dwordx4 v[76:79], v47, s[6:7] offset:24
        global_load_dwordx4 v[80:83], v47, s[6:7] offset:40
        global_load_dwordx4 v[84:87], v47, s[6:7] offset:56
        s_wait_loadcnt 0x1a
        // a step past the row's last is not summed; a piece of a cut sum ends at a step
        s_add_u32 s31, s21, 2
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s31, s10
        s_cbranch_scc1 .Lstep_end2
.Lstep_body2:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v20, v88, 0, 8
        v_bfe_u32 v21, v88, 8, 8
        v_bfe_u32 v22, v88, 16, 8
        v_bfe_u32 v23, v88, 24, 8
        v_bfe_u32 v24, v89, 0, 8
        v_bfe_u32 v25, v89, 8, 8
        v_bfe_u32 v26, v89, 16, 8
        v_bfe_u32 v27, v89, 24, 8
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_lshlrev_b32 v24, 23, v24
        v_lshlrev_b32 v25, 23, v25
        v_lshlrev_b32 v26, 23, v26
        v_lshlrev_b32 v27, 23, v27
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_mul_f32 v24, s24, v24
        v_mul_f32 v25, s24, v25
        v_mul_f32 v26, s24, v26
        v_mul_f32 v27, s24, v27
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_cvt_f16_f32 v24, v24
        v_cvt_f16_f32 v25, v25
        v_cvt_f16_f32 v26, v26
        v_cvt_f16_f32 v27, v27
        v_lshlrev_b32 v28, 9, v90
        v_lshlrev_b32 v30, 1, v90
        v_lshlrev_b32 v32, 5, v90
        v_lshrrev_b32 v34, 3, v90
        v_lshlrev_b32 v29, 12, v90
        v_lshlrev_b32 v31, 4, v90
        v_lshlrev_b32 v33, 8, v90
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v90
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[124:127], v[12:19]
        v_lshlrev_b32 v28, 9, v91
        v_lshlrev_b32 v30, 1, v91
        v_lshlrev_b32 v32, 5, v91
        v_lshrrev_b32 v34, 3, v91
        v_lshlrev_b32 v29, 12, v91
        v_lshlrev_b32 v31, 4, v91
        v_lshlrev_b32 v33, 8, v91
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v91
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[128:131], v[12:19]
        v_lshlrev_b32 v28, 9, v92
        v_lshlrev_b32 v30, 1, v92
        v_lshlrev_b32 v32, 5, v92
        v_lshrrev_b32 v34, 3, v92
        v_lshlrev_b32 v29, 12, v92
        v_lshlrev_b32 v31, 4, v92
        v_lshlrev_b32 v33, 8, v92
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v92
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[132:135], v[12:19]
        v_lshlrev_b32 v28, 9, v93
        v_lshlrev_b32 v30, 1, v93
        v_lshlrev_b32 v32, 5, v93
        v_lshrrev_b32 v34, 3, v93
        v_lshlrev_b32 v29, 12, v93
        v_lshlrev_b32 v31, 4, v93
        v_lshlrev_b32 v33, 8, v93
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v93
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[136:139], v[12:19]
        v_lshlrev_b32 v28, 9, v94
        v_lshlrev_b32 v30, 1, v94
        v_lshlrev_b32 v32, 5, v94
        v_lshrrev_b32 v34, 3, v94
        v_lshlrev_b32 v29, 12, v94
        v_lshlrev_b32 v31, 4, v94
        v_lshlrev_b32 v33, 8, v94
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v94
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[140:143], v[12:19]
        v_lshlrev_b32 v28, 9, v95
        v_lshlrev_b32 v30, 1, v95
        v_lshlrev_b32 v32, 5, v95
        v_lshrrev_b32 v34, 3, v95
        v_lshlrev_b32 v29, 12, v95
        v_lshlrev_b32 v31, 4, v95
        v_lshlrev_b32 v33, 8, v95
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v95
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[144:147], v[12:19]
        v_lshlrev_b32 v28, 9, v96
        v_lshlrev_b32 v30, 1, v96
        v_lshlrev_b32 v32, 5, v96
        v_lshrrev_b32 v34, 3, v96
        v_lshlrev_b32 v29, 12, v96
        v_lshlrev_b32 v31, 4, v96
        v_lshlrev_b32 v33, 8, v96
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v96
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[148:151], v[12:19]
        v_lshlrev_b32 v28, 9, v97
        v_lshlrev_b32 v30, 1, v97
        v_lshlrev_b32 v32, 5, v97
        v_lshrrev_b32 v34, 3, v97
        v_lshlrev_b32 v29, 12, v97
        v_lshlrev_b32 v31, 4, v97
        v_lshlrev_b32 v33, 8, v97
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v97
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[152:155], v[12:19]
        v_lshlrev_b32 v28, 9, v98
        v_lshlrev_b32 v30, 1, v98
        v_lshlrev_b32 v32, 5, v98
        v_lshrrev_b32 v34, 3, v98
        v_lshlrev_b32 v29, 12, v98
        v_lshlrev_b32 v31, 4, v98
        v_lshlrev_b32 v33, 8, v98
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v98
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[156:159], v[12:19]
        v_lshlrev_b32 v28, 9, v99
        v_lshlrev_b32 v30, 1, v99
        v_lshlrev_b32 v32, 5, v99
        v_lshrrev_b32 v34, 3, v99
        v_lshlrev_b32 v29, 12, v99
        v_lshlrev_b32 v31, 4, v99
        v_lshlrev_b32 v33, 8, v99
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v99
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[160:163], v[12:19]
        v_lshlrev_b32 v28, 9, v100
        v_lshlrev_b32 v30, 1, v100
        v_lshlrev_b32 v32, 5, v100
        v_lshrrev_b32 v34, 3, v100
        v_lshlrev_b32 v29, 12, v100
        v_lshlrev_b32 v31, 4, v100
        v_lshlrev_b32 v33, 8, v100
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v100
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[164:167], v[12:19]
        v_lshlrev_b32 v28, 9, v101
        v_lshlrev_b32 v30, 1, v101
        v_lshlrev_b32 v32, 5, v101
        v_lshrrev_b32 v34, 3, v101
        v_lshlrev_b32 v29, 12, v101
        v_lshlrev_b32 v31, 4, v101
        v_lshlrev_b32 v33, 8, v101
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v101
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[168:171], v[12:19]
        v_lshlrev_b32 v28, 9, v102
        v_lshlrev_b32 v30, 1, v102
        v_lshlrev_b32 v32, 5, v102
        v_lshrrev_b32 v34, 3, v102
        v_lshlrev_b32 v29, 12, v102
        v_lshlrev_b32 v31, 4, v102
        v_lshlrev_b32 v33, 8, v102
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v102
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[172:175], v[12:19]
        v_lshlrev_b32 v28, 9, v103
        v_lshlrev_b32 v30, 1, v103
        v_lshlrev_b32 v32, 5, v103
        v_lshrrev_b32 v34, 3, v103
        v_lshlrev_b32 v29, 12, v103
        v_lshlrev_b32 v31, 4, v103
        v_lshlrev_b32 v33, 8, v103
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v103
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[176:179], v[12:19]
        v_lshlrev_b32 v28, 9, v104
        v_lshlrev_b32 v30, 1, v104
        v_lshlrev_b32 v32, 5, v104
        v_lshrrev_b32 v34, 3, v104
        v_lshlrev_b32 v29, 12, v104
        v_lshlrev_b32 v31, 4, v104
        v_lshlrev_b32 v33, 8, v104
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v104
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[180:183], v[12:19]
        v_lshlrev_b32 v28, 9, v105
        v_lshlrev_b32 v30, 1, v105
        v_lshlrev_b32 v32, 5, v105
        v_lshrrev_b32 v34, 3, v105
        v_lshlrev_b32 v29, 12, v105
        v_lshlrev_b32 v31, 4, v105
        v_lshlrev_b32 v33, 8, v105
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v105
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[184:187], v[12:19]
.Lstep_end2:
        // step t = s21 + 3: ask for A(t + 1) and W(t + 3), then wait for A(t) and W(t)
        s_add_u32 s31, s21, 4
        s_wait_alu 0xfffe
        s_min_u32 s30, s31, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v48, s30, v39
        global_load_dwordx4 v[124:127], v48, s[8:9] offset:0
        global_load_dwordx4 v[128:131], v48, s[8:9] offset:512
        global_load_dwordx4 v[132:135], v48, s[8:9] offset:1024
        global_load_dwordx4 v[136:139], v48, s[8:9] offset:1536
        global_load_dwordx4 v[140:143], v48, s[8:9] offset:2048
        global_load_dwordx4 v[144:147], v48, s[8:9] offset:2560
        global_load_dwordx4 v[148:151], v48, s[8:9] offset:3072
        global_load_dwordx4 v[152:155], v48, s[8:9] offset:3584
        global_load_dwordx4 v[156:159], v48, s[8:9] offset:4096
        global_load_dwordx4 v[160:163], v48, s[8:9] offset:4608
        global_load_dwordx4 v[164:167], v48, s[8:9] offset:5120
        global_load_dwordx4 v[168:171], v48, s[8:9] offset:5632
        global_load_dwordx4 v[172:175], v48, s[8:9] offset:6144
        global_load_dwordx4 v[176:179], v48, s[8:9] offset:6656
        global_load_dwordx4 v[180:183], v48, s[8:9] offset:7168
        global_load_dwordx4 v[184:187], v48, s[8:9] offset:7680
        s_add_u32 s31, s21, 6
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v46, s29, v37
        v_add_u32 v47, s29, v38
        global_load_dwordx2 v[88:89], v46, s[6:7]
        global_load_dwordx4 v[90:93], v47, s[6:7] offset:8
        global_load_dwordx4 v[94:97], v47, s[6:7] offset:24
        global_load_dwordx4 v[98:101], v47, s[6:7] offset:40
        global_load_dwordx4 v[102:105], v47, s[6:7] offset:56
        s_wait_loadcnt 0x1a
        // a step past the row's last is not summed; a piece of a cut sum ends at a step
        s_add_u32 s31, s21, 3
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s31, s10
        s_cbranch_scc1 .Lstep_end3
.Lstep_body3:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v20, v106, 0, 8
        v_bfe_u32 v21, v106, 8, 8
        v_bfe_u32 v22, v106, 16, 8
        v_bfe_u32 v23, v106, 24, 8
        v_bfe_u32 v24, v107, 0, 8
        v_bfe_u32 v25, v107, 8, 8
        v_bfe_u32 v26, v107, 16, 8
        v_bfe_u32 v27, v107, 24, 8
        v_lshlrev_b32 v20, 23, v20
        v_lshlrev_b32 v21, 23, v21
        v_lshlrev_b32 v22, 23, v22
        v_lshlrev_b32 v23, 23, v23
        v_lshlrev_b32 v24, 23, v24
        v_lshlrev_b32 v25, 23, v25
        v_lshlrev_b32 v26, 23, v26
        v_lshlrev_b32 v27, 23, v27
        v_mul_f32 v20, s24, v20
        v_mul_f32 v21, s24, v21
        v_mul_f32 v22, s24, v22
        v_mul_f32 v23, s24, v23
        v_mul_f32 v24, s24, v24
        v_mul_f32 v25, s24, v25
        v_mul_f32 v26, s24, v26
        v_mul_f32 v27, s24, v27
        v_cvt_f16_f32 v20, v20
        v_cvt_f16_f32 v21, v21
        v_cvt_f16_f32 v22, v22
        v_cvt_f16_f32 v23, v23
        v_cvt_f16_f32 v24, v24
        v_cvt_f16_f32 v25, v25
        v_cvt_f16_f32 v26, v26
        v_cvt_f16_f32 v27, v27
        v_lshlrev_b32 v28, 9, v108
        v_lshlrev_b32 v30, 1, v108
        v_lshlrev_b32 v32, 5, v108
        v_lshrrev_b32 v34, 3, v108
        v_lshlrev_b32 v29, 12, v108
        v_lshlrev_b32 v31, 4, v108
        v_lshlrev_b32 v33, 8, v108
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v108
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[188:191], v[12:19]
        v_lshlrev_b32 v28, 9, v109
        v_lshlrev_b32 v30, 1, v109
        v_lshlrev_b32 v32, 5, v109
        v_lshrrev_b32 v34, 3, v109
        v_lshlrev_b32 v29, 12, v109
        v_lshlrev_b32 v31, 4, v109
        v_lshlrev_b32 v33, 8, v109
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v109
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v20 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v20 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[192:195], v[12:19]
        v_lshlrev_b32 v28, 9, v110
        v_lshlrev_b32 v30, 1, v110
        v_lshlrev_b32 v32, 5, v110
        v_lshrrev_b32 v34, 3, v110
        v_lshlrev_b32 v29, 12, v110
        v_lshlrev_b32 v31, 4, v110
        v_lshlrev_b32 v33, 8, v110
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v110
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[196:199], v[12:19]
        v_lshlrev_b32 v28, 9, v111
        v_lshlrev_b32 v30, 1, v111
        v_lshlrev_b32 v32, 5, v111
        v_lshrrev_b32 v34, 3, v111
        v_lshlrev_b32 v29, 12, v111
        v_lshlrev_b32 v31, 4, v111
        v_lshlrev_b32 v33, 8, v111
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v111
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v21 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v21 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[200:203], v[12:19]
        v_lshlrev_b32 v28, 9, v112
        v_lshlrev_b32 v30, 1, v112
        v_lshlrev_b32 v32, 5, v112
        v_lshrrev_b32 v34, 3, v112
        v_lshlrev_b32 v29, 12, v112
        v_lshlrev_b32 v31, 4, v112
        v_lshlrev_b32 v33, 8, v112
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v112
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[204:207], v[12:19]
        v_lshlrev_b32 v28, 9, v113
        v_lshlrev_b32 v30, 1, v113
        v_lshlrev_b32 v32, 5, v113
        v_lshrrev_b32 v34, 3, v113
        v_lshlrev_b32 v29, 12, v113
        v_lshlrev_b32 v31, 4, v113
        v_lshlrev_b32 v33, 8, v113
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v113
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v22 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v22 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[208:211], v[12:19]
        v_lshlrev_b32 v28, 9, v114
        v_lshlrev_b32 v30, 1, v114
        v_lshlrev_b32 v32, 5, v114
        v_lshrrev_b32 v34, 3, v114
        v_lshlrev_b32 v29, 12, v114
        v_lshlrev_b32 v31, 4, v114
        v_lshlrev_b32 v33, 8, v114
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v114
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[212:215], v[12:19]
        v_lshlrev_b32 v28, 9, v115
        v_lshlrev_b32 v30, 1, v115
        v_lshlrev_b32 v32, 5, v115
        v_lshrrev_b32 v34, 3, v115
        v_lshlrev_b32 v29, 12, v115
        v_lshlrev_b32 v31, 4, v115
        v_lshlrev_b32 v33, 8, v115
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v115
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v23 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v23 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[216:219], v[12:19]
        v_lshlrev_b32 v28, 9, v116
        v_lshlrev_b32 v30, 1, v116
        v_lshlrev_b32 v32, 5, v116
        v_lshrrev_b32 v34, 3, v116
        v_lshlrev_b32 v29, 12, v116
        v_lshlrev_b32 v31, 4, v116
        v_lshlrev_b32 v33, 8, v116
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v116
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[220:223], v[12:19]
        v_lshlrev_b32 v28, 9, v117
        v_lshlrev_b32 v30, 1, v117
        v_lshlrev_b32 v32, 5, v117
        v_lshrrev_b32 v34, 3, v117
        v_lshlrev_b32 v29, 12, v117
        v_lshlrev_b32 v31, 4, v117
        v_lshlrev_b32 v33, 8, v117
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v117
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v24 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v24 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[224:227], v[12:19]
        v_lshlrev_b32 v28, 9, v118
        v_lshlrev_b32 v30, 1, v118
        v_lshlrev_b32 v32, 5, v118
        v_lshrrev_b32 v34, 3, v118
        v_lshlrev_b32 v29, 12, v118
        v_lshlrev_b32 v31, 4, v118
        v_lshlrev_b32 v33, 8, v118
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v118
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[228:231], v[12:19]
        v_lshlrev_b32 v28, 9, v119
        v_lshlrev_b32 v30, 1, v119
        v_lshlrev_b32 v32, 5, v119
        v_lshrrev_b32 v34, 3, v119
        v_lshlrev_b32 v29, 12, v119
        v_lshlrev_b32 v31, 4, v119
        v_lshlrev_b32 v33, 8, v119
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v119
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v25 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v25 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[232:235], v[12:19]
        v_lshlrev_b32 v28, 9, v120
        v_lshlrev_b32 v30, 1, v120
        v_lshlrev_b32 v32, 5, v120
        v_lshrrev_b32 v34, 3, v120
        v_lshlrev_b32 v29, 12, v120
        v_lshlrev_b32 v31, 4, v120
        v_lshlrev_b32 v33, 8, v120
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v120
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[236:239], v[12:19]
        v_lshlrev_b32 v28, 9, v121
        v_lshlrev_b32 v30, 1, v121
        v_lshlrev_b32 v32, 5, v121
        v_lshrrev_b32 v34, 3, v121
        v_lshlrev_b32 v29, 12, v121
        v_lshlrev_b32 v31, 4, v121
        v_lshlrev_b32 v33, 8, v121
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v121
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v26 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v26 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[240:243], v[12:19]
        v_lshlrev_b32 v28, 9, v122
        v_lshlrev_b32 v30, 1, v122
        v_lshlrev_b32 v32, 5, v122
        v_lshrrev_b32 v34, 3, v122
        v_lshlrev_b32 v29, 12, v122
        v_lshlrev_b32 v31, 4, v122
        v_lshlrev_b32 v33, 8, v122
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v122
        v_and_or_b32 v8, v28, s22, v29
        v_and_or_b32 v9, v30, s22, v31
        v_and_or_b32 v10, v32, s22, v33
        v_and_or_b32 v11, v34, s22, v35
        v_pk_mul_f16 v8, v8, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[8:11], v[244:247], v[12:19]
        v_lshlrev_b32 v28, 9, v123
        v_lshlrev_b32 v30, 1, v123
        v_lshlrev_b32 v32, 5, v123
        v_lshrrev_b32 v34, 3, v123
        v_lshlrev_b32 v29, 12, v123
        v_lshlrev_b32 v31, 4, v123
        v_lshlrev_b32 v33, 8, v123
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v31
        v_and_b32 v33, s23, v33
        v_and_b32 v35, s23, v123
        v_and_or_b32 v4, v28, s22, v29
        v_and_or_b32 v5, v30, s22, v31
        v_and_or_b32 v6, v32, s22, v33
        v_and_or_b32 v7, v34, s22, v35
        v_pk_mul_f16 v4, v4, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v5, v5, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v6, v6, v27 op_sel_hi:[1,0]
        v_pk_mul_f16 v7, v7, v27 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[12:19], v[4:7], v[248:251], v[12:19]
.Lstep_end3:
        s_add_u32 s21, s21, 4
        s_wait_alu 0xfffe
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsuperblock
        // the loads still out past the last step are clamped re-reads; let them land
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // the lane terms the epilogue reads, again: the loop's second operand bank held v4
        v_and_b32 v1, 31, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        // the workgroup's group of sixteen tokens in the tile: its token tile times the
        // bytes of a group, features * 32 (TF-P02-101; zero for a pass of one tile)
        s_mul_i32 s47, s15, s11
        s_lshl_b32 s47, s47, 5
        // each wave's accumulator, a lane's eight rows of its token, into the segment
        v_lshlrev_b32 v9, 5, v1
        v_lshlrev_b32 v26, 10, v2
        v_add_u32 v9, v26, v9
        ds_store_b128 v9, v[12:15]
        ds_store_b128 v9, v[16:19] offset:16
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        // wave zero forms the blocks; the others are done
        v_readfirstlane_b32 s46, v2
        s_cmp_lg_u32 s46, 0
        s_cbranch_scc1 .Lgluend
        // this lane's sixteen gate rows and sixteen up rows of its token: rows 0-7 of its
        // half's tile from the token's lane, rows 8-15 from the lane sixteen above
        v_lshlrev_b32 v9, 10, v4
        v_lshlrev_b32 v26, 5, v3
        v_add_u32 v9, v26, v9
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
        s_wait_alu 0xfffe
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
