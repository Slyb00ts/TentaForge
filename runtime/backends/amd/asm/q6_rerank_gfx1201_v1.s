// =============================================================================
// File: q6_rerank_gfx1201_v1.s
// Description: Project-owned gfx1201 rerank of a head's candidates over a resident Q6_K head (TF-P02-104, DSpine over a quantized head): one wave a candidate, its Q6_K row decoded as dequantize_row_q6_K does, (d * scale) * (q - 32) in single precision, times the half-precision activation tile the head reads, one fused multiply-add a value in a fixed order and the BF16 rerank's lane sum; the value written beside the candidate and, when asked, over its logit in the row.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q6_rerank_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] values, s[6:7] indices, s[8:9] activation, s[10:11] weights,
        // s12 steps, s13 candidate shift, s14 slice length,
        // s[16:17] scattered logits, s18 their stride
        s_load_dwordx16 s[4:19], s[0:1], 0x0
        s_wait_kmcnt 0x0
        // this wave's candidate: g = workgroup * 4 + wave, its row r = g >> shift
        v_lshrrev_b32 v1, 5, v0
        v_readfirstlane_b32 s20, v1
        s_mov_b32 s21, ttmp9
        s_lshl_b32 s21, s21, 2
        s_add_u32 s21, s21, s20
        s_lshr_b32 s22, s21, s13
        // its slice-local index, one scalar load
        s_lshl_b32 s23, s21, 2
        s_add_u32 s24, s6, s23
        s_addc_u32 s25, s7, 0
        s_load_dword s26, s[24:25], 0x0
        // its slice: (g mod candidates) / 16
        s_lshl_b32 s27, 1, s13
        s_add_i32 s27, s27, -1
        s_and_b32 s27, s21, s27
        s_lshr_b32 s27, s27, 4
        s_wait_kmcnt 0x0
        // s28 the vocabulary index v = slice * length + local
        s_mul_i32 s28, s27, s14
        s_add_u32 s28, s28, s26
        // the head row's step zero: (v >> 5) * steps * 6720 + (v & 31) * 210
        s_lshr_b32 s29, s28, 5
        s_mul_i32 s29, s29, s12
        s_mul_i32 s29, s29, 6720
        s_and_b32 s30, s28, 31
        s_mul_i32 s30, s30, 210
        s_add_u32 s29, s29, s30
        s_add_u32 s10, s10, s29
        s_addc_u32 s11, s11, 0
        // the activation tile's token r: (r >> 4) * steps * 8192 + (r & 15) * 16
        s_lshr_b32 s31, s22, 4
        s_mul_i32 s31, s31, s12
        s_lshl_b32 s31, s31, 13
        s_and_b32 s30, s22, 15
        s_lshl_b32 s30, s30, 4
        s_add_u32 s31, s31, s30
        s_add_u32 s8, s8, s31
        s_addc_u32 s9, s9, 0
        // lane l: half h = l / 16 and group g = l mod 16, its eight elements 16 g + 8 h on;
        // v3 its bytes in a step of the tile, 512 g + 256 h
        v_and_b32 v4, 31, v0
        v_lshrrev_b32 v5, 4, v4
        v_and_b32 v6, 15, v4
        v_lshlrev_b32 v3, 9, v6
        v_lshlrev_b32 v7, 8, v5
        v_add_u32 v3, v3, v7
        // their half n = g / 8 (v7), quarter (g mod 8) / 2 (v1), l mod 32 = 16 (g mod 2) + 8 h (v11)
        v_lshrrev_b32 v7, 3, v6
        v_and_b32 v1, 7, v6
        v_lshrrev_b32 v1, 1, v1
        v_and_b32 v9, 1, v6
        v_lshlrev_b32 v11, 4, v9
        v_lshlrev_b32 v10, 3, v5
        v_add_u32 v11, v11, v10
        // v2 the low nibbles' first byte, 64 n + l + 32 (quarter mod 2)
        v_lshlrev_b32 v2, 6, v7
        v_add_u32 v2, v2, v11
        v_and_b32 v10, 1, v1
        v_lshlrev_b32 v10, 5, v10
        v_add_u32 v2, v2, v10
        // v14 the high bits' first byte, 128 + 32 n + l
        v_lshlrev_b32 v14, 5, v7
        v_add_u32 v14, v14, v11
        v_add_u32 v14, 128, v14
        // v15 the scale's byte, 192 + 8 n + (g mod 2) + 2 quarter
        v_lshlrev_b32 v15, 3, v7
        v_add_u32 v15, v15, v9
        v_lshlrev_b32 v10, 1, v1
        v_add_u32 v15, v15, v10
        v_add_u32 v15, 192, v15
        // v16..v19 the low nibble of byte k of a word at 8 k + 4 (quarter / 2),
        // v20..v23 the high pair at 8 k + 2 quarter
        v_lshrrev_b32 v9, 1, v1
        v_lshlrev_b32 v9, 2, v9
        v_lshlrev_b32 v10, 1, v1
        v_add_u32 v16, 0, v9
        v_add_u32 v20, 0, v10
        v_add_u32 v17, 8, v9
        v_add_u32 v21, 8, v10
        v_add_u32 v18, 16, v9
        v_add_u32 v22, 16, v10
        v_add_u32 v19, 24, v9
        v_add_u32 v23, 24, v10
        v_mov_b32 v8, 0
        // s32 the step a batch starts at
        s_mov_b32 s32, 0
.Lbatch:
        // step s32 + 0: its low and high bytes, its scale and d, and its activations
        s_add_u32 s33, s32, 0
        s_mul_i32 s34, s33, 6720
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx2 v[30:31], v9, s[10:11]
        v_add_u32 v10, s34, v14
        global_load_dwordx2 v[32:33], v10, s[10:11]
        v_add_u32 v12, s34, v15
        global_load_u8 v34, v12, s[10:11]
        v_mov_b32 v13, s34
        global_load_u16 v35, v13, s[10:11] offset:208
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v24, s35, v3
        global_load_dwordx4 v[26:29], v24, s[8:9]
        // step s32 + 1: its low and high bytes, its scale and d, and its activations
        s_add_u32 s33, s32, 1
        s_mul_i32 s34, s33, 6720
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx2 v[40:41], v9, s[10:11]
        v_add_u32 v10, s34, v14
        global_load_dwordx2 v[42:43], v10, s[10:11]
        v_add_u32 v12, s34, v15
        global_load_u8 v44, v12, s[10:11]
        v_mov_b32 v13, s34
        global_load_u16 v45, v13, s[10:11] offset:208
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v24, s35, v3
        global_load_dwordx4 v[36:39], v24, s[8:9]
        // step s32 + 2: its low and high bytes, its scale and d, and its activations
        s_add_u32 s33, s32, 2
        s_mul_i32 s34, s33, 6720
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx2 v[50:51], v9, s[10:11]
        v_add_u32 v10, s34, v14
        global_load_dwordx2 v[52:53], v10, s[10:11]
        v_add_u32 v12, s34, v15
        global_load_u8 v54, v12, s[10:11]
        v_mov_b32 v13, s34
        global_load_u16 v55, v13, s[10:11] offset:208
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v24, s35, v3
        global_load_dwordx4 v[46:49], v24, s[8:9]
        // step s32 + 3: its low and high bytes, its scale and d, and its activations
        s_add_u32 s33, s32, 3
        s_mul_i32 s34, s33, 6720
        s_wait_alu 0xfffe
        v_add_u32 v9, s34, v2
        global_load_dwordx2 v[60:61], v9, s[10:11]
        v_add_u32 v10, s34, v14
        global_load_dwordx2 v[62:63], v10, s[10:11]
        v_add_u32 v12, s34, v15
        global_load_u8 v64, v12, s[10:11]
        v_mov_b32 v13, s34
        global_load_u16 v65, v13, s[10:11] offset:208
        s_lshl_b32 s35, s33, 13
        s_wait_alu 0xfffe
        v_add_u32 v24, s35, v3
        global_load_dwordx4 v[56:59], v24, s[8:9]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // step 0: d * scale, the scale's byte read signed
        v_cvt_f32_f16 v35, v35
        v_lshlrev_b32 v34, 24, v34
        v_ashrrev_i32 v34, 24, v34
        v_cvt_f32_i32 v34, v34
        v_mul_f32 v35, v35, v34
        // each of the eight: q from its nibble and its pair, (d * scale) * (q - 32),
        // times the activation widened from half precision, added into the sum
        v_bfe_u32 v11, v30, v16, 4
        v_bfe_u32 v25, v32, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_cvt_f32_f16 v12, v26
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v30, v18, 4
        v_bfe_u32 v25, v32, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_lshrrev_b32 v12, 16, v26
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v30, v17, 4
        v_bfe_u32 v25, v32, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_cvt_f32_f16 v12, v27
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v30, v19, 4
        v_bfe_u32 v25, v32, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_lshrrev_b32 v12, 16, v27
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v31, v16, 4
        v_bfe_u32 v25, v33, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_cvt_f32_f16 v12, v28
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v31, v18, 4
        v_bfe_u32 v25, v33, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_lshrrev_b32 v12, 16, v28
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v31, v17, 4
        v_bfe_u32 v25, v33, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_cvt_f32_f16 v12, v29
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v31, v19, 4
        v_bfe_u32 v25, v33, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v35, v11
        v_lshrrev_b32 v12, 16, v29
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        // step 1: d * scale, the scale's byte read signed
        v_cvt_f32_f16 v45, v45
        v_lshlrev_b32 v44, 24, v44
        v_ashrrev_i32 v44, 24, v44
        v_cvt_f32_i32 v44, v44
        v_mul_f32 v45, v45, v44
        // each of the eight: q from its nibble and its pair, (d * scale) * (q - 32),
        // times the activation widened from half precision, added into the sum
        v_bfe_u32 v11, v40, v16, 4
        v_bfe_u32 v25, v42, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_cvt_f32_f16 v12, v36
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v40, v18, 4
        v_bfe_u32 v25, v42, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_lshrrev_b32 v12, 16, v36
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v40, v17, 4
        v_bfe_u32 v25, v42, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_cvt_f32_f16 v12, v37
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v40, v19, 4
        v_bfe_u32 v25, v42, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_lshrrev_b32 v12, 16, v37
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v41, v16, 4
        v_bfe_u32 v25, v43, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_cvt_f32_f16 v12, v38
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v41, v18, 4
        v_bfe_u32 v25, v43, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_lshrrev_b32 v12, 16, v38
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v41, v17, 4
        v_bfe_u32 v25, v43, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_cvt_f32_f16 v12, v39
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v41, v19, 4
        v_bfe_u32 v25, v43, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v45, v11
        v_lshrrev_b32 v12, 16, v39
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        // step 2: d * scale, the scale's byte read signed
        v_cvt_f32_f16 v55, v55
        v_lshlrev_b32 v54, 24, v54
        v_ashrrev_i32 v54, 24, v54
        v_cvt_f32_i32 v54, v54
        v_mul_f32 v55, v55, v54
        // each of the eight: q from its nibble and its pair, (d * scale) * (q - 32),
        // times the activation widened from half precision, added into the sum
        v_bfe_u32 v11, v50, v16, 4
        v_bfe_u32 v25, v52, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_cvt_f32_f16 v12, v46
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v50, v18, 4
        v_bfe_u32 v25, v52, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_lshrrev_b32 v12, 16, v46
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v50, v17, 4
        v_bfe_u32 v25, v52, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_cvt_f32_f16 v12, v47
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v50, v19, 4
        v_bfe_u32 v25, v52, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_lshrrev_b32 v12, 16, v47
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v51, v16, 4
        v_bfe_u32 v25, v53, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_cvt_f32_f16 v12, v48
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v51, v18, 4
        v_bfe_u32 v25, v53, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_lshrrev_b32 v12, 16, v48
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v51, v17, 4
        v_bfe_u32 v25, v53, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_cvt_f32_f16 v12, v49
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v51, v19, 4
        v_bfe_u32 v25, v53, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v55, v11
        v_lshrrev_b32 v12, 16, v49
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        // step 3: d * scale, the scale's byte read signed
        v_cvt_f32_f16 v65, v65
        v_lshlrev_b32 v64, 24, v64
        v_ashrrev_i32 v64, 24, v64
        v_cvt_f32_i32 v64, v64
        v_mul_f32 v65, v65, v64
        // each of the eight: q from its nibble and its pair, (d * scale) * (q - 32),
        // times the activation widened from half precision, added into the sum
        v_bfe_u32 v11, v60, v16, 4
        v_bfe_u32 v25, v62, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_cvt_f32_f16 v12, v56
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v60, v18, 4
        v_bfe_u32 v25, v62, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_lshrrev_b32 v12, 16, v56
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v60, v17, 4
        v_bfe_u32 v25, v62, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_cvt_f32_f16 v12, v57
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v60, v19, 4
        v_bfe_u32 v25, v62, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_lshrrev_b32 v12, 16, v57
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v61, v16, 4
        v_bfe_u32 v25, v63, v20, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_cvt_f32_f16 v12, v58
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v61, v18, 4
        v_bfe_u32 v25, v63, v22, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_lshrrev_b32 v12, 16, v58
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v61, v17, 4
        v_bfe_u32 v25, v63, v21, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_cvt_f32_f16 v12, v59
        v_fmac_f32 v8, v12, v11
        v_bfe_u32 v11, v61, v19, 4
        v_bfe_u32 v25, v63, v23, 2
        v_lshl_or_b32 v11, v25, 4, v11
        v_add_u32 v11, 0xffffffe0, v11
        v_cvt_f32_i32 v11, v11
        v_mul_f32 v11, v65, v11
        v_lshrrev_b32 v12, 16, v59
        v_cvt_f32_f16 v12, v12
        v_fmac_f32 v8, v12, v11
        s_add_u32 s32, s32, 4
        s_cmp_lt_u32 s32, s12
        s_cbranch_scc1 .Lbatch
        // the sum across the wave, over the whole permutation network
        v_mov_b32 v12, v8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_mov_b32 v12, v8 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_mov_b32 v12, v8 row_half_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_mov_b32 v12, v8 row_mirror row_mask:0xf bank_mask:0xf
        v_add_f32 v8, v8, v12
        v_permlanex16_b32 v12, v8, 0, 0
        v_add_f32 v8, v8, v12
        // lane zero writes the value beside the candidate, and over its logit when asked
        v_cmp_eq_u32_e32 vcc_lo, 0, v4
        s_and_saveexec_b32 s36, vcc_lo
        v_mov_b32 v13, s23
        global_store_dword v13, v8, s[4:5]
        s_cmp_eq_u64 s[16:17], 0
        s_cbranch_scc1 .Ldone
        s_mul_i32 s37, s22, s18
        s_lshl_b32 s38, s28, 2
        s_add_u32 s37, s37, s38
        v_mov_b32 v13, s37
        global_store_dword v13, v8, s[16:17]
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_mov_b32 exec_lo, s36
        s_endpgm
