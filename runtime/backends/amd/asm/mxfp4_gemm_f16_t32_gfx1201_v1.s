// =============================================================================
// File: mxfp4_gemm_f16_t32_gfx1201_v1.s
// Description: gfx1201 MXFP4 matrix product of a verify pass or decode batch of up to 32 rows on half-precision WMMA that streams each weight tile once for all of them: a wave holds sixteen rows by one accumulator a sixteen-token tile, each group of sixteen contraction values is unpacked once and feeds every token tile, and the weights are asked for a step and the activations three groups ahead of the group computed. The E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so every output's sum is the sixteen-token tile's bits.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj mxfp4_gemm_f16_t32_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_load_dword s24, s[0:1], 0x60
        s_load_dword s25, s[0:1], 0x78
        s_load_dword s32, s[0:1], 0x68
        // the mirror and the tokens it takes (zero for none)
        s_load_dwordx2 s[34:35], s[0:1], 0x70
        s_load_dword s33, s[0:1], 0x6c
        s_load_dword s37, s[0:1], 0x30
        s_load_dwordx2 s[38:39], s[0:1], 0x38
        s_load_dwordx4 s[56:59], s[0:1], 0x88
        s_wait_kmcnt 0x0
        // the pieces the row's sum is cut into (SPLIT_ARGUMENT): the shorter piece, the
        // pieces one step longer, their count as a power of two, and where piece zero ends
        s_and_b32 s48, 0xffff, s32
        s_bfe_u32 s49, s32, 0x80010
        s_bfe_u32 s50, s32, 0x40018
        s_mov_b32 s51, 0
        s_and_b32 s53, 1, s49
        s_add_u32 s52, s48, s53
        s_cmp_eq_u32 s32, 0
        s_cselect_b32 s52, -1, s52
        // where level zero's pair sums are kept: the output, unless the host names rows
        s_cmp_eq_u64 s[38:39], 0
        s_cselect_b64 s[38:39], s[4:5], s[38:39]
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_and_b32 v3, 15, v1
        v_lshrrev_b32 v4, 4, v1
        s_mov_b32 s14, ttmp9
        s_and_b32 s15, s14, s13
        s_lshr_b32 s16, s14, s12
        s_mul_i32 s17, s16, 32
        s_lshl_b32 s19, s15, 5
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
        v_and_b32 v137, 1, v2
        v_mul_u32_u24 v135, 16, v137
        v_add_u32 v135, s17, v135
        v_mov_b32 v136, s19
        // this lane's row's step zero, and its half of every group's codes after the scales
        v_lshlrev_b32 v138, 6, v4
        v_add_u32 v137, v135, v3
        v_lshrrev_b32 v139, s25, v137
        v_mul_lo_u32 v132, s18, v139
        v_and_b32 v139, s27, v137
        v_mul_u32_u24 v139, 136, v139
        v_add_u32 v132, v139, v132
        v_add_u32 v133, v138, v132
        // sixteen bytes a lane in each 512-byte matrix step of a token tile
        v_lshlrev_b32 v134, 4, v1
        v_mov_b32 v32, 0
        v_mov_b32 v48, 0
        v_mov_b32 v33, 0
        v_mov_b32 v49, 0
        v_mov_b32 v34, 0
        v_mov_b32 v50, 0
        v_mov_b32 v35, 0
        v_mov_b32 v51, 0
        v_mov_b32 v36, 0
        v_mov_b32 v52, 0
        v_mov_b32 v37, 0
        v_mov_b32 v53, 0
        v_mov_b32 v38, 0
        v_mov_b32 v54, 0
        v_mov_b32 v39, 0
        v_mov_b32 v55, 0
        v_mov_b32 v40, 0
        v_mov_b32 v56, 0
        v_mov_b32 v41, 0
        v_mov_b32 v57, 0
        v_mov_b32 v42, 0
        v_mov_b32 v58, 0
        v_mov_b32 v43, 0
        v_mov_b32 v59, 0
        v_mov_b32 v44, 0
        v_mov_b32 v60, 0
        v_mov_b32 v45, 0
        v_mov_b32 v61, 0
        v_mov_b32 v46, 0
        v_mov_b32 v62, 0
        v_mov_b32 v47, 0
        v_mov_b32 v63, 0
        // the prologue: W(0), then the activations of the first groups the ring holds
        s_mov_b32 s21, 0
        s_mov_b32 s31, 0
        s_min_u32 s29, s31, s28
        s_mul_i32 s29, s29, s26
        v_add_u32 v141, s29, v132
        v_add_u32 v142, s29, v133
        global_load_dwordx2 v[64:65], v141, s[6:7]
        global_load_dwordx4 v[66:69], v142, s[6:7] offset:8
        global_load_dwordx4 v[70:73], v142, s[6:7] offset:24
        global_load_dwordx4 v[74:77], v142, s[6:7] offset:40
        global_load_dwordx4 v[78:81], v142, s[6:7] offset:56
        s_mov_b32 s30, 0
        s_min_u32 s30, s30, s28
        s_lshl_b32 s30, s30, 13
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:0
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:0
        s_mov_b32 s30, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:512
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:512
        s_mov_b32 s30, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:1024
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:1024
.Lsteps:
        // step s21 + 0, group 0: ask for the group 3 ahead and the next step's weights, then wait for this one
        s_add_u32 s30, s21, 0
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:1536
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:1536
        s_add_u32 s31, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v141, s29, v132
        v_add_u32 v142, s29, v133
        global_load_dwordx2 v[82:83], v141, s[6:7]
        global_load_dwordx4 v[84:87], v142, s[6:7] offset:8
        global_load_dwordx4 v[88:91], v142, s[6:7] offset:24
        global_load_dwordx4 v[92:95], v142, s[6:7] offset:40
        global_load_dwordx4 v[96:99], v142, s[6:7] offset:56
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_0
        s_cmp_eq_u32 s29, s52
        s_cbranch_scc0 .Lbody0
        s_bitcmp1_b32 s51, 0
        s_cbranch_scc1 .Lodd0
        v_mov_b32 v48, v32
        v_mov_b32 v49, v33
        v_mov_b32 v50, v34
        v_mov_b32 v51, v35
        v_mov_b32 v52, v36
        v_mov_b32 v53, v37
        v_mov_b32 v54, v38
        v_mov_b32 v55, v39
        v_mov_b32 v56, v40
        v_mov_b32 v57, v41
        v_mov_b32 v58, v42
        v_mov_b32 v59, v43
        v_mov_b32 v60, v44
        v_mov_b32 v61, v45
        v_mov_b32 v62, v46
        v_mov_b32 v63, v47
        s_branch .Lkept0
.Lodd0:
        v_add_f32 v32, v48, v32
        v_add_f32 v33, v49, v33
        v_add_f32 v34, v50, v34
        v_add_f32 v35, v51, v35
        v_add_f32 v36, v52, v36
        v_add_f32 v37, v53, v37
        v_add_f32 v38, v54, v38
        v_add_f32 v39, v55, v39
        v_add_f32 v40, v56, v40
        v_add_f32 v41, v57, v41
        v_add_f32 v42, v58, v42
        v_add_f32 v43, v59, v43
        v_add_f32 v44, v60, v44
        v_add_f32 v45, v61, v45
        v_add_f32 v46, v62, v46
        v_add_f32 v47, v63, v47
        s_cmp_eq_u32 s51, 1
        s_cbranch_scc1 .Lone0
        s_cmp_eq_u32 s51, 3
        s_cbranch_scc1 .Ltwo0
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[38:39]
        global_store_dwordx4 v137, v[36:39], s[38:39] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[38:39]
        global_store_dwordx4 v137, v[44:47], s[38:39] offset:16
        s_branch .Lkept0
.Lone0:
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[56:57]
        global_store_dwordx4 v137, v[36:39], s[56:57] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[56:57]
        global_store_dwordx4 v137, v[44:47], s[56:57] offset:16
        s_branch .Lkept0
.Ltwo0:
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[58:59]
        global_store_dwordx4 v137, v[36:39], s[58:59] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[58:59]
        global_store_dwordx4 v137, v[44:47], s[58:59] offset:16
.Lkept0:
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
        s_add_u32 s51, s51, 1
        s_lshr_b32 s53, s49, s51
        s_and_b32 s53, 1, s53
        s_add_u32 s52, s52, s48
        s_add_u32 s52, s52, s53
.Lbody0:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v16, v64, 0, 8
        v_bfe_u32 v17, v64, 8, 8
        v_bfe_u32 v18, v64, 16, 8
        v_bfe_u32 v19, v64, 24, 8
        v_bfe_u32 v20, v65, 0, 8
        v_bfe_u32 v21, v65, 8, 8
        v_bfe_u32 v22, v65, 16, 8
        v_bfe_u32 v23, v65, 24, 8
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
        v_lshlrev_b32 v24, 9, v66
        v_lshlrev_b32 v26, 1, v66
        v_lshlrev_b32 v28, 5, v66
        v_lshrrev_b32 v30, 3, v66
        v_lshlrev_b32 v25, 12, v66
        v_lshlrev_b32 v27, 4, v66
        v_lshlrev_b32 v29, 8, v66
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v66
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v16 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v67
        v_lshlrev_b32 v26, 1, v67
        v_lshlrev_b32 v28, 5, v67
        v_lshrrev_b32 v30, 3, v67
        v_lshlrev_b32 v25, 12, v67
        v_lshlrev_b32 v27, 4, v67
        v_lshlrev_b32 v29, 8, v67
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v67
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:2048
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:2048
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_1
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
        v_lshlrev_b32 v24, 9, v68
        v_lshlrev_b32 v26, 1, v68
        v_lshlrev_b32 v28, 5, v68
        v_lshrrev_b32 v30, 3, v68
        v_lshlrev_b32 v25, 12, v68
        v_lshlrev_b32 v27, 4, v68
        v_lshlrev_b32 v29, 8, v68
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v68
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:2560
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:2560
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_2
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_lshlrev_b32 v24, 9, v69
        v_lshlrev_b32 v26, 1, v69
        v_lshlrev_b32 v28, 5, v69
        v_lshrrev_b32 v30, 3, v69
        v_lshlrev_b32 v25, 12, v69
        v_lshlrev_b32 v27, 4, v69
        v_lshlrev_b32 v29, 8, v69
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v69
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:3072
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:3072
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_3
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
        v_lshlrev_b32 v24, 9, v70
        v_lshlrev_b32 v26, 1, v70
        v_lshlrev_b32 v28, 5, v70
        v_lshrrev_b32 v30, 3, v70
        v_lshlrev_b32 v25, 12, v70
        v_lshlrev_b32 v27, 4, v70
        v_lshlrev_b32 v29, 8, v70
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v70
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:3584
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:3584
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_4
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v71
        v_lshlrev_b32 v26, 1, v71
        v_lshlrev_b32 v28, 5, v71
        v_lshrrev_b32 v30, 3, v71
        v_lshlrev_b32 v25, 12, v71
        v_lshlrev_b32 v27, 4, v71
        v_lshlrev_b32 v29, 8, v71
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v71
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:4096
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:4096
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_5
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
        v_lshlrev_b32 v24, 9, v72
        v_lshlrev_b32 v26, 1, v72
        v_lshlrev_b32 v28, 5, v72
        v_lshrrev_b32 v30, 3, v72
        v_lshlrev_b32 v25, 12, v72
        v_lshlrev_b32 v27, 4, v72
        v_lshlrev_b32 v29, 8, v72
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v72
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:4608
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:4608
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_6
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_lshlrev_b32 v24, 9, v73
        v_lshlrev_b32 v26, 1, v73
        v_lshlrev_b32 v28, 5, v73
        v_lshrrev_b32 v30, 3, v73
        v_lshlrev_b32 v25, 12, v73
        v_lshlrev_b32 v27, 4, v73
        v_lshlrev_b32 v29, 8, v73
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v73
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:5120
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:5120
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_7
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
        v_lshlrev_b32 v24, 9, v74
        v_lshlrev_b32 v26, 1, v74
        v_lshlrev_b32 v28, 5, v74
        v_lshrrev_b32 v30, 3, v74
        v_lshlrev_b32 v25, 12, v74
        v_lshlrev_b32 v27, 4, v74
        v_lshlrev_b32 v29, 8, v74
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v74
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:5632
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:5632
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_8
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v75
        v_lshlrev_b32 v26, 1, v75
        v_lshlrev_b32 v28, 5, v75
        v_lshrrev_b32 v30, 3, v75
        v_lshlrev_b32 v25, 12, v75
        v_lshlrev_b32 v27, 4, v75
        v_lshlrev_b32 v29, 8, v75
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v75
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:6144
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:6144
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_9
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
        v_lshlrev_b32 v24, 9, v76
        v_lshlrev_b32 v26, 1, v76
        v_lshlrev_b32 v28, 5, v76
        v_lshrrev_b32 v30, 3, v76
        v_lshlrev_b32 v25, 12, v76
        v_lshlrev_b32 v27, 4, v76
        v_lshlrev_b32 v29, 8, v76
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v76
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:6656
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:6656
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_10
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_lshlrev_b32 v24, 9, v77
        v_lshlrev_b32 v26, 1, v77
        v_lshlrev_b32 v28, 5, v77
        v_lshrrev_b32 v30, 3, v77
        v_lshlrev_b32 v25, 12, v77
        v_lshlrev_b32 v27, 4, v77
        v_lshlrev_b32 v29, 8, v77
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v77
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:7168
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:7168
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_11
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
        v_lshlrev_b32 v24, 9, v78
        v_lshlrev_b32 v26, 1, v78
        v_lshlrev_b32 v28, 5, v78
        v_lshrrev_b32 v30, 3, v78
        v_lshlrev_b32 v25, 12, v78
        v_lshlrev_b32 v27, 4, v78
        v_lshlrev_b32 v29, 8, v78
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v78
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:7680
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:7680
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_12
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v79
        v_lshlrev_b32 v26, 1, v79
        v_lshlrev_b32 v28, 5, v79
        v_lshrrev_b32 v30, 3, v79
        v_lshlrev_b32 v25, 12, v79
        v_lshlrev_b32 v27, 4, v79
        v_lshlrev_b32 v29, 8, v79
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v79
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:0
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:0
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_13
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
        v_lshlrev_b32 v24, 9, v80
        v_lshlrev_b32 v26, 1, v80
        v_lshlrev_b32 v28, 5, v80
        v_lshrrev_b32 v30, 3, v80
        v_lshlrev_b32 v25, 12, v80
        v_lshlrev_b32 v27, 4, v80
        v_lshlrev_b32 v29, 8, v80
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v80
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:512
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:512
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_14
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_lshlrev_b32 v24, 9, v81
        v_lshlrev_b32 v26, 1, v81
        v_lshlrev_b32 v28, 5, v81
        v_lshrrev_b32 v30, 3, v81
        v_lshlrev_b32 v25, 12, v81
        v_lshlrev_b32 v27, 4, v81
        v_lshlrev_b32 v29, 8, v81
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v81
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:1024
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:1024
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 0
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip0_15
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
.Lskip0_15:
        // step s21 + 1, group 0: ask for the group 3 ahead and the next step's weights, then wait for this one
        s_add_u32 s30, s21, 1
        s_wait_alu 0xfffe
        s_min_u32 s30, s30, s28
        s_wait_alu 0xfffe
        s_lshl_b32 s30, s30, 13
        s_wait_alu 0xfffe
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:1536
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:1536
        s_add_u32 s31, s21, 2
        s_wait_alu 0xfffe
        s_min_u32 s29, s31, s28
        s_wait_alu 0xfffe
        s_mul_i32 s29, s29, s26
        s_wait_alu 0xfffe
        v_add_u32 v141, s29, v132
        v_add_u32 v142, s29, v133
        global_load_dwordx2 v[64:65], v141, s[6:7]
        global_load_dwordx4 v[66:69], v142, s[6:7] offset:8
        global_load_dwordx4 v[70:73], v142, s[6:7] offset:24
        global_load_dwordx4 v[74:77], v142, s[6:7] offset:40
        global_load_dwordx4 v[78:81], v142, s[6:7] offset:56
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_0
        s_cmp_eq_u32 s29, s52
        s_cbranch_scc0 .Lbody1
        s_bitcmp1_b32 s51, 0
        s_cbranch_scc1 .Lodd1
        v_mov_b32 v48, v32
        v_mov_b32 v49, v33
        v_mov_b32 v50, v34
        v_mov_b32 v51, v35
        v_mov_b32 v52, v36
        v_mov_b32 v53, v37
        v_mov_b32 v54, v38
        v_mov_b32 v55, v39
        v_mov_b32 v56, v40
        v_mov_b32 v57, v41
        v_mov_b32 v58, v42
        v_mov_b32 v59, v43
        v_mov_b32 v60, v44
        v_mov_b32 v61, v45
        v_mov_b32 v62, v46
        v_mov_b32 v63, v47
        s_branch .Lkept1
.Lodd1:
        v_add_f32 v32, v48, v32
        v_add_f32 v33, v49, v33
        v_add_f32 v34, v50, v34
        v_add_f32 v35, v51, v35
        v_add_f32 v36, v52, v36
        v_add_f32 v37, v53, v37
        v_add_f32 v38, v54, v38
        v_add_f32 v39, v55, v39
        v_add_f32 v40, v56, v40
        v_add_f32 v41, v57, v41
        v_add_f32 v42, v58, v42
        v_add_f32 v43, v59, v43
        v_add_f32 v44, v60, v44
        v_add_f32 v45, v61, v45
        v_add_f32 v46, v62, v46
        v_add_f32 v47, v63, v47
        s_cmp_eq_u32 s51, 1
        s_cbranch_scc1 .Lone1
        s_cmp_eq_u32 s51, 3
        s_cbranch_scc1 .Ltwo1
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[38:39]
        global_store_dwordx4 v137, v[36:39], s[38:39] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[38:39]
        global_store_dwordx4 v137, v[44:47], s[38:39] offset:16
        s_branch .Lkept1
.Lone1:
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[56:57]
        global_store_dwordx4 v137, v[36:39], s[56:57] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[56:57]
        global_store_dwordx4 v137, v[44:47], s[56:57] offset:16
        s_branch .Lkept1
.Ltwo1:
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[58:59]
        global_store_dwordx4 v137, v[36:39], s[58:59] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[58:59]
        global_store_dwordx4 v137, v[44:47], s[58:59] offset:16
.Lkept1:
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
        s_add_u32 s51, s51, 1
        s_lshr_b32 s53, s49, s51
        s_and_b32 s53, 1, s53
        s_add_u32 s52, s52, s48
        s_add_u32 s52, s52, s53
.Lbody1:
        // byte e of a scale is the single e << 23, then times 2^14, then half precision
        v_bfe_u32 v16, v82, 0, 8
        v_bfe_u32 v17, v82, 8, 8
        v_bfe_u32 v18, v82, 16, 8
        v_bfe_u32 v19, v82, 24, 8
        v_bfe_u32 v20, v83, 0, 8
        v_bfe_u32 v21, v83, 8, 8
        v_bfe_u32 v22, v83, 16, 8
        v_bfe_u32 v23, v83, 24, 8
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
        v_lshlrev_b32 v24, 9, v84
        v_lshlrev_b32 v26, 1, v84
        v_lshlrev_b32 v28, 5, v84
        v_lshrrev_b32 v30, 3, v84
        v_lshlrev_b32 v25, 12, v84
        v_lshlrev_b32 v27, 4, v84
        v_lshlrev_b32 v29, 8, v84
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v84
        v_and_or_b32 v8, v24, s22, v25
        v_and_or_b32 v9, v26, s22, v27
        v_and_or_b32 v10, v28, s22, v29
        v_and_or_b32 v11, v30, s22, v31
        v_pk_mul_f16 v8, v8, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v9, v9, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v10, v10, v16 op_sel_hi:[1,0]
        v_pk_mul_f16 v11, v11, v16 op_sel_hi:[1,0]
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v85
        v_lshlrev_b32 v26, 1, v85
        v_lshlrev_b32 v28, 5, v85
        v_lshrrev_b32 v30, 3, v85
        v_lshlrev_b32 v25, 12, v85
        v_lshlrev_b32 v27, 4, v85
        v_lshlrev_b32 v29, 8, v85
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v85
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:2048
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:2048
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_1
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
        v_lshlrev_b32 v24, 9, v86
        v_lshlrev_b32 v26, 1, v86
        v_lshlrev_b32 v28, 5, v86
        v_lshrrev_b32 v30, 3, v86
        v_lshlrev_b32 v25, 12, v86
        v_lshlrev_b32 v27, 4, v86
        v_lshlrev_b32 v29, 8, v86
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v86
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:2560
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:2560
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_2
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_lshlrev_b32 v24, 9, v87
        v_lshlrev_b32 v26, 1, v87
        v_lshlrev_b32 v28, 5, v87
        v_lshrrev_b32 v30, 3, v87
        v_lshlrev_b32 v25, 12, v87
        v_lshlrev_b32 v27, 4, v87
        v_lshlrev_b32 v29, 8, v87
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v87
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:3072
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:3072
        s_wait_loadcnt 0xb
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_3
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
        v_lshlrev_b32 v24, 9, v88
        v_lshlrev_b32 v26, 1, v88
        v_lshlrev_b32 v28, 5, v88
        v_lshrrev_b32 v30, 3, v88
        v_lshlrev_b32 v25, 12, v88
        v_lshlrev_b32 v27, 4, v88
        v_lshlrev_b32 v29, 8, v88
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v88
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:3584
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:3584
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_4
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v89
        v_lshlrev_b32 v26, 1, v89
        v_lshlrev_b32 v28, 5, v89
        v_lshrrev_b32 v30, 3, v89
        v_lshlrev_b32 v25, 12, v89
        v_lshlrev_b32 v27, 4, v89
        v_lshlrev_b32 v29, 8, v89
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v89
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:4096
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:4096
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_5
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
        v_lshlrev_b32 v24, 9, v90
        v_lshlrev_b32 v26, 1, v90
        v_lshlrev_b32 v28, 5, v90
        v_lshrrev_b32 v30, 3, v90
        v_lshlrev_b32 v25, 12, v90
        v_lshlrev_b32 v27, 4, v90
        v_lshlrev_b32 v29, 8, v90
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v90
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:4608
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:4608
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_6
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_lshlrev_b32 v24, 9, v91
        v_lshlrev_b32 v26, 1, v91
        v_lshlrev_b32 v28, 5, v91
        v_lshrrev_b32 v30, 3, v91
        v_lshlrev_b32 v25, 12, v91
        v_lshlrev_b32 v27, 4, v91
        v_lshlrev_b32 v29, 8, v91
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v91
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:5120
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:5120
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_7
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
        v_lshlrev_b32 v24, 9, v92
        v_lshlrev_b32 v26, 1, v92
        v_lshlrev_b32 v28, 5, v92
        v_lshrrev_b32 v30, 3, v92
        v_lshlrev_b32 v25, 12, v92
        v_lshlrev_b32 v27, 4, v92
        v_lshlrev_b32 v29, 8, v92
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v92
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:5632
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:5632
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_8
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v93
        v_lshlrev_b32 v26, 1, v93
        v_lshlrev_b32 v28, 5, v93
        v_lshrrev_b32 v30, 3, v93
        v_lshlrev_b32 v25, 12, v93
        v_lshlrev_b32 v27, 4, v93
        v_lshlrev_b32 v29, 8, v93
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v93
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:6144
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:6144
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_9
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
        v_lshlrev_b32 v24, 9, v94
        v_lshlrev_b32 v26, 1, v94
        v_lshlrev_b32 v28, 5, v94
        v_lshrrev_b32 v30, 3, v94
        v_lshlrev_b32 v25, 12, v94
        v_lshlrev_b32 v27, 4, v94
        v_lshlrev_b32 v29, 8, v94
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v94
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:6656
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:6656
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_10
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
        v_lshlrev_b32 v24, 9, v95
        v_lshlrev_b32 v26, 1, v95
        v_lshlrev_b32 v28, 5, v95
        v_lshrrev_b32 v30, 3, v95
        v_lshlrev_b32 v25, 12, v95
        v_lshlrev_b32 v27, 4, v95
        v_lshlrev_b32 v29, 8, v95
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v95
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:7168
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:7168
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_11
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
        v_lshlrev_b32 v24, 9, v96
        v_lshlrev_b32 v26, 1, v96
        v_lshlrev_b32 v28, 5, v96
        v_lshrrev_b32 v30, 3, v96
        v_lshlrev_b32 v25, 12, v96
        v_lshlrev_b32 v27, 4, v96
        v_lshlrev_b32 v29, 8, v96
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v96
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[124:127], v143, s[60:61] offset:7680
        global_load_dwordx4 v[128:131], v143, s[62:63] offset:7680
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_12
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[100:103], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[104:107], v[40:47]
        v_lshlrev_b32 v24, 9, v97
        v_lshlrev_b32 v26, 1, v97
        v_lshlrev_b32 v28, 5, v97
        v_lshrrev_b32 v30, 3, v97
        v_lshlrev_b32 v25, 12, v97
        v_lshlrev_b32 v27, 4, v97
        v_lshlrev_b32 v29, 8, v97
        v_and_b32 v25, s23, v25
        v_and_b32 v27, s23, v27
        v_and_b32 v29, s23, v29
        v_and_b32 v31, s23, v97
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[100:103], v143, s[60:61] offset:0
        global_load_dwordx4 v[104:107], v143, s[62:63] offset:0
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_13
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[108:111], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[112:115], v[40:47]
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[108:111], v143, s[60:61] offset:512
        global_load_dwordx4 v[112:115], v143, s[62:63] offset:512
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_14
        v_wmma_f32_16x16x16_f16 v[32:39], v[8:11], v[116:119], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[8:11], v[120:123], v[40:47]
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
        v_add_u32 v143, s30, v134
        global_load_dwordx4 v[116:119], v143, s[60:61] offset:1024
        global_load_dwordx4 v[120:123], v143, s[62:63] offset:1024
        s_wait_loadcnt 0x6
        // a step past the row's last is asked for (clamped) and not summed
        s_add_u32 s29, s21, 1
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s10
        s_cbranch_scc1 .Lskip1_15
        v_wmma_f32_16x16x16_f16 v[32:39], v[12:15], v[124:127], v[32:39]
        v_wmma_f32_16x16x16_f16 v[40:47], v[12:15], v[128:131], v[40:47]
.Lskip1_15:
        s_add_u32 s21, s21, 2
        s_cmp_lt_u32 s21, s10
        s_cbranch_scc1 .Lsteps
        // the loads still out past the last step are clamped re-reads; let them land
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // a cut sum's last piece joins the pair sums kept, in the balanced tree's order
        s_cmp_eq_u32 s32, 0
        s_cbranch_scc1 .Lwhole
        v_add_f32 v32, v48, v32
        v_add_f32 v33, v49, v33
        v_add_f32 v34, v50, v34
        v_add_f32 v35, v51, v35
        v_add_f32 v36, v52, v36
        v_add_f32 v37, v53, v37
        v_add_f32 v38, v54, v38
        v_add_f32 v39, v55, v39
        v_add_f32 v40, v56, v40
        v_add_f32 v41, v57, v41
        v_add_f32 v42, v58, v42
        v_add_f32 v43, v59, v43
        v_add_f32 v44, v60, v44
        v_add_f32 v45, v61, v45
        v_add_f32 v46, v62, v46
        v_add_f32 v47, v63, v47
        s_cmp_lt_u32 s50, 2
        s_cbranch_scc1 .Lwhole
        // the pair sums were stored by this lane; they are loaded back once written
        s_wait_storecnt 0x0
        s_cmp_lt_u32 s50, 3
        s_cbranch_scc0 .Leight
        // four pieces: (P0 + P1) + (P2 + P3)
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[64:67], v137, s[56:57]
        global_load_dwordx4 v[68:71], v137, s[56:57] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[72:75], v137, s[56:57]
        global_load_dwordx4 v[76:79], v137, s[56:57] offset:16
        s_wait_loadcnt 0x0
        v_add_f32 v32, v64, v32
        v_add_f32 v33, v65, v33
        v_add_f32 v34, v66, v34
        v_add_f32 v35, v67, v35
        v_add_f32 v36, v68, v36
        v_add_f32 v37, v69, v37
        v_add_f32 v38, v70, v38
        v_add_f32 v39, v71, v39
        v_add_f32 v40, v72, v40
        v_add_f32 v41, v73, v41
        v_add_f32 v42, v74, v42
        v_add_f32 v43, v75, v43
        v_add_f32 v44, v76, v44
        v_add_f32 v45, v77, v45
        v_add_f32 v46, v78, v46
        v_add_f32 v47, v79, v47
        s_branch .Lwhole
.Leight:
        // eight pieces: ((P0 + P1) + (P2 + P3)) + ((P4 + P5) + (P6 + P7))
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[64:67], v137, s[38:39]
        global_load_dwordx4 v[68:71], v137, s[38:39] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[72:75], v137, s[38:39]
        global_load_dwordx4 v[76:79], v137, s[38:39] offset:16
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[80:83], v137, s[56:57]
        global_load_dwordx4 v[84:87], v137, s[56:57] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[88:91], v137, s[56:57]
        global_load_dwordx4 v[92:95], v137, s[56:57] offset:16
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[96:99], v137, s[58:59]
        global_load_dwordx4 v[100:103], v137, s[58:59] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[104:107], v137, s[58:59]
        global_load_dwordx4 v[108:111], v137, s[58:59] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v32, v64, v32
        v_add_f32 v33, v65, v33
        v_add_f32 v34, v66, v34
        v_add_f32 v35, v67, v35
        v_add_f32 v36, v68, v36
        v_add_f32 v37, v69, v37
        v_add_f32 v38, v70, v38
        v_add_f32 v39, v71, v39
        v_add_f32 v40, v72, v40
        v_add_f32 v41, v73, v41
        v_add_f32 v42, v74, v42
        v_add_f32 v43, v75, v43
        v_add_f32 v44, v76, v44
        v_add_f32 v45, v77, v45
        v_add_f32 v46, v78, v46
        v_add_f32 v47, v79, v47
        v_add_f32 v80, v96, v80
        v_add_f32 v81, v97, v81
        v_add_f32 v82, v98, v82
        v_add_f32 v83, v99, v83
        v_add_f32 v84, v100, v84
        v_add_f32 v85, v101, v85
        v_add_f32 v86, v102, v86
        v_add_f32 v87, v103, v87
        v_add_f32 v88, v104, v88
        v_add_f32 v89, v105, v89
        v_add_f32 v90, v106, v90
        v_add_f32 v91, v107, v91
        v_add_f32 v92, v108, v92
        v_add_f32 v93, v109, v93
        v_add_f32 v94, v110, v94
        v_add_f32 v95, v111, v95
        v_add_f32 v32, v80, v32
        v_add_f32 v33, v81, v33
        v_add_f32 v34, v82, v34
        v_add_f32 v35, v83, v35
        v_add_f32 v36, v84, v36
        v_add_f32 v37, v85, v37
        v_add_f32 v38, v86, v38
        v_add_f32 v39, v87, v39
        v_add_f32 v40, v88, v40
        v_add_f32 v41, v89, v41
        v_add_f32 v42, v90, v42
        v_add_f32 v43, v91, v43
        v_add_f32 v44, v92, v44
        v_add_f32 v45, v93, v45
        v_add_f32 v46, v94, v46
        v_add_f32 v47, v95, v47
.Lwhole:
        // the residual the result is added to, when there is one (ACCUMULATE_ARGUMENT)
        s_cmp_eq_u32 s37, 0
        s_cbranch_scc1 .Lnoresidual
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[64:67], v137, s[4:5]
        global_load_dwordx4 v[68:71], v137, s[4:5] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_load_dwordx4 v[72:75], v137, s[4:5]
        global_load_dwordx4 v[76:79], v137, s[4:5] offset:16
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v32, v64, v32
        v_add_f32 v33, v65, v33
        v_add_f32 v34, v66, v34
        v_add_f32 v35, v67, v35
        v_add_f32 v36, v68, v36
        v_add_f32 v37, v69, v37
        v_add_f32 v38, v70, v38
        v_add_f32 v39, v71, v39
        v_add_f32 v40, v72, v40
        v_add_f32 v41, v73, v41
        v_add_f32 v42, v74, v42
        v_add_f32 v43, v75, v43
        v_add_f32 v44, v76, v44
        v_add_f32 v45, v77, v45
        v_add_f32 v46, v78, v46
        v_add_f32 v47, v79, v47
.Lnoresidual:
        // the result, token major
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[4:5]
        global_store_dwordx4 v137, v[36:39], s[4:5] offset:16
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[4:5]
        global_store_dwordx4 v137, v[44:47], s[4:5] offset:16
        // the same rows into the mirror, when there is one (MIRROR_ARGUMENT), the pass's
        // real tokens only
        s_cmp_eq_u64 s[34:35], 0
        s_cbranch_scc1 .Lnomirror
        s_bitcmp1_b32 s33, 31
        s_cbranch_scc1 .Lmirrorbf16
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_cmp_gt_u32 vcc_lo, s33, v137
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[32:35], s[34:35]
        global_store_dwordx4 v137, v[36:39], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_cmp_gt_u32 vcc_lo, s33, v137
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        global_store_dwordx4 v137, v[40:43], s[34:35]
        global_store_dwordx4 v137, v[44:47], s[34:35] offset:16
        s_mov_b32 exec_lo, s36
        s_branch .Lnomirror
        // the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)
.Lmirrorbf16:
        s_bitset0_b32 s33, 31
        v_lshlrev_b32 v139, 3, v4
        v_add_u32 v138, v135, v139
        v_add_u32 v137, v136, v3
        v_cmp_gt_u32 vcc_lo, s33, v137
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        v_bfe_u32 v64, v32, 16, 1
        v_add3_u32 v64, v32, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v32, v32
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v33, 16, 1
        v_add3_u32 v65, v33, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v33, v33
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v32, v65, v64, 0x7060302
        v_bfe_u32 v64, v34, 16, 1
        v_add3_u32 v64, v34, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v34, v34
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v35, 16, 1
        v_add3_u32 v65, v35, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v35, v35
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v33, v65, v64, 0x7060302
        v_bfe_u32 v64, v36, 16, 1
        v_add3_u32 v64, v36, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v36, v36
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v37, 16, 1
        v_add3_u32 v65, v37, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v37, v37
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v34, v65, v64, 0x7060302
        v_bfe_u32 v64, v38, 16, 1
        v_add3_u32 v64, v38, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v38, v38
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v39, 16, 1
        v_add3_u32 v65, v39, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v39, v39
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v35, v65, v64, 0x7060302
        v_lshrrev_b32 v137, 1, v137
        global_store_dwordx4 v137, v[32:35], s[34:35]
        s_mov_b32 exec_lo, s36
        v_add_u32 v137, v136, v3
        v_add_u32 v137, 16, v137
        v_cmp_gt_u32 vcc_lo, s33, v137
        s_and_saveexec_b32 s36, vcc_lo
        v_mul_lo_u32 v137, s11, v137
        v_add_u32 v137, v138, v137
        v_lshlrev_b32 v137, 2, v137
        v_bfe_u32 v64, v40, 16, 1
        v_add3_u32 v64, v40, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v40, v40
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v41, 16, 1
        v_add3_u32 v65, v41, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v41, v41
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v40, v65, v64, 0x7060302
        v_bfe_u32 v64, v42, 16, 1
        v_add3_u32 v64, v42, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v42, v42
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v43, 16, 1
        v_add3_u32 v65, v43, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v43, v43
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v41, v65, v64, 0x7060302
        v_bfe_u32 v64, v44, 16, 1
        v_add3_u32 v64, v44, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v44, v44
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v45, 16, 1
        v_add3_u32 v65, v45, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v45, v45
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v42, v65, v64, 0x7060302
        v_bfe_u32 v64, v46, 16, 1
        v_add3_u32 v64, v46, v64, 0x7fff
        v_cmp_u_f32 vcc_lo, v46, v46
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v64, v64, 0x7fc00000, vcc_lo
        v_bfe_u32 v65, v47, 16, 1
        v_add3_u32 v65, v47, v65, 0x7fff
        v_cmp_u_f32 vcc_lo, v47, v47
        s_wait_alu 0xfffd
        v_cndmask_b32_e64 v65, v65, 0x7fc00000, vcc_lo
        v_perm_b32 v43, v65, v64, 0x7060302
        v_lshrrev_b32 v137, 1, v137
        global_store_dwordx4 v137, v[40:43], s[34:35]
        s_mov_b32 exec_lo, s36
.Lnomirror:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
