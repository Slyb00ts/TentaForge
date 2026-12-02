// =============================================================================
// File: gemma4_quantize_gfx1201_v1.s
// Description: Project-owned gfx1201 Q8 activation quantizer of Gemma 4's products (ADR-0016 amendment of 2026-12-02, slice 5): one lane a run of 32 binary32 values, a block of 32 or 256 (eight lanes, row_xmask), m the largest magnitude bit pattern, scale m / 127 and codes clamp(rne(v * (127 / m)), -127, 127) by the IEEE division, a block of m = 0 scale +0 and codes 0, a block holding a NaN or an infinity a NaN scale and codes 0, a NaN code (0 times an infinite 127 / m) 0, and the sums of every sixteen codes; the CPU oracle's quantise_rows bit for bit, denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_quantize_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] values, s[6:7] codes, s[8:9] scales, s[10:11] sums, s12 runs, s13 log2(B / 32)
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_wait_kmcnt 0x0
        s_lshl_b32 s14, ttmp9, 8
        v_add_nc_u32 v1, s14, v0
        v_cmp_gt_u32 vcc_lo, s12, v1
        s_and_saveexec_b32 s15, vcc_lo
        s_cbranch_execz .Lq_end
        v_lshlrev_b32 v2, 7, v1
        global_load_dwordx4 v[8:11], v2, s[4:5] offset:0
        global_load_dwordx4 v[12:15], v2, s[4:5] offset:16
        global_load_dwordx4 v[16:19], v2, s[4:5] offset:32
        global_load_dwordx4 v[20:23], v2, s[4:5] offset:48
        global_load_dwordx4 v[24:27], v2, s[4:5] offset:64
        global_load_dwordx4 v[28:31], v2, s[4:5] offset:80
        global_load_dwordx4 v[32:35], v2, s[4:5] offset:96
        global_load_dwordx4 v[36:39], v2, s[4:5] offset:112
        s_wait_loadcnt 0x0
        // m: the largest magnitude pattern of the run
        v_mov_b32 v40, 0
        v_and_b32 v41, 0x7fffffff, v8
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v9
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v10
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v11
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v12
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v13
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v14
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v15
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v16
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v17
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v18
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v19
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v20
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v21
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v22
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v23
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v24
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v25
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v26
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v27
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v28
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v29
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v30
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v31
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v32
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v33
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v34
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v35
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v36
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v37
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v38
        v_max_u32 v40, v40, v41
        v_and_b32 v41, 0x7fffffff, v39
        v_max_u32 v40, v40, v41
        // a block of 256: the largest of its eight runs
        s_cmp_eq_u32 s13, 0
        s_cbranch_scc1 .Lq_single
        s_nop 1
        v_max_u32_dpp v40, v40, v40 row_xmask:1 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_max_u32_dpp v40, v40, v40 row_xmask:2 row_mask:0xf bank_mask:0xf
        s_nop 1
        v_max_u32_dpp v40, v40, v40 row_xmask:4 row_mask:0xf bank_mask:0xf
.Lq_single:
        v_mov_b32 v42, 0x42fe0000
        v_div_scale_f32 v45, null, v42, v42, v40
        v_rcp_f32 v46, v45
        v_xor_b32 v45, 0x80000000, v45
        v_fma_f32 v47, v45, v46, 1.0
        v_fmac_f32 v46, v47, v46
        v_div_scale_f32 v47, vcc_lo, v40, v42, v40
        v_mul_f32 v48, v47, v46
        v_fma_f32 v49, v45, v48, v47
        v_fmac_f32 v48, v49, v46
        v_fmac_f32 v47, v45, v48
        v_div_fmas_f32 v45, v47, v46, v48
        v_div_fixup_f32 v43, v45, v42, v40
        v_div_scale_f32 v45, null, v40, v40, v42
        v_rcp_f32 v46, v45
        v_xor_b32 v45, 0x80000000, v45
        v_fma_f32 v47, v45, v46, 1.0
        v_fmac_f32 v46, v47, v46
        v_div_scale_f32 v47, vcc_lo, v42, v40, v42
        v_mul_f32 v48, v47, v46
        v_fma_f32 v49, v45, v48, v47
        v_fmac_f32 v48, v49, v46
        v_fmac_f32 v47, v45, v48
        v_div_fmas_f32 v45, v47, v46, v48
        v_div_fixup_f32 v44, v45, v40, v42
        // s20: a block holding a NaN or an infinity (m at or above infinity's pattern): a NaN scale, no code
        v_cmp_le_u32 vcc_lo, 0x7f800000, v40
        s_mov_b32 s20, vcc_lo
        // s16: no code, a block of m = 0 or a non-finite one
        v_cmp_eq_u32 vcc_lo, 0, v40
        s_or_b32 s16, vcc_lo, s20
        s_mov_b32 s17, 0xc2fe0000
        // the clamp keeps a NaN (0 times an infinite 127/m), which converts to code 0 as the CPU's cast does
        v_mul_f32 v8, v8, v44
        v_rndne_f32 v8, v8
        v_maximum_f32 v8, v8, s17
        v_minimum_f32 v8, v8, 0x42fe0000
        v_cvt_i32_f32 v8, v8
        v_cndmask_b32_e64 v8, v8, 0, s16
        v_mul_f32 v9, v9, v44
        v_rndne_f32 v9, v9
        v_maximum_f32 v9, v9, s17
        v_minimum_f32 v9, v9, 0x42fe0000
        v_cvt_i32_f32 v9, v9
        v_cndmask_b32_e64 v9, v9, 0, s16
        v_mul_f32 v10, v10, v44
        v_rndne_f32 v10, v10
        v_maximum_f32 v10, v10, s17
        v_minimum_f32 v10, v10, 0x42fe0000
        v_cvt_i32_f32 v10, v10
        v_cndmask_b32_e64 v10, v10, 0, s16
        v_mul_f32 v11, v11, v44
        v_rndne_f32 v11, v11
        v_maximum_f32 v11, v11, s17
        v_minimum_f32 v11, v11, 0x42fe0000
        v_cvt_i32_f32 v11, v11
        v_cndmask_b32_e64 v11, v11, 0, s16
        v_mul_f32 v12, v12, v44
        v_rndne_f32 v12, v12
        v_maximum_f32 v12, v12, s17
        v_minimum_f32 v12, v12, 0x42fe0000
        v_cvt_i32_f32 v12, v12
        v_cndmask_b32_e64 v12, v12, 0, s16
        v_mul_f32 v13, v13, v44
        v_rndne_f32 v13, v13
        v_maximum_f32 v13, v13, s17
        v_minimum_f32 v13, v13, 0x42fe0000
        v_cvt_i32_f32 v13, v13
        v_cndmask_b32_e64 v13, v13, 0, s16
        v_mul_f32 v14, v14, v44
        v_rndne_f32 v14, v14
        v_maximum_f32 v14, v14, s17
        v_minimum_f32 v14, v14, 0x42fe0000
        v_cvt_i32_f32 v14, v14
        v_cndmask_b32_e64 v14, v14, 0, s16
        v_mul_f32 v15, v15, v44
        v_rndne_f32 v15, v15
        v_maximum_f32 v15, v15, s17
        v_minimum_f32 v15, v15, 0x42fe0000
        v_cvt_i32_f32 v15, v15
        v_cndmask_b32_e64 v15, v15, 0, s16
        v_mul_f32 v16, v16, v44
        v_rndne_f32 v16, v16
        v_maximum_f32 v16, v16, s17
        v_minimum_f32 v16, v16, 0x42fe0000
        v_cvt_i32_f32 v16, v16
        v_cndmask_b32_e64 v16, v16, 0, s16
        v_mul_f32 v17, v17, v44
        v_rndne_f32 v17, v17
        v_maximum_f32 v17, v17, s17
        v_minimum_f32 v17, v17, 0x42fe0000
        v_cvt_i32_f32 v17, v17
        v_cndmask_b32_e64 v17, v17, 0, s16
        v_mul_f32 v18, v18, v44
        v_rndne_f32 v18, v18
        v_maximum_f32 v18, v18, s17
        v_minimum_f32 v18, v18, 0x42fe0000
        v_cvt_i32_f32 v18, v18
        v_cndmask_b32_e64 v18, v18, 0, s16
        v_mul_f32 v19, v19, v44
        v_rndne_f32 v19, v19
        v_maximum_f32 v19, v19, s17
        v_minimum_f32 v19, v19, 0x42fe0000
        v_cvt_i32_f32 v19, v19
        v_cndmask_b32_e64 v19, v19, 0, s16
        v_mul_f32 v20, v20, v44
        v_rndne_f32 v20, v20
        v_maximum_f32 v20, v20, s17
        v_minimum_f32 v20, v20, 0x42fe0000
        v_cvt_i32_f32 v20, v20
        v_cndmask_b32_e64 v20, v20, 0, s16
        v_mul_f32 v21, v21, v44
        v_rndne_f32 v21, v21
        v_maximum_f32 v21, v21, s17
        v_minimum_f32 v21, v21, 0x42fe0000
        v_cvt_i32_f32 v21, v21
        v_cndmask_b32_e64 v21, v21, 0, s16
        v_mul_f32 v22, v22, v44
        v_rndne_f32 v22, v22
        v_maximum_f32 v22, v22, s17
        v_minimum_f32 v22, v22, 0x42fe0000
        v_cvt_i32_f32 v22, v22
        v_cndmask_b32_e64 v22, v22, 0, s16
        v_mul_f32 v23, v23, v44
        v_rndne_f32 v23, v23
        v_maximum_f32 v23, v23, s17
        v_minimum_f32 v23, v23, 0x42fe0000
        v_cvt_i32_f32 v23, v23
        v_cndmask_b32_e64 v23, v23, 0, s16
        v_mul_f32 v24, v24, v44
        v_rndne_f32 v24, v24
        v_maximum_f32 v24, v24, s17
        v_minimum_f32 v24, v24, 0x42fe0000
        v_cvt_i32_f32 v24, v24
        v_cndmask_b32_e64 v24, v24, 0, s16
        v_mul_f32 v25, v25, v44
        v_rndne_f32 v25, v25
        v_maximum_f32 v25, v25, s17
        v_minimum_f32 v25, v25, 0x42fe0000
        v_cvt_i32_f32 v25, v25
        v_cndmask_b32_e64 v25, v25, 0, s16
        v_mul_f32 v26, v26, v44
        v_rndne_f32 v26, v26
        v_maximum_f32 v26, v26, s17
        v_minimum_f32 v26, v26, 0x42fe0000
        v_cvt_i32_f32 v26, v26
        v_cndmask_b32_e64 v26, v26, 0, s16
        v_mul_f32 v27, v27, v44
        v_rndne_f32 v27, v27
        v_maximum_f32 v27, v27, s17
        v_minimum_f32 v27, v27, 0x42fe0000
        v_cvt_i32_f32 v27, v27
        v_cndmask_b32_e64 v27, v27, 0, s16
        v_mul_f32 v28, v28, v44
        v_rndne_f32 v28, v28
        v_maximum_f32 v28, v28, s17
        v_minimum_f32 v28, v28, 0x42fe0000
        v_cvt_i32_f32 v28, v28
        v_cndmask_b32_e64 v28, v28, 0, s16
        v_mul_f32 v29, v29, v44
        v_rndne_f32 v29, v29
        v_maximum_f32 v29, v29, s17
        v_minimum_f32 v29, v29, 0x42fe0000
        v_cvt_i32_f32 v29, v29
        v_cndmask_b32_e64 v29, v29, 0, s16
        v_mul_f32 v30, v30, v44
        v_rndne_f32 v30, v30
        v_maximum_f32 v30, v30, s17
        v_minimum_f32 v30, v30, 0x42fe0000
        v_cvt_i32_f32 v30, v30
        v_cndmask_b32_e64 v30, v30, 0, s16
        v_mul_f32 v31, v31, v44
        v_rndne_f32 v31, v31
        v_maximum_f32 v31, v31, s17
        v_minimum_f32 v31, v31, 0x42fe0000
        v_cvt_i32_f32 v31, v31
        v_cndmask_b32_e64 v31, v31, 0, s16
        v_mul_f32 v32, v32, v44
        v_rndne_f32 v32, v32
        v_maximum_f32 v32, v32, s17
        v_minimum_f32 v32, v32, 0x42fe0000
        v_cvt_i32_f32 v32, v32
        v_cndmask_b32_e64 v32, v32, 0, s16
        v_mul_f32 v33, v33, v44
        v_rndne_f32 v33, v33
        v_maximum_f32 v33, v33, s17
        v_minimum_f32 v33, v33, 0x42fe0000
        v_cvt_i32_f32 v33, v33
        v_cndmask_b32_e64 v33, v33, 0, s16
        v_mul_f32 v34, v34, v44
        v_rndne_f32 v34, v34
        v_maximum_f32 v34, v34, s17
        v_minimum_f32 v34, v34, 0x42fe0000
        v_cvt_i32_f32 v34, v34
        v_cndmask_b32_e64 v34, v34, 0, s16
        v_mul_f32 v35, v35, v44
        v_rndne_f32 v35, v35
        v_maximum_f32 v35, v35, s17
        v_minimum_f32 v35, v35, 0x42fe0000
        v_cvt_i32_f32 v35, v35
        v_cndmask_b32_e64 v35, v35, 0, s16
        v_mul_f32 v36, v36, v44
        v_rndne_f32 v36, v36
        v_maximum_f32 v36, v36, s17
        v_minimum_f32 v36, v36, 0x42fe0000
        v_cvt_i32_f32 v36, v36
        v_cndmask_b32_e64 v36, v36, 0, s16
        v_mul_f32 v37, v37, v44
        v_rndne_f32 v37, v37
        v_maximum_f32 v37, v37, s17
        v_minimum_f32 v37, v37, 0x42fe0000
        v_cvt_i32_f32 v37, v37
        v_cndmask_b32_e64 v37, v37, 0, s16
        v_mul_f32 v38, v38, v44
        v_rndne_f32 v38, v38
        v_maximum_f32 v38, v38, s17
        v_minimum_f32 v38, v38, 0x42fe0000
        v_cvt_i32_f32 v38, v38
        v_cndmask_b32_e64 v38, v38, 0, s16
        v_mul_f32 v39, v39, v44
        v_rndne_f32 v39, v39
        v_maximum_f32 v39, v39, s17
        v_minimum_f32 v39, v39, 0x42fe0000
        v_cvt_i32_f32 v39, v39
        v_cndmask_b32_e64 v39, v39, 0, s16
        // the sums of the two sixteens
        v_add_nc_u32 v50, v8, v9
        v_add_nc_u32 v50, v50, v10
        v_add_nc_u32 v50, v50, v11
        v_add_nc_u32 v50, v50, v12
        v_add_nc_u32 v50, v50, v13
        v_add_nc_u32 v50, v50, v14
        v_add_nc_u32 v50, v50, v15
        v_add_nc_u32 v50, v50, v16
        v_add_nc_u32 v50, v50, v17
        v_add_nc_u32 v50, v50, v18
        v_add_nc_u32 v50, v50, v19
        v_add_nc_u32 v50, v50, v20
        v_add_nc_u32 v50, v50, v21
        v_add_nc_u32 v50, v50, v22
        v_add_nc_u32 v50, v50, v23
        v_add_nc_u32 v51, v24, v25
        v_add_nc_u32 v51, v51, v26
        v_add_nc_u32 v51, v51, v27
        v_add_nc_u32 v51, v51, v28
        v_add_nc_u32 v51, v51, v29
        v_add_nc_u32 v51, v51, v30
        v_add_nc_u32 v51, v51, v31
        v_add_nc_u32 v51, v51, v32
        v_add_nc_u32 v51, v51, v33
        v_add_nc_u32 v51, v51, v34
        v_add_nc_u32 v51, v51, v35
        v_add_nc_u32 v51, v51, v36
        v_add_nc_u32 v51, v51, v37
        v_add_nc_u32 v51, v51, v38
        v_add_nc_u32 v51, v51, v39
        v_perm_b32 v60, v9, v8, 0x0c0c0400
        v_perm_b32 v61, v11, v10, 0x04000c0c
        v_or_b32 v52, v60, v61
        v_perm_b32 v60, v13, v12, 0x0c0c0400
        v_perm_b32 v61, v15, v14, 0x04000c0c
        v_or_b32 v53, v60, v61
        v_perm_b32 v60, v17, v16, 0x0c0c0400
        v_perm_b32 v61, v19, v18, 0x04000c0c
        v_or_b32 v54, v60, v61
        v_perm_b32 v60, v21, v20, 0x0c0c0400
        v_perm_b32 v61, v23, v22, 0x04000c0c
        v_or_b32 v55, v60, v61
        v_perm_b32 v60, v25, v24, 0x0c0c0400
        v_perm_b32 v61, v27, v26, 0x04000c0c
        v_or_b32 v56, v60, v61
        v_perm_b32 v60, v29, v28, 0x0c0c0400
        v_perm_b32 v61, v31, v30, 0x04000c0c
        v_or_b32 v57, v60, v61
        v_perm_b32 v60, v33, v32, 0x0c0c0400
        v_perm_b32 v61, v35, v34, 0x04000c0c
        v_or_b32 v58, v60, v61
        v_perm_b32 v60, v37, v36, 0x0c0c0400
        v_perm_b32 v61, v39, v38, 0x04000c0c
        v_or_b32 v59, v60, v61
        v_cndmask_b32_e64 v43, v43, 0, s16
        v_cndmask_b32_e64 v43, v43, 0x7fc00000, s20
        v_lshlrev_b32 v3, 5, v1
        global_store_dwordx4 v3, v[52:55], s[6:7]
        global_store_dwordx4 v3, v[56:59], s[6:7] offset:16
        v_lshlrev_b32 v4, 3, v1
        global_store_dwordx2 v4, v[50:51], s[10:11]
        // the block's first run writes its scale
        s_lshl_b32 s18, 1, s13
        s_sub_u32 s18, s18, 1
        v_and_b32 v5, s18, v1
        v_cmp_eq_u32 vcc_lo, 0, v5
        s_and_saveexec_b32 s19, vcc_lo
        s_cbranch_execz .Lq_end
        v_lshrrev_b32 v5, s13, v1
        v_lshlrev_b32 v5, 2, v5
        global_store_dword v5, v43, s[8:9]
.Lq_end:
        s_endpgm
