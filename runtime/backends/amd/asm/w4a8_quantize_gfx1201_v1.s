// =============================================================================
// File: w4a8_quantize_gfx1201_v1.s
// Description: Project-owned gfx1201 Q8B32 activation quantizer (ADR-0050 amendment of 2026-11-12 §4, definition version 1, TF-P02-138 F3a): one lane a block of 32 binary32 values, m the largest magnitude bit pattern (a NaN propagates), a NaN or infinite block scale NaN and codes 0, a block below 2^-100 scale +0 and codes 0, otherwise d = m / 127 and t = v * (127 / m) by the IEEE division, rne, clamped to -127..127; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj w4a8_quantize_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] values, s[6:7] codes, s[8:9] scales, s10 blocks
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_wait_kmcnt 0x0
        s_lshl_b32 s12, ttmp9, 8
        v_add_nc_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s13, vcc_lo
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
        // m: the largest magnitude pattern; every NaN pattern is above +inf's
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
        v_mov_b32 v43, 0x42fe0000
        v_div_scale_f32 v45, null, v43, v43, v40
        v_rcp_f32 v46, v45
        v_xor_b32 v45, 0x80000000, v45
        v_fma_f32 v47, v45, v46, 1.0
        v_fmac_f32 v46, v47, v46
        v_div_scale_f32 v47, vcc_lo, v40, v43, v40
        v_mul_f32 v48, v47, v46
        v_fma_f32 v49, v45, v48, v47
        v_fmac_f32 v48, v49, v46
        v_fmac_f32 v47, v45, v48
        v_div_fmas_f32 v45, v47, v46, v48
        v_div_fixup_f32 v44, v45, v43, v40
        v_div_scale_f32 v45, null, v40, v40, v43
        v_rcp_f32 v46, v45
        v_xor_b32 v45, 0x80000000, v45
        v_fma_f32 v47, v45, v46, 1.0
        v_fmac_f32 v46, v47, v46
        v_div_scale_f32 v47, vcc_lo, v43, v40, v43
        v_mul_f32 v48, v47, v46
        v_fma_f32 v49, v45, v48, v47
        v_fmac_f32 v48, v49, v46
        v_fmac_f32 v47, v45, v48
        s_wait_alu 0xfffd
        v_div_fmas_f32 v45, v47, v46, v48
        v_div_fixup_f32 v50, v45, v40, v43
        s_mov_b32 s14, 0xc2fe0000
        v_mul_f32 v8, v8, v50
        v_rndne_f32 v8, v8
        v_med3_num_f32 v8, v8, s14, 0x42fe0000
        v_cvt_i32_f32 v8, v8
        v_mul_f32 v9, v9, v50
        v_rndne_f32 v9, v9
        v_med3_num_f32 v9, v9, s14, 0x42fe0000
        v_cvt_i32_f32 v9, v9
        v_mul_f32 v10, v10, v50
        v_rndne_f32 v10, v10
        v_med3_num_f32 v10, v10, s14, 0x42fe0000
        v_cvt_i32_f32 v10, v10
        v_mul_f32 v11, v11, v50
        v_rndne_f32 v11, v11
        v_med3_num_f32 v11, v11, s14, 0x42fe0000
        v_cvt_i32_f32 v11, v11
        v_mul_f32 v12, v12, v50
        v_rndne_f32 v12, v12
        v_med3_num_f32 v12, v12, s14, 0x42fe0000
        v_cvt_i32_f32 v12, v12
        v_mul_f32 v13, v13, v50
        v_rndne_f32 v13, v13
        v_med3_num_f32 v13, v13, s14, 0x42fe0000
        v_cvt_i32_f32 v13, v13
        v_mul_f32 v14, v14, v50
        v_rndne_f32 v14, v14
        v_med3_num_f32 v14, v14, s14, 0x42fe0000
        v_cvt_i32_f32 v14, v14
        v_mul_f32 v15, v15, v50
        v_rndne_f32 v15, v15
        v_med3_num_f32 v15, v15, s14, 0x42fe0000
        v_cvt_i32_f32 v15, v15
        v_mul_f32 v16, v16, v50
        v_rndne_f32 v16, v16
        v_med3_num_f32 v16, v16, s14, 0x42fe0000
        v_cvt_i32_f32 v16, v16
        v_mul_f32 v17, v17, v50
        v_rndne_f32 v17, v17
        v_med3_num_f32 v17, v17, s14, 0x42fe0000
        v_cvt_i32_f32 v17, v17
        v_mul_f32 v18, v18, v50
        v_rndne_f32 v18, v18
        v_med3_num_f32 v18, v18, s14, 0x42fe0000
        v_cvt_i32_f32 v18, v18
        v_mul_f32 v19, v19, v50
        v_rndne_f32 v19, v19
        v_med3_num_f32 v19, v19, s14, 0x42fe0000
        v_cvt_i32_f32 v19, v19
        v_mul_f32 v20, v20, v50
        v_rndne_f32 v20, v20
        v_med3_num_f32 v20, v20, s14, 0x42fe0000
        v_cvt_i32_f32 v20, v20
        v_mul_f32 v21, v21, v50
        v_rndne_f32 v21, v21
        v_med3_num_f32 v21, v21, s14, 0x42fe0000
        v_cvt_i32_f32 v21, v21
        v_mul_f32 v22, v22, v50
        v_rndne_f32 v22, v22
        v_med3_num_f32 v22, v22, s14, 0x42fe0000
        v_cvt_i32_f32 v22, v22
        v_mul_f32 v23, v23, v50
        v_rndne_f32 v23, v23
        v_med3_num_f32 v23, v23, s14, 0x42fe0000
        v_cvt_i32_f32 v23, v23
        v_mul_f32 v24, v24, v50
        v_rndne_f32 v24, v24
        v_med3_num_f32 v24, v24, s14, 0x42fe0000
        v_cvt_i32_f32 v24, v24
        v_mul_f32 v25, v25, v50
        v_rndne_f32 v25, v25
        v_med3_num_f32 v25, v25, s14, 0x42fe0000
        v_cvt_i32_f32 v25, v25
        v_mul_f32 v26, v26, v50
        v_rndne_f32 v26, v26
        v_med3_num_f32 v26, v26, s14, 0x42fe0000
        v_cvt_i32_f32 v26, v26
        v_mul_f32 v27, v27, v50
        v_rndne_f32 v27, v27
        v_med3_num_f32 v27, v27, s14, 0x42fe0000
        v_cvt_i32_f32 v27, v27
        v_mul_f32 v28, v28, v50
        v_rndne_f32 v28, v28
        v_med3_num_f32 v28, v28, s14, 0x42fe0000
        v_cvt_i32_f32 v28, v28
        v_mul_f32 v29, v29, v50
        v_rndne_f32 v29, v29
        v_med3_num_f32 v29, v29, s14, 0x42fe0000
        v_cvt_i32_f32 v29, v29
        v_mul_f32 v30, v30, v50
        v_rndne_f32 v30, v30
        v_med3_num_f32 v30, v30, s14, 0x42fe0000
        v_cvt_i32_f32 v30, v30
        v_mul_f32 v31, v31, v50
        v_rndne_f32 v31, v31
        v_med3_num_f32 v31, v31, s14, 0x42fe0000
        v_cvt_i32_f32 v31, v31
        v_mul_f32 v32, v32, v50
        v_rndne_f32 v32, v32
        v_med3_num_f32 v32, v32, s14, 0x42fe0000
        v_cvt_i32_f32 v32, v32
        v_mul_f32 v33, v33, v50
        v_rndne_f32 v33, v33
        v_med3_num_f32 v33, v33, s14, 0x42fe0000
        v_cvt_i32_f32 v33, v33
        v_mul_f32 v34, v34, v50
        v_rndne_f32 v34, v34
        v_med3_num_f32 v34, v34, s14, 0x42fe0000
        v_cvt_i32_f32 v34, v34
        v_mul_f32 v35, v35, v50
        v_rndne_f32 v35, v35
        v_med3_num_f32 v35, v35, s14, 0x42fe0000
        v_cvt_i32_f32 v35, v35
        v_mul_f32 v36, v36, v50
        v_rndne_f32 v36, v36
        v_med3_num_f32 v36, v36, s14, 0x42fe0000
        v_cvt_i32_f32 v36, v36
        v_mul_f32 v37, v37, v50
        v_rndne_f32 v37, v37
        v_med3_num_f32 v37, v37, s14, 0x42fe0000
        v_cvt_i32_f32 v37, v37
        v_mul_f32 v38, v38, v50
        v_rndne_f32 v38, v38
        v_med3_num_f32 v38, v38, s14, 0x42fe0000
        v_cvt_i32_f32 v38, v38
        v_mul_f32 v39, v39, v50
        v_rndne_f32 v39, v39
        v_med3_num_f32 v39, v39, s14, 0x42fe0000
        v_cvt_i32_f32 v39, v39
        v_perm_b32 v51, v9, v8, 0x0c0c0400
        v_perm_b32 v52, v11, v10, 0x04000c0c
        v_or_b32 v53, v51, v52
        v_perm_b32 v51, v13, v12, 0x0c0c0400
        v_perm_b32 v52, v15, v14, 0x04000c0c
        v_or_b32 v54, v51, v52
        v_perm_b32 v51, v17, v16, 0x0c0c0400
        v_perm_b32 v52, v19, v18, 0x04000c0c
        v_or_b32 v55, v51, v52
        v_perm_b32 v51, v21, v20, 0x0c0c0400
        v_perm_b32 v52, v23, v22, 0x04000c0c
        v_or_b32 v56, v51, v52
        v_perm_b32 v51, v25, v24, 0x0c0c0400
        v_perm_b32 v52, v27, v26, 0x04000c0c
        v_or_b32 v57, v51, v52
        v_perm_b32 v51, v29, v28, 0x0c0c0400
        v_perm_b32 v52, v31, v30, 0x04000c0c
        v_or_b32 v58, v51, v52
        v_perm_b32 v51, v33, v32, 0x0c0c0400
        v_perm_b32 v52, v35, v34, 0x04000c0c
        v_or_b32 v59, v51, v52
        v_perm_b32 v51, v37, v36, 0x0c0c0400
        v_perm_b32 v52, v39, v38, 0x04000c0c
        v_or_b32 v60, v51, v52
        // a NaN or infinite block, and a block below 2^-100
        v_cmp_le_u32 vcc_lo, 0x7f800000, v40
        s_mov_b32 s15, vcc_lo
        v_cmp_gt_u32 vcc_lo, 0x0d800000, v40
        s_mov_b32 s16, vcc_lo
        s_wait_alu 0xfffe
        s_or_b32 s17, s15, s16
        v_cndmask_b32_e64 v53, v53, 0, s17
        v_cndmask_b32_e64 v54, v54, 0, s17
        v_cndmask_b32_e64 v55, v55, 0, s17
        v_cndmask_b32_e64 v56, v56, 0, s17
        v_cndmask_b32_e64 v57, v57, 0, s17
        v_cndmask_b32_e64 v58, v58, 0, s17
        v_cndmask_b32_e64 v59, v59, 0, s17
        v_cndmask_b32_e64 v60, v60, 0, s17
        v_cndmask_b32_e64 v44, v44, 0, s16
        v_cndmask_b32_e64 v44, v44, 0x7fc00000, s15
        v_lshlrev_b32 v3, 5, v1
        global_store_dwordx4 v3, v[53:56], s[6:7]
        global_store_dwordx4 v3, v[57:60], s[6:7] offset:16
        v_lshlrev_b32 v4, 2, v1
        global_store_dword v4, v44, s[8:9]
.Lq_end:
        s_endpgm
