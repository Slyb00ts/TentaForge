// =============================================================================
// File: nano_rows_fold_gfx1201_v1.s
// Description: One head of a Nano attention row from the sums, peaks and masses of the cards.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj nano_rows_fold_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        v_and_b32 v0, 31, v0
        s_lshl_b32 s18, ttmp9, 10
        s_lshl_b32 s17, ttmp9, 3
        v_lshlrev_b32 v1, 5, v0
        v_add_nc_u32 v1, s18, v1
        v_mov_b32 v2, s17
        v_mov_b32 v14, 0xff800000
        v_mov_b32 v15, 0
        v_mov_b32 v17, 0
        s_wait_kmcnt 0x0
        s_mov_b64 s[68:69], s[14:15]
        global_load_dwordx4 v[24:27], v1, s[4:5]
        global_load_dwordx4 v[28:31], v1, s[4:5] offset:16
        global_load_dwordx2 v[12:13], v2, s[6:7]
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
        s_cmp_eq_u64 s[8:9], 0
        s_cbranch_scc1 .Lloaded
        global_load_dwordx4 v[32:35], v1, s[8:9]
        global_load_dwordx4 v[36:39], v1, s[8:9] offset:16
        global_load_dwordx2 v[14:15], v2, s[10:11]
.Lloaded:
        s_mov_b32 s60, 0x0
        s_mov_b32 s61, 0x42e80000
        s_mov_b32 s62, 0x4b912394
        s_mov_b32 s63, 0x3fac6af8
        s_mov_b32 s64, 0x50fac4f3
        s_mov_b32 s65, 0x3fcebfce
        s_mov_b32 s66, 0xff0c52d6
        s_mov_b32 s67, 0x3fe62e42
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_max_num_f32 v20, v12, v14
        v_sub_f32 v22, v12, v20
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_max_num_f32 v19, 0xc3200000, v22
        v_cvt_f64_f32 v[48:49], v19
        v_add_f64 v[50:51], v[48:49], s[60:61]
        v_and_b32 v58, 31, v50
        v_lshlrev_b32 v58, 3, v58
        global_load_dwordx2 v[58:59], v58, s[68:69]
        v_lshlrev_b32 v19, 15, v50
        v_add_f64 v[50:51], v[50:51], -s[60:61]
        v_add_f64 v[52:53], v[48:49], -v[50:51]
        v_fma_f64 v[56:57], v[52:53], s[62:63], s[64:65]
        v_mul_f64 v[54:55], v[52:53], v[52:53]
        v_fma_f64 v[48:49], v[52:53], s[66:67], 1.0
        v_fma_f64 v[48:49], v[56:57], v[54:55], v[48:49]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v59, v59, v19
        v_mul_f64 v[48:49], v[48:49], v[58:59]
        v_cvt_f32_f64 v19, v[48:49]
        v_fma_f32 v17, v19, v13, v17
        v_fma_f32 v40, v19, v24, v40
        v_fma_f32 v41, v19, v25, v41
        v_fma_f32 v42, v19, v26, v42
        v_fma_f32 v43, v19, v27, v43
        v_fma_f32 v44, v19, v28, v44
        v_fma_f32 v45, v19, v29, v45
        v_fma_f32 v46, v19, v30, v46
        v_fma_f32 v47, v19, v31, v47
        v_sub_f32 v22, v14, v20
        v_mul_f32 v22, 0x3fb8aa3b, v22
        v_max_num_f32 v19, 0xc3200000, v22
        v_cvt_f64_f32 v[48:49], v19
        v_add_f64 v[50:51], v[48:49], s[60:61]
        v_and_b32 v58, 31, v50
        v_lshlrev_b32 v58, 3, v58
        global_load_dwordx2 v[58:59], v58, s[68:69]
        v_lshlrev_b32 v19, 15, v50
        v_add_f64 v[50:51], v[50:51], -s[60:61]
        v_add_f64 v[52:53], v[48:49], -v[50:51]
        v_fma_f64 v[56:57], v[52:53], s[62:63], s[64:65]
        v_mul_f64 v[54:55], v[52:53], v[52:53]
        v_fma_f64 v[48:49], v[52:53], s[66:67], 1.0
        v_fma_f64 v[48:49], v[56:57], v[54:55], v[48:49]
        s_wait_loadcnt 0x0
        v_add_nc_u32 v59, v59, v19
        v_mul_f64 v[48:49], v[48:49], v[58:59]
        v_cvt_f32_f64 v19, v[48:49]
        v_fma_f32 v17, v19, v15, v17
        v_fma_f32 v40, v19, v32, v40
        v_fma_f32 v41, v19, v33, v41
        v_fma_f32 v42, v19, v34, v42
        v_fma_f32 v43, v19, v35, v43
        v_fma_f32 v44, v19, v36, v44
        v_fma_f32 v45, v19, v37, v45
        v_fma_f32 v46, v19, v38, v46
        v_fma_f32 v47, v19, v39, v47
        v_mov_b32 v18, 1.0
        v_div_scale_f32 v3, null, v17, v17, v18
        v_rcp_f32 v4, v3
        v_xor_b32 v3, 0x80000000, v3
        v_fma_f32 v5, v3, v4, 1.0
        v_fmac_f32 v4, v5, v4
        v_div_scale_f32 v5, vcc_lo, v18, v17, v18
        v_mul_f32 v6, v5, v4
        v_fma_f32 v7, v3, v6, v5
        v_fmac_f32 v6, v7, v4
        v_fmac_f32 v5, v3, v6
        v_div_fmas_f32 v3, v5, v4, v6
        v_div_fixup_f32 v16, v3, v17, v18
        v_mul_f32 v40, v40, v16
        v_mul_f32 v41, v41, v16
        v_mul_f32 v42, v42, v16
        v_mul_f32 v43, v43, v16
        v_mul_f32 v44, v44, v16
        v_mul_f32 v45, v45, v16
        v_mul_f32 v46, v46, v16
        v_mul_f32 v47, v47, v16
        global_store_dwordx4 v1, v[40:43], s[12:13]
        global_store_dwordx4 v1, v[44:47], s[12:13] offset:16
        s_endpgm
