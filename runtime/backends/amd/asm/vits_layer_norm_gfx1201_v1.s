// =============================================================================
// File: vits_layer_norm_gfx1201_v1.s
// Description: Project-owned gfx1201 Piper VITS channel LayerNorm, f32 [channels][time]: one column a thread, the sums from +0 over the channels in order, the mean and the variance divided correctly rounded, 1 / sqrt(var + eps) with both correctly rounded, then ((x - mean) * inv) * gamma + beta, each step rounded; single-precision denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj vits_layer_norm_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] dst, s[6:7] x, s[8:9] gamma, s[10:11] beta, s12 rows, s13 cols
        // s14 rows as f32, s15 epsilon
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[12:15], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // the element this thread writes: the workgroup's first, then the lane
        s_lshl_b32 s20, ttmp9, 8
        v_add_u32 v1, s20, v0
        v_cmp_gt_u32 vcc_lo, s13, v1
        s_and_saveexec_b32 s21, vcc_lo
        s_cbranch_execz .Ldone
        s_lshl_b32 s22, s13, 2
        v_mov_b32 v20, s14
        // s27 = the channels the batches of eight cover
        s_and_b32 s27, s12, 0xfffffff8
        // pass 1: the sum, channels ascending, eight loads a wait
        v_mov_b32 v3, 0
        v_lshlrev_b32 v2, 2, v1
        s_mov_b32 s23, 0
.Lsum8:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s27
        s_cbranch_scc1 .Lsum1
        global_load_dword v30, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v31, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v32, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v33, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v34, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v35, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v36, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v37, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v3, v3, v30
        v_add_f32 v3, v3, v31
        v_add_f32 v3, v3, v32
        v_add_f32 v3, v3, v33
        v_add_f32 v3, v3, v34
        v_add_f32 v3, v3, v35
        v_add_f32 v3, v3, v36
        v_add_f32 v3, v3, v37
        s_add_u32 s23, s23, 8
        s_branch .Lsum8
.Lsum1:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s12
        s_cbranch_scc1 .Lsumend
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_add_f32 v3, v3, v4
        v_add_nc_u32 v2, s22, v2
        s_add_u32 s23, s23, 1
        s_branch .Lsum1
.Lsumend:
        // mean = sum / rows
        v_div_scale_f32 v10, null, v20, v20, v3
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v3, v20, v3
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v5, v10, v20, v3
        // pass 2: the variance's sum of (x - mean)^2
        v_mov_b32 v6, 0
        v_lshlrev_b32 v2, 2, v1
        s_mov_b32 s23, 0
.Lvariance8:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s27
        s_cbranch_scc1 .Lvariance1
        global_load_dword v30, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v31, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v32, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v33, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v34, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v35, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v36, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        global_load_dword v37, v2, s[6:7]
        v_add_nc_u32 v2, s22, v2
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32 v30, v30, v5
        v_mul_f32 v30, v30, v30
        v_add_f32 v6, v6, v30
        v_sub_f32 v31, v31, v5
        v_mul_f32 v31, v31, v31
        v_add_f32 v6, v6, v31
        v_sub_f32 v32, v32, v5
        v_mul_f32 v32, v32, v32
        v_add_f32 v6, v6, v32
        v_sub_f32 v33, v33, v5
        v_mul_f32 v33, v33, v33
        v_add_f32 v6, v6, v33
        v_sub_f32 v34, v34, v5
        v_mul_f32 v34, v34, v34
        v_add_f32 v6, v6, v34
        v_sub_f32 v35, v35, v5
        v_mul_f32 v35, v35, v35
        v_add_f32 v6, v6, v35
        v_sub_f32 v36, v36, v5
        v_mul_f32 v36, v36, v36
        v_add_f32 v6, v6, v36
        v_sub_f32 v37, v37, v5
        v_mul_f32 v37, v37, v37
        v_add_f32 v6, v6, v37
        s_add_u32 s23, s23, 8
        s_branch .Lvariance8
.Lvariance1:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s12
        s_cbranch_scc1 .Lvarianceend
        global_load_dword v4, v2, s[6:7]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_sub_f32 v4, v4, v5
        v_mul_f32 v4, v4, v4
        v_add_f32 v6, v6, v4
        v_add_nc_u32 v2, s22, v2
        s_add_u32 s23, s23, 1
        s_branch .Lvariance1
.Lvarianceend:
        v_div_scale_f32 v10, null, v20, v20, v6
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v6, v20, v6
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v7, v10, v20, v6
        // inv = 1 / sqrt(var + eps)
        v_add_f32 v7, s15, v7
        // sqrt: an argument below 2^-96 is scaled by 2^32 first
        v_cmp_gt_f32 vcc_lo, 0x0f800000, v7
        s_mov_b32 s24, vcc_lo
        v_mul_f32 v10, 0x4f800000, v7
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v7, v10, vcc_lo
        // s = v_sqrt_f32(x), within one ulp; its neighbours and their residuals
        v_sqrt_f32 v10, v7
        s_nop 1
        v_add_nc_u32 v11, -1, v10
        v_fma_f32 v13, -v11, v10, v7
        v_add_nc_u32 v12, 1, v10
        v_fma_f32 v14, -v12, v10, v7
        // s = residual(s-) <= 0 ? s- : s; then s = residual(s+) > 0 ? s+ : s
        v_cmp_ge_f32 vcc_lo, 0, v13
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v10, v11, vcc_lo
        v_cmp_lt_f32 vcc_lo, 0, v14
        s_wait_alu 0xfffd
        v_cndmask_b32 v10, v10, v12, vcc_lo
        // the scale undone where it was applied
        v_mul_f32 v11, 0x37800000, v10
        s_mov_b32 vcc_lo, s24
        s_wait_alu 0xfffe
        v_cndmask_b32 v10, v10, v11, vcc_lo
        // a zero or +inf argument answers itself
        v_mov_b32 v11, 0x260
        v_cmp_class_f32 vcc_lo, v7, v11
        s_wait_alu 0xfffd
        v_cndmask_b32 v7, v10, v7, vcc_lo
        v_mov_b32 v8, 1.0
        v_div_scale_f32 v10, null, v7, v7, v8
        v_rcp_f32 v11, v10
        v_xor_b32 v10, 0x80000000, v10
        v_fma_f32 v12, v10, v11, 1.0
        v_fmac_f32 v11, v12, v11
        v_div_scale_f32 v12, vcc_lo, v8, v7, v8
        v_mul_f32 v13, v12, v11
        v_fma_f32 v14, v10, v13, v12
        v_fmac_f32 v13, v14, v11
        v_fmac_f32 v12, v10, v13
        s_wait_alu 0xfffd
        v_div_fmas_f32 v10, v12, v11, v13
        v_div_fixup_f32 v9, v10, v7, v8
        // pass 3: y = ((x - mean) * inv) * gamma + beta, eight channels a wait
        v_lshlrev_b32 v2, 2, v1
        s_mov_b32 s23, 0
.Lnormal8:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s27
        s_cbranch_scc1 .Lnormal1
        v_mov_b32 v4, v2
        global_load_dword v30, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v31, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v32, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v33, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v34, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v35, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v36, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        global_load_dword v37, v4, s[6:7]
        v_add_nc_u32 v4, s22, v4
        s_load_dwordx8 s[40:47], s[8:9], 0x0
        s_load_dwordx8 s[48:55], s[10:11], 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_sub_f32 v30, v30, v5
        v_mul_f32 v30, v30, v9
        v_mul_f32 v30, s40, v30
        v_add_f32 v30, s48, v30
        global_store_dword v2, v30, s[4:5]
        v_add_nc_u32 v2, s22, v2
        v_sub_f32 v31, v31, v5
        v_mul_f32 v31, v31, v9
        v_mul_f32 v31, s41, v31
        v_add_f32 v31, s49, v31
        global_store_dword v2, v31, s[4:5]
        v_add_nc_u32 v2, s22, v2
        v_sub_f32 v32, v32, v5
        v_mul_f32 v32, v32, v9
        v_mul_f32 v32, s42, v32
        v_add_f32 v32, s50, v32
        global_store_dword v2, v32, s[4:5]
        v_add_nc_u32 v2, s22, v2
        v_sub_f32 v33, v33, v5
        v_mul_f32 v33, v33, v9
        v_mul_f32 v33, s43, v33
        v_add_f32 v33, s51, v33
        global_store_dword v2, v33, s[4:5]
        v_add_nc_u32 v2, s22, v2
        v_sub_f32 v34, v34, v5
        v_mul_f32 v34, v34, v9
        v_mul_f32 v34, s44, v34
        v_add_f32 v34, s52, v34
        global_store_dword v2, v34, s[4:5]
        v_add_nc_u32 v2, s22, v2
        v_sub_f32 v35, v35, v5
        v_mul_f32 v35, v35, v9
        v_mul_f32 v35, s45, v35
        v_add_f32 v35, s53, v35
        global_store_dword v2, v35, s[4:5]
        v_add_nc_u32 v2, s22, v2
        v_sub_f32 v36, v36, v5
        v_mul_f32 v36, v36, v9
        v_mul_f32 v36, s46, v36
        v_add_f32 v36, s54, v36
        global_store_dword v2, v36, s[4:5]
        v_add_nc_u32 v2, s22, v2
        v_sub_f32 v37, v37, v5
        v_mul_f32 v37, v37, v9
        v_mul_f32 v37, s47, v37
        v_add_f32 v37, s55, v37
        global_store_dword v2, v37, s[4:5]
        v_add_nc_u32 v2, s22, v2
        s_add_u32 s8, s8, 32
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, 32
        s_addc_u32 s11, s11, 0
        s_add_u32 s23, s23, 8
        s_branch .Lnormal8
.Lnormal1:
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s23, s12
        s_cbranch_scc1 .Ldone
        global_load_dword v4, v2, s[6:7]
        s_load_dword s25, s[8:9], 0x0
        s_load_dword s26, s[10:11], 0x0
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_wait_dscnt 0x0
        s_wait_kmcnt 0x0
        v_sub_f32 v4, v4, v5
        v_mul_f32 v4, v4, v9
        v_mul_f32 v4, s25, v4
        v_add_f32 v4, s26, v4
        global_store_dword v2, v4, s[4:5]
        v_add_nc_u32 v2, s22, v2
        s_add_u32 s8, s8, 4
        s_addc_u32 s9, s9, 0
        s_add_u32 s10, s10, 4
        s_addc_u32 s11, s11, 0
        s_add_u32 s23, s23, 1
        s_branch .Lnormal1
.Ldone:
        s_endpgm
