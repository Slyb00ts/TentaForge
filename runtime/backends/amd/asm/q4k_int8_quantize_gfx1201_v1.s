// =============================================================================
// File: q4k_int8_quantize_gfx1201_v1.s
// Description: gfx1201 per-token INT8 quantization of the half-precision activation tile as Muse Glimmer 1.5's release trains it (ADR-0050 amendment of 2026-12-19): each token's scale f32(f16(max(max|x| / 127, 2^-24))) from its parts' maxima, its codes clamp(rne(x / s), -127, 127) with both quotients IEEE binary32's (a NaN anywhere a NaN scale, an infinity an infinite one, a NaN quotient coding 0), and each 256-value superblock's code sum beside them.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_int8_quantize_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx4 s[24:27], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // s[4:5] the half tile, s[6:7] the codes, s[8:9] the scales, s10 the superblocks, s11 the maxima's parts, s[24:25] the maxima, s[26:27] the sums
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s13, v2
        // the workgroup is group * parts + part
        s_mov_b32 s14, ttmp9
        s_lshr_b32 s20, s14, 3
        s_and_b32 s21, s14, 7
        // the lane's token's maximum over the parts (lanes l and l + 16 hold one token)
        v_and_b32 v7, 15, v1
        v_lshlrev_b32 v7, 2, v7
        s_mul_i32 s17, s20, s11
        s_lshl_b32 s17, s17, 6
        v_add_u32 v7, s17, v7
        v_mov_b32 v5, 0
        s_mov_b32 s15, 0
.Lparts:
        global_load_dword v8, v7, s[24:25]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        v_maximum_f32 v5, v8, v5
        v_add_u32 v7, 64, v7
        s_add_u32 s15, s15, 1
        s_cmp_lt_u32 s15, s11
        s_cbranch_scc1 .Lparts
        // s = f32(f16(max(m / 127, 2^-24))), the maximum keeping a NaN (an infinite m an infinite s); the codes' divisor v11 is s itself
        v_mov_b32 v6, 0x42fe0000
        v_div_scale_f32 v12, null, v6, v6, v5
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v5, v6, v5
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v10, v12, v6, v5
        v_maximum_f32 v10, 0x33800000, v10
        v_cvt_f16_f32 v10, v10
        v_cvt_f32_f16 v10, v10
        v_mov_b32 v11, v10
        // part zero's wave zero writes the group's sixteen scales
        s_or_b32 s16, s13, s21
        s_cmp_eq_u32 s16, 0
        s_cbranch_scc0 .Lscaled
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s16, vcc_lo
        s_lshl_b32 s17, s20, 6
        v_lshlrev_b32 v6, 2, v1
        v_add_u32 v6, s17, v6
        global_store_dword v6, v10, s[8:9]
        s_mov_b32 exec_lo, s16
.Lscaled:
        s_mov_b32 s22, 0x01010101
        s_movk_i32 s30, 0xff81
        s_sext_i32_i16 s30, s30
        s_movk_i32 s31, 0x7f
        s_mov_b32 s28, 0x76543210
        s_mov_b32 s29, 0xfedcba98
        // the wave's first superblock s15, stepping by 8 * parts
        s_lshl_b32 s15, s21, 3
        s_add_u32 s15, s15, s13
        v_lshlrev_b32 v3, 4, v1
        v_lshlrev_b32 v4, 3, v1
.Lsuperblock:
        s_cmp_ge_u32 s15, s10
        s_cbranch_scc1 .Ldone
        v_mov_b32 v17, 0
        // the superblock's sixteen tiles: tile n of the group is (g * superblocks + b) * 16 + n
        s_mul_i32 s18, s20, s10
        s_add_u32 s18, s18, s15
        s_lshl_b32 s18, s18, 4
        s_mov_b32 s19, 0
.Ltiles:
        s_add_u32 s23, s18, s19
        s_lshl_b32 s12, s23, 9
        v_add_u32 v6, s12, v3
        global_load_dwordx4 v[20:23], v6, s[4:5]
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        // a lane's halves stand 0 2 1 3 4 6 5 7: v24 + p holds element order[p]
        v_cvt_f32_f16 v24, v20
        v_lshrrev_b32 v25, 16, v20
        v_cvt_f32_f16 v25, v25
        v_cvt_f32_f16 v26, v21
        v_lshrrev_b32 v27, 16, v21
        v_cvt_f32_f16 v27, v27
        v_cvt_f32_f16 v28, v22
        v_lshrrev_b32 v29, 16, v22
        v_cvt_f32_f16 v29, v29
        v_cvt_f32_f16 v30, v23
        v_lshrrev_b32 v31, 16, v23
        v_cvt_f32_f16 v31, v31
        v_div_scale_f32 v12, null, v11, v11, v24
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v24, v11, v24
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v24, v12, v11, v24
        v_rndne_f32 v24, v24
        v_cvt_i32_f32 v24, v24
        v_med3_i32 v24, v24, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v25
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v25, v11, v25
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v25, v12, v11, v25
        v_rndne_f32 v25, v25
        v_cvt_i32_f32 v25, v25
        v_med3_i32 v25, v25, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v26
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v26, v11, v26
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v26, v12, v11, v26
        v_rndne_f32 v26, v26
        v_cvt_i32_f32 v26, v26
        v_med3_i32 v26, v26, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v27
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v27, v11, v27
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v27, v12, v11, v27
        v_rndne_f32 v27, v27
        v_cvt_i32_f32 v27, v27
        v_med3_i32 v27, v27, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v28
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v28, v11, v28
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v28, v12, v11, v28
        v_rndne_f32 v28, v28
        v_cvt_i32_f32 v28, v28
        v_med3_i32 v28, v28, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v29
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v29, v11, v29
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v29, v12, v11, v29
        v_rndne_f32 v29, v29
        v_cvt_i32_f32 v29, v29
        v_med3_i32 v29, v29, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v30
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v30, v11, v30
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v30, v12, v11, v30
        v_rndne_f32 v30, v30
        v_cvt_i32_f32 v30, v30
        v_med3_i32 v30, v30, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v31
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v31, v11, v31
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v31, v12, v11, v31
        v_rndne_f32 v31, v31
        v_cvt_i32_f32 v31, v31
        v_med3_i32 v31, v31, s30, s31
        // elements 0..3 are v24 v26 v25 v27, 4..7 v28 v30 v29 v31: bytes in contraction order
        v_cvt_pk_i16_i32 v32, v24, v26
        v_cvt_pk_i16_i32 v33, v25, v27
        v_perm_b32 v34, v33, v32, 0x06040200
        v_cvt_pk_i16_i32 v32, v28, v30
        v_cvt_pk_i16_i32 v33, v29, v31
        v_perm_b32 v35, v33, v32, 0x06040200
        v_dot4_i32_iu8 v17, v34, s22, v17 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v17, v35, s22, v17 neg_lo:[1,1,0]
        s_lshl_b32 s12, s23, 8
        v_add_u32 v6, s12, v4
        global_store_dwordx2 v6, v[34:35], s[6:7]
        s_add_u32 s19, s19, 1
        s_cmp_lt_u32 s19, 16
        s_cbranch_scc1 .Ltiles
        // the token's two halves' sums, stored as f32 by the first sixteen lanes
        v_permlanex16_b32 v18, v17, s28, s29
        v_add_nc_u32 v17, v18, v17
        v_cvt_f32_i32 v17, v17
        v_cmp_gt_u32_e32 vcc_lo, 16, v1
        s_and_saveexec_b32 s16, vcc_lo
        s_lshl_b32 s12, s18, 2
        v_lshlrev_b32 v6, 2, v1
        v_add_u32 v6, s12, v6
        global_store_dword v6, v17, s[26:27]
        s_mov_b32 exec_lo, s16
        s_add_u32 s15, s15, 64
        s_branch .Lsuperblock
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
