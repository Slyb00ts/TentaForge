// =============================================================================
// File: gemma4_gelu_gate_gfx1201_v1.s
// Description: Project-owned gfx1201 GELU-tanh gate of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (g / (1 + e)) * u in binary32 with u read at (i >> s) * stride + (i & (2^s - 1)), the tanh GELU's equal form, y = sqrt(2/pi) * (g + 0.044715 * g^3), e = v_exp_f32(-2 log2(e) y), the quotient by the IEEE division; denormals kept.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj gemma4_gelu_gate_gfx1201_v1.s
// =============================================================================

        .text
        // s[4:5] out, s[6:7] gate, s[8:9] other, s10 count, s11 the other's shift, s14 its stride
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_load_dwordx4 s[8:11], s[0:1], 0x10
        s_load_dword s14, s[0:1], 0x20
        // s[22:23] the tile, s24 the workgroups a row, s25 the reciprocal of them
        s_load_dwordx2 s[22:23], s[0:1], 0x28
        s_load_dwordx2 s[24:25], s[0:1], 0x30
        // s16 the tile's MXFP4 quantization (nonzero) or the plain halves
        s_load_dword s16, s[0:1], 0x24
        s_wait_kmcnt 0x0
        s_lshl_b32 s12, ttmp9, 8
        v_add_nc_u32 v1, s12, v0
        v_cmp_gt_u32 vcc_lo, s10, v1
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Lg_end
        v_lshlrev_b32 v2, 2, v1
        // the other operand's element: (i >> s) * stride + (i & (2^s - 1))
        s_lshl_b32 s15, 1, s11
        s_sub_u32 s15, s15, 1
        v_lshrrev_b32 v20, s11, v1
        v_mul_lo_u32 v20, v20, s14
        v_and_b32 v21, s15, v1
        v_add_nc_u32 v20, v20, v21
        v_lshlrev_b32 v20, 2, v20
        global_load_dword v3, v2, s[6:7]
        global_load_dword v4, v20, s[8:9]
        s_wait_loadcnt 0x0
        // y = sqrt(2/pi) * (x + 0.044715 * x^3)
        v_mul_f32 v5, v3, v3
        v_mul_f32 v5, v5, v3
        v_mul_f32 v5, 0x3d372713, v5
        v_add_f32 v5, v3, v5
        v_mul_f32 v5, 0x3f4c422a, v5
        // x / (1 + 2^(-2 log2(e) y))
        v_mul_f32 v7, 0xc038aa3b, v5
        v_exp_f32 v7, v7
        v_add_f32 v9, 1.0, v7
        v_div_scale_f32 v11, null, v9, v9, v3
        v_rcp_f32 v12, v11
        v_xor_b32 v11, 0x80000000, v11
        v_fma_f32 v13, v11, v12, 1.0
        v_fmac_f32 v12, v13, v12
        v_div_scale_f32 v13, vcc_lo, v3, v9, v3
        v_mul_f32 v14, v13, v12
        v_fma_f32 v15, v11, v14, v13
        v_fmac_f32 v14, v15, v12
        v_fmac_f32 v13, v11, v14
        v_div_fmas_f32 v11, v13, v12, v14
        v_div_fixup_f32 v10, v11, v9, v3
        v_mul_f32 v3, v10, v4
        // the binary32 output, where one is named
        s_cmp_eq_u64 s[4:5], 0
        s_cbranch_scc1 .Lg_stored
        global_store_dword v2, v3, s[4:5]
.Lg_stored:
        // the tile: lane q of the first 32 converts values 8q .. 8q + 7 of the workgroup's
        s_cmp_eq_u64 s[22:23], 0
        s_cbranch_scc1 .Lg_end
        v_lshlrev_b32 v22, 2, v0
        ds_store_b32 v22, v3
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_cmp_gt_u32 vcc_lo, 32, v0
        s_and_saveexec_b32 s13, vcc_lo
        s_cbranch_execz .Lg_end
        v_lshlrev_b32 v22, 5, v0
        ds_load_b128 v[24:27], v22
        ds_load_b128 v[28:31], v22 offset:16
        // row t = wg / n, its step u = wg - t n; t's place (t >> 4) * 8192 n + (t & 15) * 16, the step's 2 u * 4096
        s_mov_b32 s26, ttmp9
        s_cmp_eq_u32 s25, 0
        s_cbranch_scc1 .Lg_row
        s_mul_hi_u32 s26, ttmp9, s25
.Lg_row:
        s_mul_i32 s27, s26, s24
        s_sub_u32 s27, ttmp9, s27
        s_lshl_b32 s27, s27, 13
        s_lshr_b32 s28, s26, 4
        s_lshl_b32 s29, s24, 13
        s_mul_i32 s28, s28, s29
        s_add_u32 s27, s27, s28
        s_and_b32 s28, s26, 15
        s_lshl_b32 s28, s28, 4
        s_add_u32 s27, s27, s28
        // value 8q's place in the step: (q >> 4) * 4096 + ((q >> 1) & 7) * 512 + (q & 1) * 256
        v_lshrrev_b32 v23, 4, v0
        v_lshlrev_b32 v23, 12, v23
        v_bfe_u32 v32, v0, 1, 3
        v_lshl_add_u32 v23, v32, 9, v23
        v_and_b32 v32, 1, v0
        v_lshl_add_u32 v23, v32, 8, v23
        v_add_nc_u32 v23, s27, v23
        s_wait_dscnt 0x0
        // s16 nonzero: the tile's halves MXFP4-quantized as MxQuantizeHalf leaves them
        s_cmp_lg_u32 s16, 0
        s_cbranch_scc1 .Lg_tile_mx
        // within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them
        v_cvt_f16_f32 v32, v24
        v_cvt_f16_f32 v33, v26
        v_cvt_f16_f32 v34, v25
        v_cvt_f16_f32 v35, v27
        v_cvt_f16_f32 v36, v28
        v_cvt_f16_f32 v37, v30
        v_cvt_f16_f32 v38, v29
        v_cvt_f16_f32 v39, v31
        v_pack_b32_f16 v24, v32, v33
        v_pack_b32_f16 v25, v34, v35
        v_pack_b32_f16 v26, v36, v37
        v_pack_b32_f16 v27, v38, v39
        s_branch .Lg_tile_store
.Lg_tile_mx:
        v_cvt_f16_f32 v32, v24
        v_cvt_f32_f16 v24, v32
        v_cvt_f16_f32 v32, v25
        v_cvt_f32_f16 v25, v32
        v_cvt_f16_f32 v32, v26
        v_cvt_f32_f16 v26, v32
        v_cvt_f16_f32 v32, v27
        v_cvt_f32_f16 v27, v32
        v_cvt_f16_f32 v32, v28
        v_cvt_f32_f16 v28, v32
        v_cvt_f16_f32 v32, v29
        v_cvt_f32_f16 v29, v32
        v_cvt_f16_f32 v32, v30
        v_cvt_f32_f16 v30, v32
        v_cvt_f16_f32 v32, v31
        v_cvt_f32_f16 v31, v32
        v_mov_b32 v32, 0
        v_maximum_f32 v32, |v24|, v32
        v_maximum_f32 v32, |v25|, v32
        v_maximum_f32 v32, |v26|, v32
        v_maximum_f32 v32, |v27|, v32
        v_maximum_f32 v32, |v28|, v32
        v_maximum_f32 v32, |v29|, v32
        v_maximum_f32 v32, |v30|, v32
        v_maximum_f32 v32, |v31|, v32
        v_maximum_f32 v32, v32, v32 row_xmask:1
        v_maximum_f32 v32, v32, v32 row_xmask:2
        // the block's exponent, rounded to one mantissa bit; s = max(E - 129, -127), 2^s and 2^-s
        v_add_nc_u32 v32, 0x200000, v32
        v_bfe_u32 v32, v32, 23, 8
        v_subrev_nc_u32 v32, 129, v32
        v_max_i32 v32, 0xffffff81, v32
        v_add_nc_u32 v33, 127, v32
        v_lshlrev_b32 v33, 23, v33
        v_sub_nc_u32 v34, 127, v32
        v_lshlrev_b32 v34, 23, v34
        v_mul_f32 v35, v34, |v24|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v24
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v24, v38, v39
        v_mul_f32 v35, v34, |v25|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v25
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v25, v38, v39
        v_mul_f32 v35, v34, |v26|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v26
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v26, v38, v39
        v_mul_f32 v35, v34, |v27|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v27
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v27, v38, v39
        v_mul_f32 v35, v34, |v28|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v28
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v28, v38, v39
        v_mul_f32 v35, v34, |v29|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v29
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v29, v38, v39
        v_mul_f32 v35, v34, |v30|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v30
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v30, v38, v39
        v_mul_f32 v35, v34, |v31|
        v_add_f32 v36, v35, v35
        v_rndne_f32 v36, v36
        v_mul_f32 v36, 0.5, v36
        v_rndne_f32 v37, v35
        v_mul_f32 v38, 0.5, v35
        v_rndne_f32 v38, v38
        v_add_f32 v38, v38, v38
        v_minimum_f32 v38, 0x40c00000, v38
        v_cmp_gt_f32 vcc_lo, 4.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v37, vcc_lo
        v_cmp_gt_f32 vcc_lo, 2.0, v35
        s_wait_alu 0xfffd
        v_cndmask_b32 v38, v38, v36, vcc_lo
        v_mul_f32 v38, v33, v38
        v_and_b32 v39, 0x80000000, v31
        v_cmp_neq_f32 vcc_lo, 0, v38
        s_wait_alu 0xfffd
        v_cndmask_b32 v39, 0, v39, vcc_lo
        v_or_b32 v31, v38, v39
        // narrowed exactly in the plain tile's slots: (0, 2), (1, 3), (4, 6), (5, 7)
        v_cvt_pk_rtz_f16_f32 v24, v24, v26
        v_cvt_pk_rtz_f16_f32 v25, v25, v27
        v_cvt_pk_rtz_f16_f32 v26, v28, v30
        v_cvt_pk_rtz_f16_f32 v27, v29, v31
.Lg_tile_store:
        global_store_dwordx4 v23, v[24:27], s[22:23]
.Lg_end:
        s_endpgm
