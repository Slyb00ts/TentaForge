// =============================================================================
// File: q4k_int8_quantize_gfx1201_v1.s
// Description: gfx1201 per-token INT8 quantization of binary32 rows as Muse Glimmer 1.5's release trains it (ADR-0050 amendment of 2026-12-19, tenta_quant::token_int8): one workgroup a token, the row's scale f32(f16(max(max|x| / 127, 2^-24))) (a NaN anywhere a NaN scale, an infinity an infinite one), its codes clamp(rne(x / s), -127, 127) with both quotients IEEE binary32's (a NaN quotient coding 0) in the eight-bit tile's fragment order, and each 256-value superblock's code sum beside them.
// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj q4k_int8_quantize_gfx1201_v1.s
// =============================================================================

        .text
        s_load_dwordx8 s[4:11], s[0:1], 0x0
        s_load_dwordx2 s[12:13], s[0:1], 0x20
        s_wait_kmcnt 0x0
        // s[4:5] the codes, s[6:7] the rows, s[8:9] the scales, s[10:11] the sums, s12 W, s13 the stride
        s_cmp_eq_u32 s13, 0
        s_cselect_b32 s13, s12, s13
        // s20 the token, s21 its group, s22 its place in the group; s23 the superblocks a row
        s_mov_b32 s20, ttmp9
        s_lshr_b32 s21, s20, 4
        s_and_b32 s22, s20, 15
        s_lshr_b32 s23, s12, 8
        // v1 the lane in its wave, s24 the wave; s25 the lanes a row's values take (W / 8)
        v_and_b32 v1, 31, v0
        v_lshrrev_b32 v2, 5, v0
        v_readfirstlane_b32 s24, v2
        s_lshr_b32 s25, s12, 3
        // v3 the lane's first value's byte in the row: (t * stride + 8 * lane) * 4
        s_mul_i32 s26, s20, s13
        s_lshl_b32 s26, s26, 2
        v_lshlrev_b32 v3, 5, v0
        v_add_u32 v3, s26, v3
        // every pass's values loaded before one wait; v5 the lane's largest magnitude
        v_mov_b32 v5, 0
        s_cmp_le_u32 s25, 0
        s_cbranch_scc1 .Lloaded0
        v_add_u32 v4, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[24:27], v3, s[6:7] offset:0
        global_load_dwordx4 v[28:31], v3, s[6:7] offset:16
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded0:
        s_cmp_le_u32 s25, 256
        s_cbranch_scc1 .Lloaded1
        v_add_u32 v4, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[32:35], v3, s[6:7] offset:8192
        global_load_dwordx4 v[36:39], v3, s[6:7] offset:8208
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded1:
        s_cmp_le_u32 s25, 512
        s_cbranch_scc1 .Lloaded2
        v_add_u32 v4, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[40:43], v3, s[6:7] offset:16384
        global_load_dwordx4 v[44:47], v3, s[6:7] offset:16400
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded2:
        s_cmp_le_u32 s25, 768
        s_cbranch_scc1 .Lloaded3
        v_add_u32 v4, 768, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[48:51], v3, s[6:7] offset:24576
        global_load_dwordx4 v[52:55], v3, s[6:7] offset:24592
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded3:
        s_cmp_le_u32 s25, 1024
        s_cbranch_scc1 .Lloaded4
        v_add_u32 v4, 1024, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[56:59], v3, s[6:7] offset:32768
        global_load_dwordx4 v[60:63], v3, s[6:7] offset:32784
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded4:
        s_cmp_le_u32 s25, 1280
        s_cbranch_scc1 .Lloaded5
        v_add_u32 v4, 1280, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[64:67], v3, s[6:7] offset:40960
        global_load_dwordx4 v[68:71], v3, s[6:7] offset:40976
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded5:
        s_cmp_le_u32 s25, 1536
        s_cbranch_scc1 .Lloaded6
        v_add_u32 v4, 1536, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[72:75], v3, s[6:7] offset:49152
        global_load_dwordx4 v[76:79], v3, s[6:7] offset:49168
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded6:
        s_cmp_le_u32 s25, 1792
        s_cbranch_scc1 .Lloaded7
        v_add_u32 v4, 1792, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[80:83], v3, s[6:7] offset:57344
        global_load_dwordx4 v[84:87], v3, s[6:7] offset:57360
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded7:
        s_cmp_le_u32 s25, 2048
        s_cbranch_scc1 .Lloaded8
        v_add_u32 v4, 2048, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[88:91], v3, s[6:7] offset:65536
        global_load_dwordx4 v[92:95], v3, s[6:7] offset:65552
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded8:
        s_cmp_le_u32 s25, 2304
        s_cbranch_scc1 .Lloaded9
        v_add_u32 v4, 2304, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        global_load_dwordx4 v[96:99], v3, s[6:7] offset:73728
        global_load_dwordx4 v[100:103], v3, s[6:7] offset:73744
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lloaded9:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_cmp_le_u32 s25, 0
        s_cbranch_scc1 .Lmeasured0
        v_add_u32 v4, 0, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v24|, v5
        v_maximum_f32 v5, |v25|, v5
        v_maximum_f32 v5, |v26|, v5
        v_maximum_f32 v5, |v27|, v5
        v_maximum_f32 v5, |v28|, v5
        v_maximum_f32 v5, |v29|, v5
        v_maximum_f32 v5, |v30|, v5
        v_maximum_f32 v5, |v31|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured0:
        s_cmp_le_u32 s25, 256
        s_cbranch_scc1 .Lmeasured1
        v_add_u32 v4, 256, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v32|, v5
        v_maximum_f32 v5, |v33|, v5
        v_maximum_f32 v5, |v34|, v5
        v_maximum_f32 v5, |v35|, v5
        v_maximum_f32 v5, |v36|, v5
        v_maximum_f32 v5, |v37|, v5
        v_maximum_f32 v5, |v38|, v5
        v_maximum_f32 v5, |v39|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured1:
        s_cmp_le_u32 s25, 512
        s_cbranch_scc1 .Lmeasured2
        v_add_u32 v4, 512, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v40|, v5
        v_maximum_f32 v5, |v41|, v5
        v_maximum_f32 v5, |v42|, v5
        v_maximum_f32 v5, |v43|, v5
        v_maximum_f32 v5, |v44|, v5
        v_maximum_f32 v5, |v45|, v5
        v_maximum_f32 v5, |v46|, v5
        v_maximum_f32 v5, |v47|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured2:
        s_cmp_le_u32 s25, 768
        s_cbranch_scc1 .Lmeasured3
        v_add_u32 v4, 768, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v48|, v5
        v_maximum_f32 v5, |v49|, v5
        v_maximum_f32 v5, |v50|, v5
        v_maximum_f32 v5, |v51|, v5
        v_maximum_f32 v5, |v52|, v5
        v_maximum_f32 v5, |v53|, v5
        v_maximum_f32 v5, |v54|, v5
        v_maximum_f32 v5, |v55|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured3:
        s_cmp_le_u32 s25, 1024
        s_cbranch_scc1 .Lmeasured4
        v_add_u32 v4, 1024, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v56|, v5
        v_maximum_f32 v5, |v57|, v5
        v_maximum_f32 v5, |v58|, v5
        v_maximum_f32 v5, |v59|, v5
        v_maximum_f32 v5, |v60|, v5
        v_maximum_f32 v5, |v61|, v5
        v_maximum_f32 v5, |v62|, v5
        v_maximum_f32 v5, |v63|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured4:
        s_cmp_le_u32 s25, 1280
        s_cbranch_scc1 .Lmeasured5
        v_add_u32 v4, 1280, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v64|, v5
        v_maximum_f32 v5, |v65|, v5
        v_maximum_f32 v5, |v66|, v5
        v_maximum_f32 v5, |v67|, v5
        v_maximum_f32 v5, |v68|, v5
        v_maximum_f32 v5, |v69|, v5
        v_maximum_f32 v5, |v70|, v5
        v_maximum_f32 v5, |v71|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured5:
        s_cmp_le_u32 s25, 1536
        s_cbranch_scc1 .Lmeasured6
        v_add_u32 v4, 1536, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v72|, v5
        v_maximum_f32 v5, |v73|, v5
        v_maximum_f32 v5, |v74|, v5
        v_maximum_f32 v5, |v75|, v5
        v_maximum_f32 v5, |v76|, v5
        v_maximum_f32 v5, |v77|, v5
        v_maximum_f32 v5, |v78|, v5
        v_maximum_f32 v5, |v79|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured6:
        s_cmp_le_u32 s25, 1792
        s_cbranch_scc1 .Lmeasured7
        v_add_u32 v4, 1792, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v80|, v5
        v_maximum_f32 v5, |v81|, v5
        v_maximum_f32 v5, |v82|, v5
        v_maximum_f32 v5, |v83|, v5
        v_maximum_f32 v5, |v84|, v5
        v_maximum_f32 v5, |v85|, v5
        v_maximum_f32 v5, |v86|, v5
        v_maximum_f32 v5, |v87|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured7:
        s_cmp_le_u32 s25, 2048
        s_cbranch_scc1 .Lmeasured8
        v_add_u32 v4, 2048, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v88|, v5
        v_maximum_f32 v5, |v89|, v5
        v_maximum_f32 v5, |v90|, v5
        v_maximum_f32 v5, |v91|, v5
        v_maximum_f32 v5, |v92|, v5
        v_maximum_f32 v5, |v93|, v5
        v_maximum_f32 v5, |v94|, v5
        v_maximum_f32 v5, |v95|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured8:
        s_cmp_le_u32 s25, 2304
        s_cbranch_scc1 .Lmeasured9
        v_add_u32 v4, 2304, v0
        v_cmp_gt_u32_e32 vcc_lo, s25, v4
        s_and_saveexec_b32 s27, vcc_lo
        v_maximum_f32 v5, |v96|, v5
        v_maximum_f32 v5, |v97|, v5
        v_maximum_f32 v5, |v98|, v5
        v_maximum_f32 v5, |v99|, v5
        v_maximum_f32 v5, |v100|, v5
        v_maximum_f32 v5, |v101|, v5
        v_maximum_f32 v5, |v102|, v5
        v_maximum_f32 v5, |v103|, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
.Lmeasured9:
        // the wave's largest by the xor butterfly, each wave's into the group segment, then the eight
        ds_swizzle_b32 v6, v5 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v6, v5
        ds_swizzle_b32 v6, v5 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v6, v5
        ds_swizzle_b32 v6, v5 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v6, v5
        ds_swizzle_b32 v6, v5 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v6, v5
        ds_swizzle_b32 v6, v5 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_maximum_f32 v5, v6, v5
        v_lshlrev_b32 v6, 2, v2
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        ds_store_b32 v6, v5
        s_wait_alu 0xfffe
        s_mov_b32 exec_lo, s27
        s_wait_dscnt 0x0
        s_barrier_signal -1
        s_barrier_wait -1
        v_mov_b32 v6, 0
        ds_load_b32 v7, v6 offset:0
        ds_load_b32 v8, v6 offset:4
        ds_load_b32 v9, v6 offset:8
        ds_load_b32 v10, v6 offset:12
        ds_load_b32 v11, v6 offset:16
        ds_load_b32 v12, v6 offset:20
        ds_load_b32 v13, v6 offset:24
        ds_load_b32 v14, v6 offset:28
        s_wait_dscnt 0x0
        v_mov_b32 v5, 0
        v_maximum_f32 v5, v7, v5
        v_maximum_f32 v5, v8, v5
        v_maximum_f32 v5, v9, v5
        v_maximum_f32 v5, v10, v5
        v_maximum_f32 v5, v11, v5
        v_maximum_f32 v5, v12, v5
        v_maximum_f32 v5, v13, v5
        v_maximum_f32 v5, v14, v5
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
        // lane zero stores the token's scale
        v_cmp_eq_u32_e32 vcc_lo, 0, v0
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s20, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v10, s[8:9]
        s_mov_b32 exec_lo, s27
        s_mov_b32 s28, 0x01010101
        s_movk_i32 s30, 0xff81
        s_sext_i32_i16 s30, s30
        s_movk_i32 s31, 0x7f
        // v7 the lane's code place within its superblock's sixteen tiles: tile (lane >> 1), half (lane & 1), token
        v_lshrrev_b32 v7, 1, v1
        v_lshlrev_b32 v7, 8, v7
        v_and_b32 v8, 1, v1
        v_lshl_add_u32 v7, v8, 7, v7
        s_lshl_b32 s26, s22, 3
        s_wait_alu 0xfffe
        v_add_u32 v7, s26, v7
        s_cmp_le_u32 s25, 0
        s_cbranch_scc1 .Ldone
        // pass 0: superblock 8 * 0 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 0
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded0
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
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
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v31, v12, v11, v31
        v_rndne_f32 v31, v31
        v_cvt_i32_f32 v31, v31
        v_med3_i32 v31, v31, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v24, v25
        v_cvt_pk_i16_i32 v18, v26, v27
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v28, v29
        v_cvt_pk_i16_i32 v18, v30, v31
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded0:
        s_cmp_le_u32 s25, 256
        s_cbranch_scc1 .Ldone
        // pass 1: superblock 8 * 1 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 8
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded1
        v_div_scale_f32 v12, null, v11, v11, v32
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v32, v11, v32
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v32, v12, v11, v32
        v_rndne_f32 v32, v32
        v_cvt_i32_f32 v32, v32
        v_med3_i32 v32, v32, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v33
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v33, v11, v33
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v33, v12, v11, v33
        v_rndne_f32 v33, v33
        v_cvt_i32_f32 v33, v33
        v_med3_i32 v33, v33, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v34
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v34, v11, v34
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v34, v12, v11, v34
        v_rndne_f32 v34, v34
        v_cvt_i32_f32 v34, v34
        v_med3_i32 v34, v34, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v35
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v35, v11, v35
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v35, v12, v11, v35
        v_rndne_f32 v35, v35
        v_cvt_i32_f32 v35, v35
        v_med3_i32 v35, v35, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v36
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v36, v11, v36
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v36, v12, v11, v36
        v_rndne_f32 v36, v36
        v_cvt_i32_f32 v36, v36
        v_med3_i32 v36, v36, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v37
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v37, v11, v37
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v37, v12, v11, v37
        v_rndne_f32 v37, v37
        v_cvt_i32_f32 v37, v37
        v_med3_i32 v37, v37, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v38
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v38, v11, v38
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v38, v12, v11, v38
        v_rndne_f32 v38, v38
        v_cvt_i32_f32 v38, v38
        v_med3_i32 v38, v38, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v39
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v39, v11, v39
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v39, v12, v11, v39
        v_rndne_f32 v39, v39
        v_cvt_i32_f32 v39, v39
        v_med3_i32 v39, v39, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v32, v33
        v_cvt_pk_i16_i32 v18, v34, v35
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v36, v37
        v_cvt_pk_i16_i32 v18, v38, v39
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded1:
        s_cmp_le_u32 s25, 512
        s_cbranch_scc1 .Ldone
        // pass 2: superblock 8 * 2 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 16
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded2
        v_div_scale_f32 v12, null, v11, v11, v40
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v40, v11, v40
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v40, v12, v11, v40
        v_rndne_f32 v40, v40
        v_cvt_i32_f32 v40, v40
        v_med3_i32 v40, v40, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v41
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v41, v11, v41
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v41, v12, v11, v41
        v_rndne_f32 v41, v41
        v_cvt_i32_f32 v41, v41
        v_med3_i32 v41, v41, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v42
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v42, v11, v42
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v42, v12, v11, v42
        v_rndne_f32 v42, v42
        v_cvt_i32_f32 v42, v42
        v_med3_i32 v42, v42, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v43
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v43, v11, v43
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v43, v12, v11, v43
        v_rndne_f32 v43, v43
        v_cvt_i32_f32 v43, v43
        v_med3_i32 v43, v43, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v44
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v44, v11, v44
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v44, v12, v11, v44
        v_rndne_f32 v44, v44
        v_cvt_i32_f32 v44, v44
        v_med3_i32 v44, v44, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v45
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v45, v11, v45
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v45, v12, v11, v45
        v_rndne_f32 v45, v45
        v_cvt_i32_f32 v45, v45
        v_med3_i32 v45, v45, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v46
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v46, v11, v46
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v46, v12, v11, v46
        v_rndne_f32 v46, v46
        v_cvt_i32_f32 v46, v46
        v_med3_i32 v46, v46, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v47
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v47, v11, v47
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v47, v12, v11, v47
        v_rndne_f32 v47, v47
        v_cvt_i32_f32 v47, v47
        v_med3_i32 v47, v47, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v40, v41
        v_cvt_pk_i16_i32 v18, v42, v43
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v44, v45
        v_cvt_pk_i16_i32 v18, v46, v47
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded2:
        s_cmp_le_u32 s25, 768
        s_cbranch_scc1 .Ldone
        // pass 3: superblock 8 * 3 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 24
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded3
        v_div_scale_f32 v12, null, v11, v11, v48
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v48, v11, v48
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v48, v12, v11, v48
        v_rndne_f32 v48, v48
        v_cvt_i32_f32 v48, v48
        v_med3_i32 v48, v48, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v49
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v49, v11, v49
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v49, v12, v11, v49
        v_rndne_f32 v49, v49
        v_cvt_i32_f32 v49, v49
        v_med3_i32 v49, v49, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v50
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v50, v11, v50
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v50, v12, v11, v50
        v_rndne_f32 v50, v50
        v_cvt_i32_f32 v50, v50
        v_med3_i32 v50, v50, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v51
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v51, v11, v51
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v51, v12, v11, v51
        v_rndne_f32 v51, v51
        v_cvt_i32_f32 v51, v51
        v_med3_i32 v51, v51, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v52
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v52, v11, v52
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v52, v12, v11, v52
        v_rndne_f32 v52, v52
        v_cvt_i32_f32 v52, v52
        v_med3_i32 v52, v52, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v53
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v53, v11, v53
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v53, v12, v11, v53
        v_rndne_f32 v53, v53
        v_cvt_i32_f32 v53, v53
        v_med3_i32 v53, v53, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v54
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v54, v11, v54
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v54, v12, v11, v54
        v_rndne_f32 v54, v54
        v_cvt_i32_f32 v54, v54
        v_med3_i32 v54, v54, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v55
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v55, v11, v55
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v55, v12, v11, v55
        v_rndne_f32 v55, v55
        v_cvt_i32_f32 v55, v55
        v_med3_i32 v55, v55, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v48, v49
        v_cvt_pk_i16_i32 v18, v50, v51
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v52, v53
        v_cvt_pk_i16_i32 v18, v54, v55
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded3:
        s_cmp_le_u32 s25, 1024
        s_cbranch_scc1 .Ldone
        // pass 4: superblock 8 * 4 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 32
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded4
        v_div_scale_f32 v12, null, v11, v11, v56
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v56, v11, v56
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v56, v12, v11, v56
        v_rndne_f32 v56, v56
        v_cvt_i32_f32 v56, v56
        v_med3_i32 v56, v56, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v57
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v57, v11, v57
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v57, v12, v11, v57
        v_rndne_f32 v57, v57
        v_cvt_i32_f32 v57, v57
        v_med3_i32 v57, v57, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v58
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v58, v11, v58
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v58, v12, v11, v58
        v_rndne_f32 v58, v58
        v_cvt_i32_f32 v58, v58
        v_med3_i32 v58, v58, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v59
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v59, v11, v59
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v59, v12, v11, v59
        v_rndne_f32 v59, v59
        v_cvt_i32_f32 v59, v59
        v_med3_i32 v59, v59, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v60
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v60, v11, v60
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v60, v12, v11, v60
        v_rndne_f32 v60, v60
        v_cvt_i32_f32 v60, v60
        v_med3_i32 v60, v60, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v61
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v61, v11, v61
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v61, v12, v11, v61
        v_rndne_f32 v61, v61
        v_cvt_i32_f32 v61, v61
        v_med3_i32 v61, v61, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v62
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v62, v11, v62
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v62, v12, v11, v62
        v_rndne_f32 v62, v62
        v_cvt_i32_f32 v62, v62
        v_med3_i32 v62, v62, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v63
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v63, v11, v63
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v63, v12, v11, v63
        v_rndne_f32 v63, v63
        v_cvt_i32_f32 v63, v63
        v_med3_i32 v63, v63, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v56, v57
        v_cvt_pk_i16_i32 v18, v58, v59
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v60, v61
        v_cvt_pk_i16_i32 v18, v62, v63
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded4:
        s_cmp_le_u32 s25, 1280
        s_cbranch_scc1 .Ldone
        // pass 5: superblock 8 * 5 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 40
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded5
        v_div_scale_f32 v12, null, v11, v11, v64
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v64, v11, v64
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v64, v12, v11, v64
        v_rndne_f32 v64, v64
        v_cvt_i32_f32 v64, v64
        v_med3_i32 v64, v64, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v65
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v65, v11, v65
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v65, v12, v11, v65
        v_rndne_f32 v65, v65
        v_cvt_i32_f32 v65, v65
        v_med3_i32 v65, v65, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v66
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v66, v11, v66
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v66, v12, v11, v66
        v_rndne_f32 v66, v66
        v_cvt_i32_f32 v66, v66
        v_med3_i32 v66, v66, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v67
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v67, v11, v67
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v67, v12, v11, v67
        v_rndne_f32 v67, v67
        v_cvt_i32_f32 v67, v67
        v_med3_i32 v67, v67, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v68
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v68, v11, v68
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v68, v12, v11, v68
        v_rndne_f32 v68, v68
        v_cvt_i32_f32 v68, v68
        v_med3_i32 v68, v68, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v69
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v69, v11, v69
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v69, v12, v11, v69
        v_rndne_f32 v69, v69
        v_cvt_i32_f32 v69, v69
        v_med3_i32 v69, v69, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v70
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v70, v11, v70
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v70, v12, v11, v70
        v_rndne_f32 v70, v70
        v_cvt_i32_f32 v70, v70
        v_med3_i32 v70, v70, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v71
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v71, v11, v71
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v71, v12, v11, v71
        v_rndne_f32 v71, v71
        v_cvt_i32_f32 v71, v71
        v_med3_i32 v71, v71, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v64, v65
        v_cvt_pk_i16_i32 v18, v66, v67
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v68, v69
        v_cvt_pk_i16_i32 v18, v70, v71
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded5:
        s_cmp_le_u32 s25, 1536
        s_cbranch_scc1 .Ldone
        // pass 6: superblock 8 * 6 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 48
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded6
        v_div_scale_f32 v12, null, v11, v11, v72
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v72, v11, v72
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v72, v12, v11, v72
        v_rndne_f32 v72, v72
        v_cvt_i32_f32 v72, v72
        v_med3_i32 v72, v72, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v73
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v73, v11, v73
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v73, v12, v11, v73
        v_rndne_f32 v73, v73
        v_cvt_i32_f32 v73, v73
        v_med3_i32 v73, v73, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v74
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v74, v11, v74
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v74, v12, v11, v74
        v_rndne_f32 v74, v74
        v_cvt_i32_f32 v74, v74
        v_med3_i32 v74, v74, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v75
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v75, v11, v75
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v75, v12, v11, v75
        v_rndne_f32 v75, v75
        v_cvt_i32_f32 v75, v75
        v_med3_i32 v75, v75, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v76
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v76, v11, v76
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v76, v12, v11, v76
        v_rndne_f32 v76, v76
        v_cvt_i32_f32 v76, v76
        v_med3_i32 v76, v76, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v77
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v77, v11, v77
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v77, v12, v11, v77
        v_rndne_f32 v77, v77
        v_cvt_i32_f32 v77, v77
        v_med3_i32 v77, v77, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v78
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v78, v11, v78
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v78, v12, v11, v78
        v_rndne_f32 v78, v78
        v_cvt_i32_f32 v78, v78
        v_med3_i32 v78, v78, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v79
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v79, v11, v79
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v79, v12, v11, v79
        v_rndne_f32 v79, v79
        v_cvt_i32_f32 v79, v79
        v_med3_i32 v79, v79, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v72, v73
        v_cvt_pk_i16_i32 v18, v74, v75
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v76, v77
        v_cvt_pk_i16_i32 v18, v78, v79
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded6:
        s_cmp_le_u32 s25, 1792
        s_cbranch_scc1 .Ldone
        // pass 7: superblock 8 * 7 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 56
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded7
        v_div_scale_f32 v12, null, v11, v11, v80
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v80, v11, v80
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v80, v12, v11, v80
        v_rndne_f32 v80, v80
        v_cvt_i32_f32 v80, v80
        v_med3_i32 v80, v80, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v81
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v81, v11, v81
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v81, v12, v11, v81
        v_rndne_f32 v81, v81
        v_cvt_i32_f32 v81, v81
        v_med3_i32 v81, v81, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v82
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v82, v11, v82
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v82, v12, v11, v82
        v_rndne_f32 v82, v82
        v_cvt_i32_f32 v82, v82
        v_med3_i32 v82, v82, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v83
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v83, v11, v83
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v83, v12, v11, v83
        v_rndne_f32 v83, v83
        v_cvt_i32_f32 v83, v83
        v_med3_i32 v83, v83, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v84
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v84, v11, v84
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v84, v12, v11, v84
        v_rndne_f32 v84, v84
        v_cvt_i32_f32 v84, v84
        v_med3_i32 v84, v84, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v85
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v85, v11, v85
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v85, v12, v11, v85
        v_rndne_f32 v85, v85
        v_cvt_i32_f32 v85, v85
        v_med3_i32 v85, v85, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v86
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v86, v11, v86
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v86, v12, v11, v86
        v_rndne_f32 v86, v86
        v_cvt_i32_f32 v86, v86
        v_med3_i32 v86, v86, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v87
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v87, v11, v87
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v87, v12, v11, v87
        v_rndne_f32 v87, v87
        v_cvt_i32_f32 v87, v87
        v_med3_i32 v87, v87, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v80, v81
        v_cvt_pk_i16_i32 v18, v82, v83
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v84, v85
        v_cvt_pk_i16_i32 v18, v86, v87
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded7:
        s_cmp_le_u32 s25, 2048
        s_cbranch_scc1 .Ldone
        // pass 8: superblock 8 * 8 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 64
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded8
        v_div_scale_f32 v12, null, v11, v11, v88
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v88, v11, v88
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v88, v12, v11, v88
        v_rndne_f32 v88, v88
        v_cvt_i32_f32 v88, v88
        v_med3_i32 v88, v88, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v89
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v89, v11, v89
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v89, v12, v11, v89
        v_rndne_f32 v89, v89
        v_cvt_i32_f32 v89, v89
        v_med3_i32 v89, v89, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v90
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v90, v11, v90
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v90, v12, v11, v90
        v_rndne_f32 v90, v90
        v_cvt_i32_f32 v90, v90
        v_med3_i32 v90, v90, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v91
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v91, v11, v91
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v91, v12, v11, v91
        v_rndne_f32 v91, v91
        v_cvt_i32_f32 v91, v91
        v_med3_i32 v91, v91, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v92
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v92, v11, v92
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v92, v12, v11, v92
        v_rndne_f32 v92, v92
        v_cvt_i32_f32 v92, v92
        v_med3_i32 v92, v92, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v93
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v93, v11, v93
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v93, v12, v11, v93
        v_rndne_f32 v93, v93
        v_cvt_i32_f32 v93, v93
        v_med3_i32 v93, v93, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v94
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v94, v11, v94
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v94, v12, v11, v94
        v_rndne_f32 v94, v94
        v_cvt_i32_f32 v94, v94
        v_med3_i32 v94, v94, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v95
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v95, v11, v95
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v95, v12, v11, v95
        v_rndne_f32 v95, v95
        v_cvt_i32_f32 v95, v95
        v_med3_i32 v95, v95, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v88, v89
        v_cvt_pk_i16_i32 v18, v90, v91
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v92, v93
        v_cvt_pk_i16_i32 v18, v94, v95
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded8:
        s_cmp_le_u32 s25, 2304
        s_cbranch_scc1 .Ldone
        // pass 9: superblock 8 * 9 + wave, wholly inside the row or wholly past it
        s_add_u32 s29, s24, 72
        s_wait_alu 0xfffe
        s_cmp_ge_u32 s29, s23
        s_cbranch_scc1 .Lcoded9
        v_div_scale_f32 v12, null, v11, v11, v96
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v96, v11, v96
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v96, v12, v11, v96
        v_rndne_f32 v96, v96
        v_cvt_i32_f32 v96, v96
        v_med3_i32 v96, v96, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v97
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v97, v11, v97
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v97, v12, v11, v97
        v_rndne_f32 v97, v97
        v_cvt_i32_f32 v97, v97
        v_med3_i32 v97, v97, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v98
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v98, v11, v98
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v98, v12, v11, v98
        v_rndne_f32 v98, v98
        v_cvt_i32_f32 v98, v98
        v_med3_i32 v98, v98, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v99
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v99, v11, v99
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v99, v12, v11, v99
        v_rndne_f32 v99, v99
        v_cvt_i32_f32 v99, v99
        v_med3_i32 v99, v99, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v100
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v100, v11, v100
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v100, v12, v11, v100
        v_rndne_f32 v100, v100
        v_cvt_i32_f32 v100, v100
        v_med3_i32 v100, v100, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v101
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v101, v11, v101
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v101, v12, v11, v101
        v_rndne_f32 v101, v101
        v_cvt_i32_f32 v101, v101
        v_med3_i32 v101, v101, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v102
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v102, v11, v102
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v102, v12, v11, v102
        v_rndne_f32 v102, v102
        v_cvt_i32_f32 v102, v102
        v_med3_i32 v102, v102, s30, s31
        v_div_scale_f32 v12, null, v11, v11, v103
        v_rcp_f32 v13, v12
        v_xor_b32 v12, 0x80000000, v12
        v_fma_f32 v14, v12, v13, 1.0
        v_fmac_f32 v13, v14, v13
        v_div_scale_f32 v14, vcc_lo, v103, v11, v103
        v_mul_f32 v15, v14, v13
        v_fma_f32 v16, v12, v15, v14
        v_fmac_f32 v15, v16, v13
        v_fmac_f32 v14, v12, v15
        s_wait_alu 0xfffd
        v_div_fmas_f32 v12, v14, v13, v15
        v_div_fixup_f32 v103, v12, v11, v103
        v_rndne_f32 v103, v103
        v_cvt_i32_f32 v103, v103
        v_med3_i32 v103, v103, s30, s31
        // bytes in contraction order 0 .. 7
        v_cvt_pk_i16_i32 v17, v96, v97
        v_cvt_pk_i16_i32 v18, v98, v99
        v_perm_b32 v20, v18, v17, 0x06040200
        v_cvt_pk_i16_i32 v17, v100, v101
        v_cvt_pk_i16_i32 v18, v102, v103
        v_perm_b32 v21, v18, v17, 0x06040200
        v_mov_b32 v22, 0
        v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]
        v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]
        // the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile
        s_mul_i32 s26, s21, s23
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s29
        s_wait_alu 0xfffe
        s_lshl_b32 s27, s26, 12
        s_wait_alu 0xfffe
        v_add_u32 v6, s27, v7
        global_store_dwordx2 v6, v[20:21], s[4:5]
        // the superblock's code sum: the wave's, stored by its lane zero as an f32
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,1)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,2)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,4)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,8)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,16)
        s_wait_dscnt 0x0
        v_add_nc_u32 v22, v23, v22
        v_cvt_f32_i32 v22, v22
        v_cmp_eq_u32_e32 vcc_lo, 0, v1
        s_and_saveexec_b32 s27, vcc_lo
        s_lshl_b32 s26, s26, 4
        s_wait_alu 0xfffe
        s_add_u32 s26, s26, s22
        s_wait_alu 0xfffe
        s_lshl_b32 s26, s26, 2
        s_wait_alu 0xfffe
        v_mov_b32 v6, s26
        global_store_dword v6, v22, s[10:11]
        s_mov_b32 exec_lo, s27
.Lcoded9:
.Ldone:
        s_wait_loadcnt 0x0
        s_wait_storecnt 0x0
        s_endpgm
